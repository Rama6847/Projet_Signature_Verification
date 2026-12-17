# famille2_3.py
# Familles 2 (méthodes d'ensemble) et 3 (CBIR) sur les embeddings de la Famille 1.
#
# Entrées (produites par la binôme sur Kaggle) :
#   - train_pairs.csv / val_pairs.csv / test_pairs.csv  (colonnes path_a, path_b, label, pair_type)
#   - split.csv                                          (colonnes proc_path, signer_id, class_name, split)
#   - embeddings_*.npz                                   (clés "paths" et "embeddings", vecteurs normalisés L2)
#
# Famille 2 : chaque paire (a, b) -> caractéristiques [|a-b|, a*b, cos, dist_euclid]
#             -> Random Forest, XGBoost, Stacking (RF + XGB -> régression logistique)
# Famille 3 : CBIR -> pour une signature requête, retrouver les signatures les plus proches
#             -> Precision@k, mAP, part des falsifications dans le top-k

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, roc_curve,
                             confusion_matrix)


# =============================================================================
# Chargement
# =============================================================================
def to_key(p):
    """
    Clé commune pour une image, quel que soit l'ordinateur ou le dossier Kaggle :
    'data\\processed\\genuine\\0001\\0001_01.png' et
    '/kaggle/input/.../processed/processed/genuine/0001/0001_01.png'
    deviennent tous les deux 'genuine/0001/0001_01.png'.
    """
    return str(p).replace("\\", "/").split("processed/")[-1]


def keys_in(df, cols=("path_a", "path_b", "proc_path")):
    """Remplace les chemins d'un DataFrame par leur clé commune."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(to_key)
    return df


def load_npz_embeddings(npz_path):
    """Retourne (emb, path2row) à partir du fichier .npz de la Famille 1 (chemins -> clés)."""
    data = np.load(npz_path, allow_pickle=True)
    paths = [to_key(p) for p in data["paths"]]
    emb = data["embeddings"].astype(np.float32)
    return emb, {p: i for i, p in enumerate(paths)}


# =============================================================================
# FAMILLE 2 : caractéristiques de paires + classifieurs d'ensemble
# =============================================================================
def build_pair_features(pairs_df, emb, path2row, use_product=True):
    """
    Pour chaque paire : [|a-b|, a*b, similarité cosinus, distance euclidienne].
    - |a-b| : sur quelles dimensions les deux signatures diffèrent
    - a*b   : sur quelles dimensions elles se ressemblent
    - cos, euclid : un résumé global de la ressemblance (2 colonnes)
    """
    missing = (set(pairs_df["path_a"]) | set(pairs_df["path_b"])) - set(path2row)
    assert not missing, f"{len(missing)} images sans embedding, ex. : {next(iter(missing))}"
    a = emb[pairs_df["path_a"].map(path2row).to_numpy()]
    b = emb[pairs_df["path_b"].map(path2row).to_numpy()]
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    euc = np.linalg.norm(a - b, axis=1)
    blocks = [np.abs(a - b)] + ([a * b] if use_product else []) + [cos[:, None], euc[:, None]]
    X = np.hstack(blocks).astype(np.float32)   # opérations symétriques : l'ordre (a, b) ne change rien
    y = pairs_df["label"].to_numpy().astype(int)
    return X, y


def compute_eer(y_true, scores):
    """Equal Error Rate : le point où FAR = FRR. Renvoie (eer, seuil)."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2, thr[i]


def verification_metrics(y_true, scores, threshold, pair_type=None):
    """
    Métriques de vérification avec un seuil fixé (choisi sur la Validation).
    label 1 = même auteur (accepter), label 0 = autre auteur ou falsification (rejeter).
    FAR = négatives acceptées à tort ; FRR = positives rejetées à tort.
    """
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    eer, _ = compute_eer(y_true, scores)
    res = {
        "AUC": roc_auc_score(y_true, scores),
        "EER (%)": 100 * eer,
        "Accuracy (%)": 100 * accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "FAR (%)": 100 * fp / max(fp + tn, 1),
        "FRR (%)": 100 * fn / max(fn + tp, 1),
    }
    if pair_type is not None:  # FAR séparé : falsifications imitées (skilled) vs autre personne (random)
        for t, name in [("negative_skilled", "FAR skilled (%)"), ("negative_random", "FAR random (%)")]:
            m = pair_type == t
            if m.any():
                res[name] = 100 * y_pred[m].mean()
    return {k: round(float(v), 4) for k, v in res.items()}


def make_models(seed=42, use_gpu=False, cv_splits=3):
    """
    Les modèles de la Famille 2.
    cv_splits : découpage pour le Stacking. On passe des plis GROUPÉS PAR SIGNATAIRE (GroupKFold),
    sinon un même signataire serait dans le pli d'entraînement et le pli de prédiction.
    """
    from sklearn.ensemble import RandomForestClassifier, StackingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {
        # Bagging : oob_score=True donne l'erreur Out-Of-Bag (voir la remarque sur sa fiabilité)
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            oob_score=True, n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.5, eval_metric="logloss",
            tree_method="hist", device="cuda" if use_gpu else "cpu",
            n_jobs=-1, random_state=seed)
    except ImportError:
        print("xgboost non installé : XGBoost et Stacking ignorés")
        return models

    # Stacking : régression logistique + RF + XGB -> méta-modèle (régression logistique).
    # Les prédictions qui entraînent le méta-modèle sont "out-of-fold", avec des plis par signataire.
    base_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    rf_small = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                                      n_jobs=-1, random_state=seed)
    models["Stacking (LR + RF + XGB)"] = StackingClassifier(
        estimators=[("lr", base_lr), ("rf", rf_small), ("xgb", models["XGBoost"])],
        final_estimator=LogisticRegression(max_iter=1000),
        stack_method="predict_proba", cv=cv_splits, n_jobs=1)
    return models


def run_family2(train_pairs, val_pairs, test_pairs, emb, path2row, seed=42, use_gpu=False, use_product=True):
    """
    Entraîne chaque modèle sur Train, choisit le seuil sur Validation (seuil EER),
    évalue une seule fois sur Test. Renvoie (tableau de résultats, modèles entraînés, scores test).
    """
    X_tr, y_tr = build_pair_features(train_pairs, emb, path2row, use_product)
    X_va, y_va = build_pair_features(val_pairs, emb, path2row, use_product)
    X_te, y_te = build_pair_features(test_pairs, emb, path2row, use_product)

    # Plis du Stacking groupés par signataire (aucun signataire dans deux plis)
    from sklearn.model_selection import GroupKFold
    groups = train_pairs["signer_a"].astype(str).to_numpy()
    cv_splits = list(GroupKFold(n_splits=3).split(X_tr, y_tr, groups))
    print("Caractéristiques de paires :", X_tr.shape, X_va.shape, X_te.shape)

    rows, fitted, test_scores = [], {}, {}

    # Référence sans apprentissage : la similarité cosinus seule (colonne -2)
    _, thr = compute_eer(y_va, X_va[:, -2])
    rows.append({"Modèle": "Cosinus seul (référence)", "Val AUC": round(roc_auc_score(y_va, X_va[:, -2]), 4),
                 **verification_metrics(y_te, X_te[:, -2], thr, test_pairs["pair_type"].to_numpy())})
    test_scores["Cosinus seul (référence)"] = X_te[:, -2]

    for name, model in make_models(seed, use_gpu, cv_splits).items():
        print(f"Entraînement : {name} ...")
        model.fit(X_tr, y_tr)
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        _, thr = compute_eer(y_va, p_va)           # seuil choisi sur la VALIDATION
        row = {"Modèle": name, "Val AUC": round(roc_auc_score(y_va, p_va), 4),
               **verification_metrics(y_te, p_te, thr, test_pairs["pair_type"].to_numpy())}
        if hasattr(model, "oob_score_"):
            # OOB (paires tirées au hasard, signataires déjà vus) vs Validation (signataires inconnus)
            row["Accuracy OOB (%)"] = round(100 * model.oob_score_, 2)
            row["Accuracy Val à 0,5 (%)"] = round(100 * accuracy_score(y_va, (p_va >= 0.5).astype(int)), 2)
        rows.append(row)
        fitted[name] = model
        test_scores[name] = p_te
    return pd.DataFrame(rows), fitted, test_scores


# =============================================================================
# FAMILLE 3 : CBIR (recherche de signatures similaires)
# =============================================================================
def cbir_evaluate(split_df, emb, path2row, split_name="test", ks=(1, 5, 10), batch=1024):
    """
    Requêtes = chaque signature AUTHENTIQUE de l'ensemble ; base = toutes les signatures
    (authentiques + falsifiées) du même ensemble, sauf la requête elle-même.
    Pertinent = authentique du même signataire.
    Renvoie les métriques moyennes : Precision@k, mAP, et la part de falsifications
    du même signataire dans le top-k (ce que le système risque de confondre).
    """
    sub = split_df[split_df["split"] == split_name].reset_index(drop=True)
    sub = sub[sub["proc_path"].isin(path2row)].reset_index(drop=True)
    G = emb[sub["proc_path"].map(path2row).to_numpy()]
    G = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)   # cosinus = produit scalaire
    signer = sub["signer_id"].astype(str).to_numpy()
    is_gen = (sub["class_name"] == "genuine").to_numpy()
    q_idx = np.where(is_gen)[0]

    kmax = max(ks)
    prec = {k: [] for k in ks}
    forg = {k: [] for k in ks}
    aps = []
    for start in range(0, len(q_idx), batch):
        qi = q_idx[start:start + batch]
        sims = G[qi] @ G.T
        sims[np.arange(len(qi)), qi] = -np.inf                  # on exclut la requête elle-même
        order = np.argsort(-sims, axis=1)
        for r, q in enumerate(qi):
            ranked = order[r][:-1]                              # le dernier = la requête (-inf)
            same = signer[ranked] == signer[q]
            rel = same & is_gen[ranked]                         # authentiques du même signataire
            fake = same & ~is_gen[ranked]                       # falsifications du même signataire
            for k in ks:
                prec[k].append(rel[:k].mean())
                forg[k].append(fake[:k].mean())
            hits = np.where(rel)[0]
            if len(hits):                                       # Average Precision de cette requête
                aps.append(np.mean(np.arange(1, len(hits) + 1) / (hits + 1)))

    res = {"Requêtes": len(q_idx), "Base": len(sub), "mAP": np.mean(aps)}
    for k in ks:
        res[f"P@{k}"] = np.mean(prec[k])
    for k in ks:
        res[f"Falsif. dans top-{k} (%)"] = 100 * np.mean(forg[k])
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in res.items()}


def cbir_search(query_path, split_df, emb, path2row, split_name="test", k=5):
    """Les k signatures les plus proches d'une requête (pour la démo et les figures)."""
    sub = split_df[(split_df["split"] == split_name) & split_df["proc_path"].isin(path2row)].reset_index(drop=True)
    G = emb[sub["proc_path"].map(path2row).to_numpy()]
    G = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
    q = emb[path2row[query_path]]
    q = q / (np.linalg.norm(q) + 1e-12)
    sims = G @ q
    sims[sub["proc_path"].to_numpy() == query_path] = -np.inf
    top = np.argsort(-sims)[:k]
    out = sub.loc[top, ["proc_path", "signer_id", "class_name"]].copy()
    out["similarité"] = sims[top].round(4)
    return out.reset_index(drop=True)


def show_cbir(query_path, results, root, title=""):
    """Affiche la requête et ses voisins (vert = même signataire authentique, rouge = falsification)."""
    import matplotlib.pyplot as plt
    from PIL import Image
    n = len(results) + 1
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.4))
    axes[0].imshow(Image.open(f"{root}/{query_path}"), cmap="gray")
    axes[0].set_title("Requête", fontsize=9)
    for ax in axes:
        ax.axis("off")
    for i, r in results.iterrows():
        ax = axes[i + 1]
        ax.imshow(Image.open(f"{root}/{r['proc_path']}"), cmap="gray")
        ax.set_title(f"{r['signer_id']} | {r['class_name']}\nsim={r['similarité']}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.show()
