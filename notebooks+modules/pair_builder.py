# pair_builder.py
#pour chaque split (train, val, test) un jeu de paires équilibré (50 % positives, 25 % négatives difficiles / skilled, 25 % négatives faciles / random), plafonné à max_pos_per_signer=25 pour qu'aucun signataire ne domine les autres.
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42


def make_pairs(split_df, max_pos_per_signer=25, seed=SEED):
    rng = np.random.default_rng(seed)
    all_pairs = []

    for split_name in ["train", "val", "test"]:
        sub = split_df[split_df["split"] == split_name].copy()
        signers = sorted(sub["signer_id"].unique())

        # Indexer les chemins prétraités (proc_path) par signataire et par classe
        gen_by_signer = {}
        forg_by_signer = {}
        for s, grp in sub.groupby("signer_id"):
            gen_by_signer[s] = sorted(grp[grp["class_name"] == "genuine"]["proc_path"].tolist())
            forg_by_signer[s] = sorted(grp[grp["class_name"] == "forged"]["proc_path"].tolist())

        for s in signers:
            gens = gen_by_signer[s]
            forgs = forg_by_signer[s]

            # 1) Paires POSITIVES (genuine + genuine du même signataire)
            pos_candidates = list(combinations(gens, 2))
            if len(pos_candidates) > max_pos_per_signer:
                idx = rng.choice(len(pos_candidates), size=max_pos_per_signer, replace=False)
                pos_selected = [pos_candidates[i] for i in idx]
            else:
                pos_selected = pos_candidates

            n_pos = len(pos_selected)
            if n_pos == 0:
                continue

            for p1, p2 in pos_selected:
                all_pairs.append({
                    "split": split_name,
                    "signer_a": s,
                    "signer_b": s,
                    "path_a": p1,
                    "path_b": p2,
                    "pair_type": "positive",
                    "label": 1,
                })

            # 2) Paires NÉGATIVES (autant que de positives : 50 % skilled, 50 % random)
            n_skilled_target = n_pos // 2
            n_random_target = n_pos - n_skilled_target

            # 2a) Skilled forgeries (genuine + forged du même signataire)
            skilled_candidates = list(product(gens, forgs))
            n_skilled = min(n_skilled_target, len(skilled_candidates))
            if n_skilled > 0:
                idx = rng.choice(len(skilled_candidates), size=n_skilled, replace=False)
                for i in idx:
                    p1, p2 = skilled_candidates[i]
                    all_pairs.append({
                        "split": split_name,
                        "signer_a": s,
                        "signer_b": s,
                        "path_a": p1,
                        "path_b": p2,
                        "pair_type": "negative_skilled",
                        "label": 0,
                    })

            # Compléter avec du random si un signataire n'a pas assez de skilled forgeries
            n_random = n_pos - n_skilled

            # 2b) Random forgeries (genuine de s + genuine d'un autre signataire du même split)
            other_signers = [os for os in signers if os != s and len(gen_by_signer[os]) > 0]
            seen_random = set()
            while len(seen_random) < n_random:
                p1 = gens[rng.integers(0, len(gens))]
                other_s = other_signers[rng.integers(0, len(other_signers))]
                p2 = gen_by_signer[other_s][rng.integers(0, len(gen_by_signer[other_s]))]
                key = (p1, p2, other_s)
                if key not in seen_random:
                    seen_random.add(key)
                    all_pairs.append({
                        "split": split_name,
                        "signer_a": s,
                        "signer_b": other_s,
                        "path_a": p1,
                        "path_b": p2,
                        "pair_type": "negative_random",
                        "label": 0,
                    })

    pairs_df = pd.DataFrame(all_pairs)
    # Mélanger l'ordre des lignes dans chaque split
    pairs_df = pairs_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return pairs_df


def verify_pairs(pairs_df, split_df):
    assert set(pairs_df["split"].unique()) == {"train", "val", "test"}

    # 1) Aucune paire identique (path_a == path_b)
    assert (pairs_df["path_a"] != pairs_df["path_b"]).all(), "Paire identique détectée !"

    # 2) Respect strict de l'isolation writer-independent (aucun signataire ne traverse deux splits) Un signataire doit donc appartenir exclusivement à un seul split (train, val ou test).
    signer_to_split = split_df.set_index("signer_id")["split"].to_dict()
    assert (pairs_df["signer_a"].map(signer_to_split) == pairs_df["split"]).all(), "Fuite sur signer_a !"
    assert (pairs_df["signer_b"].map(signer_to_split) == pairs_df["split"]).all(), "Fuite sur signer_b !"

    # 3) Cohérence des labels /les règles métier sur les labels
    assert set(pairs_df["label"].unique()) == {0, 1}
    assert (pairs_df.loc[pairs_df["label"] == 1, "signer_a"] == pairs_df.loc[pairs_df["label"] == 1, "signer_b"]).all()

    return True


def save_pairs(pairs_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(output_dir / "pairs.csv", index=False)
    for split_name in ["train", "val", "test"]:
        pairs_df[pairs_df["split"] == split_name].to_csv(
            output_dir / f"{split_name}_pairs.csv",
            index=False
        )


def load_pairs(output_dir, split_df):
    output_dir = Path(output_dir)
    pairs_df = pd.read_csv(output_dir / "pairs.csv")
    assert verify_pairs(pairs_df, split_df)
    return pairs_df
