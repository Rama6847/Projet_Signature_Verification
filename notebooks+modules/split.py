# data_split.py
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

SEED = 42
CLASS_NAMES = ["genuine", "forged"]


def make_split(df, links=None, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=SEED):
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "La somme des ratios doit faire 1.0"
    sdf = df.copy()

    # 1) Fusionner les signataires liés (composantes connexes)
    signers = sorted(sdf["signer_id"].unique())
    s2idx = {s: i for i, s in enumerate(signers)}

    rows, cols = [], []
    if links is not None and len(links) > 0:
        for r in links.itertuples():
            if r.signer_a in s2idx and r.signer_b in s2idx:
                rows.extend([s2idx[r.signer_a], s2idx[r.signer_b]])
                cols.extend([s2idx[r.signer_b], s2idx[r.signer_a]])

    adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(signers), len(signers)))
    _, labels = connected_components(adj, directed=False)
    signer_to_block = dict(zip(signers, labels))
    sdf["block_id"] = sdf["signer_id"].map(signer_to_block)

    # 2) Attribuer un seul 'group' par bloc pour la stratification
    block_info = (
        sdf.groupby("block_id")
        .agg(group=("group", lambda g: g.value_counts().index[0]))
        .reset_index()
    )

    # 3) Découpage stratifié sur les blocs : Train vs (Val + Test), puis Val vs Test
    train_blocks, rest_blocks = train_test_split(
        block_info,
        test_size=(val_ratio + test_ratio),
        stratify=block_info["group"],
        random_state=seed
    )
    val_blocks, test_blocks = train_test_split(
        rest_blocks,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=rest_blocks["group"],
        random_state=seed
    )

    block_to_split = {}
    for b in train_blocks["block_id"]:
        block_to_split[b] = "train"
    for b in val_blocks["block_id"]:
        block_to_split[b] = "val"
    for b in test_blocks["block_id"]:
        block_to_split[b] = "test"

    sdf["split"] = sdf["block_id"].map(block_to_split)
    return sdf.drop(columns=["block_id"]).reset_index(drop=True)


def verify_split(sdf, links=None, class_names=CLASS_NAMES):
    assert set(sdf["split"].unique()) == {"train", "val", "test"}

    # Vérifier qu'aucune image ni aucun signataire n'est partagé entre les ensembles
    for col in ["filepath", "signer_id"]:
        sets = {s: set(sdf.loc[sdf["split"] == s, col]) for s in ["train", "val", "test"]}
        assert sets["train"].isdisjoint(sets["val"]), f"Fuite sur {col} entre train et val"
        assert sets["train"].isdisjoint(sets["test"]), f"Fuite sur {col} entre train et test"
        assert sets["val"].isdisjoint(sets["test"]), f"Fuite sur {col} entre val et test"

    # Vérifier la présence des deux classes dans chaque split
    for split_name in ["train", "val", "test"]:
        classes = set(sdf.loc[sdf["split"] == split_name, "class_name"])
        assert classes == set(class_names), f"Classes manquantes dans {split_name}"

    # Vérifier que les signataires liés sont bien dans le même split
    if links is not None and len(links) > 0:
        signer_to_split = sdf.set_index("signer_id")["split"].to_dict()
        for r in links.itertuples():
            if r.signer_a in signer_to_split and r.signer_b in signer_to_split:
                assert signer_to_split[r.signer_a] == signer_to_split[r.signer_b], (
                    f"Lien brisé entre {r.signer_a} et {r.signer_b}"
                )

    return True


def save_split(split_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(output_dir / "split.csv", index=False)
    for split_name in ["train", "val", "test"]:
        split_df[split_df["split"] == split_name].to_csv(
            output_dir / f"{split_name}.csv",
            index=False
        )


def load_split(output_dir, links=None, class_names=CLASS_NAMES):
    output_dir = Path(output_dir)
    split_df = pd.read_csv(output_dir / "split.csv")
    assert verify_split(split_df, links=links, class_names=class_names)
    return split_df
