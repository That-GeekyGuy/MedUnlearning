"""Raw ISIC 2020 files: label loading with validation and JPEG paths.

Purpose: read the ground-truth csv, refuse inconsistent labels, and locate a JPEG by image name.
Inputs: the labels csv (columns image_name, patient_id, lesion_id, sex, age_approx, anatom_site_general_challenge, diagnosis, benign_malignant, target); the JPEG root folder.
Outputs: a validated DataFrame with those columns (nothing imputed); a Path to the JPEG.
Claims: all (every claim uses these labels).
Spec: M1.3
"""
from pathlib import Path

import pandas as pd

COLUMNS = ["image_name", "patient_id", "lesion_id", "sex", "age_approx", "anatom_site_general_challenge",
           "diagnosis", "benign_malignant", "target"]


def load_labels(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    if list(df.columns) != COLUMNS:
        raise ValueError(f"unexpected columns {list(df.columns)}, expected {COLUMNS}")
    if not df["image_name"].is_unique:
        raise ValueError(f"duplicate image_name: {sorted(df.loc[df['image_name'].duplicated(), 'image_name'])[:5]}")
    if not df["target"].isin([0, 1]).all():
        raise ValueError("target must be 0 or 1")
    if not df["benign_malignant"].isin(["benign", "malignant"]).all():
        raise ValueError("benign_malignant must be 'benign' or 'malignant' in every row")
    if not ((df["benign_malignant"] == "malignant") == (df["target"] == 1)).all():
        raise ValueError("benign_malignant == 'malignant' must hold exactly when target == 1")
    return df


def image_path(root: Path, image_name: str) -> Path:
    return Path(root) / f"{image_name}.jpg"
