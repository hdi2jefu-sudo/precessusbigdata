"""Preparation et fusion des donnees brutes MENPS (data.gov.ma).

Lit les trois fichiers Excel (.xls) du Ministere de l'Education Nationale,
harmonise les colonnes (REGIN -> REGION), nettoie les espaces et caracteres
speciaux, ajoute CYCLE et ID_ETAB, puis exporte data/etablissements_maroc.csv.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "raw_data"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_CSV = DATA_DIR / "etablissements_maroc.csv"

SOURCES = [
    ("etab-ensprimaire-public-men-2.xls", "EDATAETABPRIM", "Primaire"),
    ("etab-ensseccollegial-public.xls", "EDATAETABCOL", "Collegial"),
    ("etab-enssecqualifiant-public-men.xls", "EDATAETABQUAL", "Qualifiant"),
]

EXPECTED_COLUMNS = [
    "NOM_ETABLISSENTFR",
    "NOM_ETABLISSENTAR",
    "ADRESSEFR",
    "ADRESSEAR",
    "TELEPHONE",
    "PROVINCE",
    "REGION",
]


def clean_text(value: object) -> str:
    """Normalise une chaine (NFC, suppression sauts de ligne, espaces multiples)."""
    if pd.isna(value):
        return ""
    text = str(value)
    text = unicodedata.normalize("NFC", text)
    text = text.replace(";", ",").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_geo_label(value: object) -> str:
    """Harmonise les libelles de region et province (espaces autour des tirets)."""
    text = clean_text(value)
    if not text:
        return "NON_RENSEIGNE"
    text = re.sub(r"\s*-\s*", " - ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_normalize() -> pd.DataFrame:
    """Charge les 3 fichiers .xls, harmonise le schema et fusionne les cycles."""
    frames: list[pd.DataFrame] = []

    for filename, sheet_name, cycle in SOURCES:
        file_path = RAW_DIR / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Fichier brut introuvable : {file_path}")

        df = pd.read_excel(file_path, sheet_name=sheet_name, engine="xlrd", dtype=str)
        df.columns = [str(col).strip().upper() for col in df.columns]

        if "REGIN" in df.columns and "REGION" not in df.columns:
            df = df.rename(columns={"REGIN": "REGION"})

        missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes dans {filename}: {missing}")

        df = df[EXPECTED_COLUMNS].copy()
        for col in ["NOM_ETABLISSENTFR", "NOM_ETABLISSENTAR", "ADRESSEFR", "ADRESSEAR", "TELEPHONE"]:
            df[col] = df[col].apply(clean_text)

        df["PROVINCE"] = df["PROVINCE"].apply(clean_geo_label)
        df["REGION"] = df["REGION"].apply(clean_geo_label)
        df["CYCLE"] = cycle
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    merged.insert(
        0,
        "ID_ETAB",
        [f"ETAB_{idx:05d}" for idx in range(1, len(merged) + 1)],
    )
    return merged


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_normalize()
    df.to_csv(OUTPUT_CSV, sep=";", index=False, encoding="utf-8")

    print(f"Export termine : {OUTPUT_CSV}")
    print(f"Total etablissements : {len(df)}")
    print("Repartition par CYCLE :")
    print(df["CYCLE"].value_counts().to_string())
    print(f"Nombre de regions distinctes : {df['REGION'].nunique()}")
    print(f"Nombre de provinces distinctes : {df['PROVINCE'].nunique()}")


if __name__ == "__main__":
    main()
