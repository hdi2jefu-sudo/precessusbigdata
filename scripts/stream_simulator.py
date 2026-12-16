"""Simulateur de flux temps reel pour Spark Structured Streaming.

Decoupe data/etablissements_maroc.csv en micro-lots de 500 lignes
et les depose dans data/stream_input/ (toutes les 2s, ou d'un coup avec --instant).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "etablissements_maroc.csv"
STREAM_INPUT_DIR = PROJECT_ROOT / "data" / "stream_input"


def simulate_stream(batch_size: int = 500, interval_sec: float = 2.0, instant: bool = False) -> int:
    """Genere les micro-lots CSV dans data/stream_input/."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {INPUT_CSV}")

    STREAM_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in STREAM_INPUT_DIR.glob("batch_*.csv"):
        old_file.unlink()

    df = pd.read_csv(INPUT_CSV, sep=";", dtype=str, keep_default_na=False)
    total_rows = len(df)
    num_batches = (total_rows + batch_size - 1) // batch_size

    for idx in range(num_batches):
        start = idx * batch_size
        end = min(start + batch_size, total_rows)
        batch_df = df.iloc[start:end]
        batch_path = STREAM_INPUT_DIR / f"batch_{idx + 1:03d}.csv"
        batch_df.to_csv(batch_path, sep=";", index=False, encoding="utf-8")
        print(f"[Lot {idx + 1:03d}/{num_batches:03d}] Depose : {batch_path.name} ({len(batch_df)} lignes)")
        if not instant and idx < num_batches - 1:
            time.sleep(interval_sec)

    print(f"Simulation terminee : {num_batches} lots ({total_rows} lignes) dans {STREAM_INPUT_DIR}")
    return num_batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulateur de flux CSV par micro-lots.")
    parser.add_argument("--batch-size", type=int, default=500, help="Nombre de lignes par lot (defaut: 500)")
    parser.add_argument("--interval", type=float, default=2.0, help="Intervalle en secondes entre lots (defaut: 2.0)")
    parser.add_argument("--instant", action="store_true", help="Genere tous les lots immediatement sans pause")
    args = parser.parse_args()

    simulate_stream(batch_size=args.batch_size, interval_sec=args.interval, instant=args.instant)


if __name__ == "__main__":
    main()
