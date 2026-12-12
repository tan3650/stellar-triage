"""Step 1: load the ZTF periodic-variable catalog (Table2.txt), clean it,
look at the class balance, and save a class-balanced sample for later steps.

Usage (from the project root):
    python src/01_load_catalog.py
    python src/01_load_catalog.py --per-class 1500 --min-r-points 40
"""
import argparse
from pathlib import Path

import pandas as pd

# Column order taken from the catalog's own header block (27 columns).
COLUMNS = [
    "ID", "SourceID", "RAdeg", "DEdeg", "Per", "R21", "phi21", "T_0",
    "gmag", "rmag", "Per_g", "Per_r", "Num_g", "Num_r",
    "R21_g", "R21_r", "phi21_g", "phi21_r", "R2_g", "R2_r",
    "Amp_g", "Amp_r", "logFAP_g", "logFAP_r", "Type",
    "Delta_min_g", "Delta_min_r",
]


def find_data_start(path: Path) -> int:
    """Return the index of the first data row (they all start with 'ZTFJ').

    The header block has a typo in its byte positions, so we parse by
    whitespace instead of trusting fixed widths.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("ZTFJ"):
                return i
    raise ValueError(f"No data rows (lines starting with 'ZTFJ') found in {path}")


def load_catalog(path: Path) -> pd.DataFrame:
    start = find_data_start(path)
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        skiprows=start,
        dtype={"ID": str, "Type": str},
    )
    df["Type"] = df["Type"].str.strip()
    return df


def clean_catalog(df: pd.DataFrame, min_r_points: int) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates(subset="SourceID")
    n_dup = n0 - len(df)

    # We use the r-band light curves (ztf2r), so a star needs r-band data.
    # In this catalog, rmag == 0 and Num_r == 0 mean "no r-band measurement".
    has_r = (df["rmag"] > 0) & (df["Num_r"] >= min_r_points)
    n_no_r = int((~has_r).sum())
    df = df[has_r]

    df = df[(df["Per"] > 0) & df["Type"].notna()]
    print(f"rows read: {n0:,} | duplicates removed: {n_dup:,} | "
          f"dropped for missing/short r-band data: {n_no_r:,} | kept: {len(df):,}")
    return df.reset_index(drop=True)


def balanced_sample(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    # The catalog is sorted by sky position, so never take head(): sample randomly.
    parts = [
        g.sample(n=min(len(g), per_class), random_state=seed)
        for _, g in df.groupby("Type")
    ]
    return pd.concat(parts).sort_values("SourceID").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, default=Path("data/raw/Table2.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--per-class", type=int, default=1000,
                    help="max stars sampled per variable type")
    ap.add_argument("--min-r-points", type=int, default=30,
                    help="minimum r-band detections to keep a star")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    df = clean_catalog(load_catalog(args.catalog), args.min_r_points)

    counts = df["Type"].value_counts()
    print("\nClass counts after cleaning:")
    print(counts.to_string())
    counts.rename_axis("Type").rename("n_stars").to_csv(args.out / "class_counts.csv")

    sample = balanced_sample(df, args.per_class, args.seed)
    sample.to_csv(args.out / "catalog_sample.csv", index=False)
    print(f"\nSaved {len(sample):,} sampled stars -> {args.out / 'catalog_sample.csv'}")
    print(sample["Type"].value_counts().to_string())


if __name__ == "__main__":
    main()