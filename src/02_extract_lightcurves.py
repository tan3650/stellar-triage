"""Step 2: pull the r-band light curves for the sampled stars out of ztf2r.zip.

ztf2r.zip declares a wrong uncompressed size (32-bit wrap), so tar / Explorer /
Python's zipfile call it corrupt. We stream the raw deflate data instead (see
zip_stream_peek.py) and keep only rows whose SourceID is in the sample, so the
6 GB file never has to be unpacked to disk.

Input rows (comma separated, no header):
    SourceID, RAdeg, DEdeg, HJD, rmag, e_rmag, r_flag
HJD is stored as HJD - 2400000 (values like 58280.47).

Usage (from the project root):
    python src/02_extract_lightcurves.py --zip C:\\Users\\Test\\Downloads\\ztf2r.zip
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zip_stream_peek import stream_member  # noqa: E402

LC_COLUMNS = ["SourceID", "RAdeg", "DEdeg", "HJD", "rmag", "e_rmag", "r_flag"]


def extract(zip_path, wanted_ids):
    """Stream the zip and return the raw lines whose SourceID is wanted."""
    wanted = {str(i).encode() for i in wanted_ids}
    kept, leftover = [], b""
    total_bytes, total_lines, next_report = 0, 0, 500 * 1024 * 1024
    for data in stream_member(zip_path):
        if not data:
            continue
        total_bytes += len(data)
        parts = (leftover + data).split(b"\n")
        leftover = parts.pop()
        total_lines += len(parts)
        for ln in parts:
            if ln.split(b",", 1)[0] in wanted:
                kept.append(ln)
        if total_bytes >= next_report:
            print(f"  read {total_bytes / 1e9:.1f} GB | {total_lines:,} rows | kept {len(kept):,}",
                  flush=True)
            next_report += 500 * 1024 * 1024
    if leftover and leftover.split(b",", 1)[0] in wanted:
        kept.append(leftover)
        total_lines += 1
    print(f"done: {total_bytes / 1e9:.2f} GB, {total_lines:,} rows scanned, {len(kept):,} kept")
    return kept


def sky_sep_arcsec(ra1, de1, ra2, de2):
    dra = ((ra1 - ra2 + 180.0) % 360.0) - 180.0
    return np.hypot(dra * np.cos(np.radians(de2)), de1 - de2) * 3600.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to ztf2r.zip")
    ap.add_argument("--sample", default="data/processed/catalog_sample.csv")
    ap.add_argument("--out", default="data/processed/lightcurves_sample.csv.gz")
    args = ap.parse_args()

    sample = pd.read_csv(args.sample)
    ids = set(sample["SourceID"].astype(int))
    print(f"sampled stars: {len(ids):,}. Scanning {args.zip} (this takes several minutes)...")

    lines = extract(args.zip, ids)
    if not lines:
        raise SystemExit("No rows matched. SourceID in Table2 may not match ztf2r; tell Claude.")

    lc = pd.read_csv(io.BytesIO(b"\n".join(lines)), header=None, names=LC_COLUMNS)

    # ---- sanity checks ----
    found = lc["SourceID"].nunique()
    print(f"\nstars with light curves: {found:,} of {len(ids):,}")
    per_star = lc.groupby("SourceID").size()
    print("points per star:", per_star.describe().round(1).to_dict())
    print("r_flag values:\n", lc["r_flag"].value_counts().head(10).to_string())

    med = lc.groupby("SourceID")[["RAdeg", "DEdeg"]].median()
    cat = sample.drop_duplicates("SourceID").set_index("SourceID")[["RAdeg", "DEdeg"]]
    j = med.join(cat, lsuffix="_lc", rsuffix="_cat", how="inner")
    sep = sky_sep_arcsec(j["RAdeg_lc"], j["DEdeg_lc"], j["RAdeg_cat"], j["DEdeg_cat"])
    print(f"position match (<2 arcsec) between light curve and catalog: "
          f"{(sep < 2).mean() * 100:.1f}% of stars")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    lc.to_csv(args.out, index=False)
    print(f"\nsaved {len(lc):,} rows -> {args.out}")


if __name__ == "__main__":
    main()