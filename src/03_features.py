"""Step 3: clean each light curve and turn it into a row of numbers (features).

Reads  data/processed/catalog_sample.csv       (from step 1)
       data/processed/lightcurves_sample.csv.gz (from step 2)
Writes data/processed/features.csv              (one row per star)

Cleaning, per star:
  1. keep r_flag == 0 only (ZTF's own bad-image / bad-pixel flags)
  2. drop non-finite values, e_rmag <= 0 or > 0.5, duplicate timestamps
  3. outlier clip, deliberately asymmetric so eclipses survive:
       brighter than median by > max(6 sigma, 0.15 mag)   -> dropped
       fainter  than median by > max(20 sigma, 2.0 mag)   -> dropped
     (sigma = 1.4826 * MAD). Eclipsing binaries dip FAINTER, so a normal
     symmetric 5-sigma clip would delete exactly the signal we want.
  4. need >= --min-points points left, else the star is skipped

Features: brightness statistics (amplitude, skew, von Neumann ratio ...) plus
shape features from a 3-harmonic Fourier fit at the Lomb-Scargle period P1
AND at 2*P1 (eclipsing binaries show half their true period in a periodogram;
we let the classifier see both). The catalog period is NOT used as a feature.
It is stored as Per_cat only to check our own periods.

Usage (project root):
    python src/03_features.py
"""
import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from joblib import Parallel, delayed
from scipy import stats

warnings.filterwarnings("ignore")

# Columns kept for checking / later steps, never fed to the classifier.
QC_COLUMNS = ["SourceID", "Type", "RAdeg", "DEdeg", "gmag", "rmag_cat", "Per_cat",
              "n_raw", "n_clean", "ls_matches_cat"]


def clean_star(d):
    d = d[d["r_flag"] == 0]
    d = d[np.isfinite(d["HJD"]) & np.isfinite(d["rmag"]) & np.isfinite(d["e_rmag"])]
    d = d[(d["e_rmag"] > 0) & (d["e_rmag"] <= 0.5)]
    d = d.drop_duplicates("HJD").sort_values("HJD")
    if len(d) < 5:
        return d
    m = d["rmag"].to_numpy()
    med = np.median(m)
    sig = 1.4826 * np.median(np.abs(m - med))
    dev = m - med                      # negative = brighter
    bad = (dev < -max(6 * sig, 0.15)) | (dev > max(20 * sig, 2.0))
    return d[~bad]


def basic_features(t, m, e):
    n = len(m)
    mean, std = m.mean(), m.std()
    p5, p25, p50, p75, p95 = np.percentile(m, [5, 25, 50, 75, 95])
    wmean = np.average(m, weights=1 / e**2)
    return {
        "n_obs": n,
        "baseline": t[-1] - t[0],
        "mag_median": p50,
        "amp_5_95": p95 - p5,
        "std": std,
        "skew": stats.skew(m),
        "kurtosis": stats.kurtosis(m),
        "iqr_ratio": (p75 - p25) / max(p95 - p5, 1e-6),
        "beyond1std": np.mean(np.abs(m - mean) > std),
        "chi2_red": np.sum(((m - wmean) / e) ** 2) / (n - 1),
        "von_neumann": np.sum(np.diff(m) ** 2) / ((n - 1) * max(m.var(), 1e-12)),
        "trend_slope": np.polyfit(t - t.mean(), m, 1)[0] * 365.25,   # mag / year
        "mean_err": e.mean(),
    }


def fourier_features(t, m, P, prefix, order=3):
    ph = ((t - t[0]) / P) % 1.0
    cols = [np.ones_like(t)]
    for k in range(1, order + 1):
        cols += [np.cos(2 * np.pi * k * ph), np.sin(2 * np.pi * k * ph)]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    A = [np.hypot(coef[2 * k - 1], coef[2 * k]) for k in range(1, order + 1)]
    phi = [np.arctan2(coef[2 * k], coef[2 * k - 1]) for k in range(1, order + 1)]
    resid = m - X @ coef

    grid = np.linspace(0, 1, 200, endpoint=False)
    G = [np.ones_like(grid)]
    for k in range(1, order + 1):
        G += [np.cos(2 * np.pi * k * grid), np.sin(2 * np.pi * k * grid)]
    curve = np.column_stack(G) @ coef
    rise = ((np.argmax(curve) - np.argmin(curve)) % 200) / 200.0   # bright -> faint

    order_idx = np.argsort(ph)
    ms = m[order_idx]
    string = np.sum(np.diff(ms) ** 2) / ((len(m) - 1) * max(m.var(), 1e-12))
    return {
        f"{prefix}_A1": A[0],
        f"{prefix}_R21": A[1] / max(A[0], 1e-6),
        f"{prefix}_R31": A[2] / max(A[0], 1e-6),
        f"{prefix}_phi21": (phi[1] - 2 * phi[0]) % (2 * np.pi),
        f"{prefix}_phi31": (phi[2] - 3 * phi[0]) % (2 * np.pi),
        f"{prefix}_ptp": curve.max() - curve.min(),
        f"{prefix}_resid": resid.std() / max(m.std(), 1e-6),
        f"{prefix}_rise": rise,
        f"{prefix}_skew": stats.skew(curve),
        f"{prefix}_string": string,
    }


def star_row(sid, lc, meta):
    d = clean_star(lc)
    row = {"SourceID": sid, "n_raw": len(lc), "n_clean": len(d)}
    row.update(meta)
    if len(d) < MIN_POINTS:
        return None
    t = d["HJD"].to_numpy(float)
    m = d["rmag"].to_numpy(float)
    e = d["e_rmag"].to_numpy(float)
    base = t[-1] - t[0]
    if base < 20:
        return None
    ls = LombScargle(t, m, e)
    freq, power = ls.autopower(minimum_frequency=1.0 / base, maximum_frequency=1.0 / 0.03,
                               samples_per_peak=5)
    k = int(np.argmax(power))
    # refine the peak on a fine grid, otherwise the coarse grid smears the folded shape
    df = freq[1] - freq[0]
    fine = np.linspace(max(freq[k] - 1.5 * df, 1e-6), freq[k] + 1.5 * df, 301)
    fine_power = ls.power(fine)
    j = int(np.argmax(fine_power))
    P1 = 1.0 / fine[j]
    peak_power = fine_power[j]
    row.update(basic_features(t, m, e))
    row.update({"ls_period": P1, "log_ls_period": np.log10(P1), "ls_power": peak_power})
    row.update(fourier_features(t, m, P1, "p1"))
    row.update(fourier_features(t, m, 2 * P1, "p2"))
    pc = meta["Per_cat"]
    row["ls_matches_cat"] = bool(any(abs(P / pc - 1) < 0.01 for P in (P1, 2 * P1, P1 / 2)))
    return row


def safe_row(sid, lc, meta):
    try:
        return star_row(sid, lc, meta)
    except Exception:
        return None


MIN_POINTS = 20


def main():
    global MIN_POINTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/processed/catalog_sample.csv")
    ap.add_argument("--lightcurves", default="data/processed/lightcurves_sample.csv.gz")
    ap.add_argument("--out", default="data/processed/features.csv")
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="only first N stars (for testing)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="CPU cores to use (default: half). Lower it if the laptop gets hot.")
    ap.add_argument("--chunk", type=int, default=250, help="stars per saved batch")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to rest between batches (lets a laptop cool down)")
    args = ap.parse_args()
    MIN_POINTS = args.min_points

    cat = pd.read_csv(args.catalog).drop_duplicates("SourceID").set_index("SourceID")
    lc = pd.read_csv(args.lightcurves)
    groups = list(lc.groupby("SourceID"))
    if args.limit:
        groups = groups[: args.limit]

    # progress file: one line per finished star (features, or an empty marker if skipped)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".partial.csv")
    done_ids, rows = set(), []
    if part.exists():
        prev = pd.read_csv(part)
        done_ids = set(prev["SourceID"])
        rows = prev.to_dict("records")
        print(f"resuming: {len(done_ids):,} stars already done")
    todo = [(sid, g) for sid, g in groups if sid not in done_ids]
    print(f"{len(groups):,} stars total, {len(todo):,} left, using {args.jobs} core(s)")

    def meta_for(sid):
        c = cat.loc[sid]
        return {"Type": c["Type"], "RAdeg": c["RAdeg"], "DEdeg": c["DEdeg"],
                "gmag": c["gmag"], "rmag_cat": c["rmag"], "Per_cat": c["Per"]}

    t_start = time.time()
    with Parallel(n_jobs=args.jobs) as pool:
        for i in range(0, len(todo), args.chunk):
            batch = todo[i: i + args.chunk]
            res = pool(delayed(safe_row)(sid, g, meta_for(sid)) for sid, g in batch)
            for (sid, _), r in zip(batch, res):
                rows.append(r if r is not None else {"SourceID": sid, "skipped": True})
            pd.DataFrame(rows).to_csv(part, index=False)
            n_done = min(i + args.chunk, len(todo))
            rate = n_done / max(time.time() - t_start, 1e-9)
            print(f"  {n_done:,}/{len(todo):,} done this run | "
                  f"about {(len(todo) - n_done) / rate / 60:.0f} min left", flush=True)
            if args.pause:
                time.sleep(args.pause)

    df = pd.DataFrame(rows)
    if "skipped" in df:
        n_skip = int(df["skipped"].fillna(False).sum())
        df = df[df["skipped"].isna()].drop(columns="skipped")
    else:
        n_skip = 0
    print(f"\nfeatures for {len(df):,} stars; skipped {n_skip:,} "
          f"(too few clean points or fit failed)")
    df = df.replace([np.inf, -np.inf], np.nan)

    print("\nstars per class:\n", df["Type"].value_counts().to_string())
    print(f"\ncleaning: kept {df['n_clean'].sum() / df['n_raw'].sum() * 100:.1f}% of points")
    print("\nour Lomb-Scargle period matches the catalog period (P, 2P or P/2, within 1%):")
    print((df.groupby("Type")["ls_matches_cat"].mean() * 100).round(1).to_string())
    print(f"overall: {df['ls_matches_cat'].mean() * 100:.1f}%")

    df.to_csv(out, index=False)
    print(f"\nsaved {len(df):,} rows x {df.shape[1]} columns -> {out}")


if __name__ == "__main__":
    main()