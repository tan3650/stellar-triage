# Stellar Triage

A variable-star classifier that audits its own answers. Built for Cosmothon 2026, PS 2.

Reads a star's ZTF light curve, predicts its variable type, checks the answer against
where the star sits on the Hertzsprung-Russell diagram (Gaia), and flags stars the
model should not be trusted on or that look like something new.

## Pipeline
1. src/01_load_catalog.py: load and clean the ZTF periodic-variable catalog, sample classes
2. light-curve extraction and cleaning (planned)
3. feature extraction (planned)
4. classifier and held-out evaluation (planned)
5. Gaia cross-match and HR-diagram consistency check (planned)
6. novelty detection and triage table (planned)

## Data
Not stored in this repo. Download from Zenodo (DOI 10.5281/zenodo.3886372):
Table2.txt.zip and ztf2r.zip, then put the unzipped files in data/raw/.
Source: Chen et al. 2020, ApJS 249, 18.

## Setup
pip install -r requirements.txt
python src/01_load_catalog.py
