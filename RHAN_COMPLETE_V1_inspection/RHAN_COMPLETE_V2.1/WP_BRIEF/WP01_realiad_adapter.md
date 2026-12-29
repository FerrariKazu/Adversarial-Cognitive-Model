# WP01 - Real-IAD dataset adapter (D-110..119) - NOT design-first

Read first: `00_MASTER_BRIEF.md`; `rhan/datasets/co3d.py`, `synthetic.py`, `viewdata.py`, `splits.py`; `rhan/encoders/extract.py`, `feature_store.py`; `rhan/storage/base.py` (UploadPolicy).

## Goal
Read the Real-IAD dataset (research-only, CC BY-NC-SA 4.0, HF `Real-IAD/Real-IAD`) so RHAN can (a) use its 30 categories as unseen-category data for S10/G11 and (b) later run a normal-only
defect decision. This package builds the READER and the fixtures only: no training, no thresholds, no gate.

## Facts you must code against (from the owner's folder listing and sample JSON)
- Folders: `Real-IAD/<resolution>/<category>/OK/<sample_id>/*.jpg` and `NG/<defect_code>/<sample_id>/*.jpg + *.png (masks)`. Resolutions: `realiad_raw`, `realiad_1024`, `realiad_512`, `realiad_256`.
  JSON roots: `realiad_jsons/` (multi-view, per-category split + annotation file), `realiad_jsons_sv/` (single-view, camera C1 only), `realiad_jsons_fuiad_{0.0,0.1,0.2,0.4}/` (fully-unsupervised, noisy training).
- JSON shape: `{"meta": {"prefix": "realiad_1024", "normal_class": "OK"}, "train": [ENTRY...], "test": [ENTRY...]}`, ENTRY = `{"category", "image_path", "mask_path" (null for OK), "anomaly_class" ("OK" or a defect code)}`.
  Example paths: `audiojack/OK/S0001/audiojack_0001_OK_C1_20230901101234.jpg`, `audiojack/NG/HS/S0102/audiojack_0102_NG_HS_C2_....jpg`, mask `.../..._C2_....png`.
- One physical SAMPLE has several camera views `C1..Cn` in the filename. The official evaluator `ADEval` groups views with the regex
  `([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_` (sample key = group 1). Use exactly that regex.
- Official protocol: the unsupervised setting trains on NORMAL images only. A normal-only `train` list that contains an NG entry is a bug in the data or the reader: raise a typed leakage error.

## Deliverables (new files only)
1. `rhan/datasets/realiad.py`: `RealIADIndex.from_json_dir(root, resolution, setting)`; dataclass `RealIADEntry` (category, sample_key, camera, path, mask_path, status, defect_code, split);
   `index.samples(category)` -> groups of views by sample key; `index.categories`; `index.view_paths(sample)`; resolution/prefix handled from `meta.prefix`; paths normalised so Windows and Linux agree;
   strict validation with typed errors (missing file, bad JSON, normal-only violation, unknown resolution, empty category). Pure stdlib + numpy; no image decoding at import time.
2. `rhan/datasets/realiad_fixture.py`: `make_fake_realiad(tmp_dir, categories=3, samples=4, views=3)` that writes a tiny tree + JSONs with the same layout (1-pixel or 8x8 jpg/png via Pillow) for tests.
3. `rhan/datasets/realiad_eval.py`: thin wrapper `evaluate_with_adeval(result_pkl, sample_key_pattern=...)` that imports `adeval` lazily and raises `DependencyUnavailable` if absent
   (install hint `python3 -m pip install ADEval`). Do NOT re-implement the metrics.
4. A resumable per-category iterator `iter_category_batches(index, category, batch, resume_from=None)` for the existing extractor, so a crashed/restarted session continues instead of restarting.
5. One DATASET RIGHTS entry for Real-IAD in the place `rhan/storage/base.py` keeps its dataset table: licence `CC-BY-NC-SA-4.0`, `research_only=True`, `allow_derived_upload=None` (unreviewed). This is the ONE
   allowed edit to an existing file; show the diff in the handback.

## Tests (write first; all CPU, < 60 s total)
- parse the fixture; categories/sample grouping/camera ids; mask_path None for OK; masks exist for NG.
- sample-key regex equals the ADEval one on 20 hand-written filenames incl. defect codes with underscores.
- normal-only train violated -> typed error; missing image -> typed error naming the path; unknown resolution -> typed error.
- Windows-style paths in JSON (`\`) are normalised; `PureWindowsPath` round trip.
- determinism: two reads give identical ordering; resume_from skips exactly the processed batches.
- no network, no image decoding in `RealIADIndex` construction (monkeypatch Pillow import to fail).
- UploadPolicy refuses derived upload for Real-IAD when unreviewed.

## Out of scope
Feature extraction runs, splits for gates, thresholds, the defect-decision head (a later package), downloading the dataset.
