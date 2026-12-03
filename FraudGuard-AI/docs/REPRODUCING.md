# Reproduce the research

The bundled website runs with the exported model. These steps are only for rerunning the research and require the separately obtained IEEE-CIS competition ZIP. They overwrite model exports in this working copy, so use a separate research checkout.

## Environment

The recorded run used Python 3.9.6, NumPy 2.0.2, pandas 2.3.3 and scikit-learn 1.6.1. The full recorded dependency pins are in `requirements.txt`. Native libraries may require a platform-compatible OpenMP runtime. The release's lightweight checks do not install or validate this full research environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On the original Mac environment, the scikit-learn wheel supplied the OpenMP library under its `.dylibs` directory. Library setup varies across machines; do not assume that directory exists on every platform.

## Run order

Run from the repository root. Replace the dataset path with your authorized local archive containing `train_transaction.csv`, `train_identity.csv`, `test_transaction.csv`, `test_identity.csv` and `sample_submission.csv` at the archive root.

```bash
python train.py --dataset '/path/to/ieee-fraud-detection.zip'
python prepare_unlabeled.py --dataset '/path/to/ieee-fraud-detection.zip'
python finalize_artifacts.py
python verify_source.py '/path/to/ieee-fraud-detection.zip'
python compare_models.py
python export_selected.py
python -m unittest discover -s . -p 'test_pipeline.py' -v
node test_csv.js
```

`train.py` first creates the Random Forest baseline and shared feature matrix. `compare_models.py` saves that baseline and compares five models. `export_selected.py` selects using validation results and replaces the browser model. Run the full sequence in this order; the selected-model export requires the baseline and comparison artifacts.

The matrix alone is approximately 3.2 GiB. Fitting models requires additional RAM and time. Scripts write private artifacts to **`../work/cleaning`**, **`../work/compare`** and **`../outputs`**, relative to this repository. `finalize_artifacts.py` also copies cleaned row-level data into that sibling outputs folder. Do not publish those folders.

## Checks and interpretation

- `verify_source.py` reconciles source IDs, labels, joins and preprocessing rules.
- `test_pipeline.py` checks Python/JavaScript/native-model agreement and dataset invariants. It needs the generated private data and fitted estimators.
- `test_release.js` checks the bundled export against Python inference using synthetic examples; it needs only Node.js and Python's standard library.
- Saved aggregate results in `results/` describe the original run. Reruns with different platforms or dependency versions may differ. Preserve new provenance and update reported metrics from actual outputs.

The test period had previously been examined in the Random Forest pilot. A fresh holdout is needed before making an independent performance claim. Synthetic showcase files have no ground-truth fraud labels and cannot establish business accuracy.
