<div align="center">

# FraudGuard AI

### Focus on payments that need a closer look.

A browser-based workspace for scoring compatible payment records, reviewing the highest-priority transactions, and exporting decisions.

**LightGBM · JavaScript · Python · FastAPI**

[**Open the website**](https://fraudguard-ai-harsh-week10.harshpatel-offi.chatgpt.site) · [Quick start](#quick-start) · [Upload guide](#csv-upload-guide) · [Model evaluation](#model-evaluation) · [Future scope](#future-scope)

</div>

![FraudGuard AI website](docs/images/hero.png)

> **Project scope:** FraudGuard scores IEEE-CIS-compatible records. Ordinary shop or payment-provider exports are not automatically compatible. Scores support human review; they are not proof of fraud or calibrated fraud probabilities.

## At a glance

| | Current implementation |
|---|---|
| Selected model | LightGBM, exported as JSON |
| Processing | CSV validation and scoring in the browser |
| Upload size | Up to **100 MB — exactly 100,000,000 bytes** |
| Input contract | 421 model features: 390 required headers and 31 optional identity headers |
| Encoded model inputs | 1,472 |
| Review actions | Pending, Investigate, Reviewed |
| Output | CSV containing payment IDs, scores, review flags and decisions |
| Persistence | Current browser session; export before leaving |
| Project | Harsh Patel · AAI 627 · Stevens Institute of Technology |

## What the website does

1. **Import payments.** Upload a compatible CSV or try the 12 synthetic sample payments.
2. **Review the queue.** Payments are sorted by model score, highest first. Search by payment ID, filter by priority, and display the top 25, 100, 500 or all payments.
3. **Inspect and decide.** Open Details to see input values and missing-value handling. Mark each payment Pending, Investigate or Reviewed.
4. **Export the review.** Download every loaded payment's score and decision, including rows hidden by the current filter.

![Transaction review queue with synthetic samples](docs/images/queue-crop.png)

### Features available today

- A guided upload workflow with a downloadable sample CSV and searchable field dictionary.
- Summary cards and score-distribution bars that appear after data is loaded.
- Low- and high-priority labels on the first and last score bands.
- Background CSV processing, progress updates and cancellation.
- Clear upload errors with instructions for correcting the file.
- A successful upload replaces the queue; a rejected or cancelled upload preserves the previous review.
- An input-details panel showing supplied values and missing inputs.
- Local browser scoring: the public website does not send uploaded payment rows to a prediction server.
- Responsive styling with locally bundled Manrope fonts.

## Quick start

**The website needs no Node package installation, Python ML libraries or private training data.** The exported model is included.

From this repository's root, run:

```bash
python3 -m http.server 8080 --directory dist
```

Open **http://localhost:8080** and select **Try sample payments**.

Use a local HTTP server rather than double-clicking `index.html`; the application loads JSON files and a browser worker. Node.js 18 or newer is needed only for the JavaScript checks below.

```bash
node test_csv.js
node test_release.js
```

You can also use `npm test`. No `npm install` is required.

## CSV upload guide

| Requirement | What to provide |
|---|---|
| Extension and encoding | `.csv`, UTF-8 text |
| Separator | Commas, with standard CSV quoting when needed |
| Size | At most 100,000,000 bytes |
| Rows | One payment per row; no separate row-count cap |
| Headers | All 390 required feature headers; optional identity headers may be added |
| Amount | A finite, nonnegative numeric `TransactionAmt` on every row |
| Reference | Unique `TransactionID`; blank or absent IDs receive `ROW-1`, `ROW-2`, etc. |
| Missing values | Blank inputs use the exported preprocessing rules; amount cannot be blank |
| Extra columns | Ignored by the model, including `isFraud`, merchant names and currency metadata |

Use **Download sample CSV** in the website to obtain the current layout. Do not recreate anonymized model features by renaming ordinary merchant columns. Amounts must use the model dataset's units; the app does not perform currency conversion.

### Helpful errors

| Error | How to resolve it |
|---|---|
| File exceeds 100 MB | Split it into smaller CSV files |
| Semicolon, tab or pipe separator | Export as comma-separated CSV |
| Missing required headers | Compare against the downloadable sample layout |
| Duplicate payment IDs | Give each payment a unique reference |
| Invalid or negative amount | Correct the value in `TransactionAmt` |
| Unequal column counts or broken quotes | Repair the affected CSV row |
| Invalid encoding or unsupported extension | Save as UTF-8 `.csv` |

<table><tr>
<td width="50%"><img src="docs/images/oversized.png" alt="Actual oversized-file notification"></td>
<td width="50%"><img src="docs/images/delimiter.png" alt="Actual wrong-separator notification"></td>
</tr></table>

These are actual website notifications captured on December 3, 2026. Functional browser checks accepted a file of exactly 100,000,000 bytes, rejected 100,000,001 bytes, and successfully imported a 59,066-row synthetic file of 99,999,099 bytes. These checks are not a device-independent speed or capacity guarantee.

## Reading the results

**Model score:** a ranking signal from LightGBM, displayed as a percentage. A higher score means the model gives the payment greater review priority.

**Review suggested:** the score is at or above the validation-selected threshold, approximately **19.96%**. The 0–20% chart band can therefore contain a payment slightly above that threshold; the queue's priority label uses the exact threshold.

**Details:** shows inputs and preprocessing. It does not provide SHAP values or a causal explanation of an individual score.

**Decision:** a human review status. Changing it does not approve, decline, refund or block the payment.

Exported columns:

```text
TransactionID,model_score,review_suggested,decision
```

Exports contain the entire loaded queue, not only visible rows. Decisions are not saved in a database and should be exported before refreshing or closing the page.

## System architecture

```mermaid
flowchart LR
    D[IEEE-CIS data] --> P[Python preparation and training]
    P --> M[Selected LightGBM model]
    M --> J[JSON model and input rules]
    J --> H[Static website hosting]
    H --> B[User browser]
    C[Compatible payment CSV] --> W[Browser worker: validate and score]
    B --> W
    W --> Q[Ranked review queue]
    Q --> R[Human review decisions]
    R --> E[CSV export]
    J -. separate local option .-> A[FastAPI prediction service]
```

The public site is static HTML, CSS and JavaScript hosted on OpenAI Sites. The local FastAPI service is a separate option; the public website does not depend on that API. The source has no frontend build step or React dependency.

## Model development

The labeled IEEE-CIS dataset contains **590,540 transactions**. A left join on `TransactionID` retains transactions without identity records and produces 434 joined fields.

- Split chronologically: **413,378 training**, **88,581 validation**, **88,581 historical test** payments.
- Set aside the ID, time and fraud label; remove one constant field and nine fields with more than 95% training missingness.
- Keep **379 numeric** and **42 categorical** predictors.
- Numeric inputs use training medians plus missing indicators: 379 × 2 = **758 inputs**.
- Categorical inputs use 16 hash bins plus a missing indicator: 42 × 17 = **714 inputs**.
- Total: **1,472 encoded inputs**. Only Logistic Regression uses training-fitted scaling.
- Compare fixed configurations of LightGBM, XGBoost, CatBoost, Random Forest and Logistic Regression. CatBoost receives the same encoded features rather than native categorical inputs.

## Model evaluation

Selection used **frauds found within the top 1,000 validation scores**, with validation average precision as the tie-breaker. Each model's classification threshold was chosen using validation F1.

| Model | Validation frauds in top 1,000 | Historical test frauds in top 1,000 | Test average precision | Test F1 |
|---|---:|---:|---:|---:|
| **LightGBM** | **914** | **869** | **0.535** | 51.1% |
| XGBoost | 911 | 869 | 0.534 | **51.8%** |
| CatBoost | 890 | 853 | 0.512 | 49.8% |
| Random Forest | 762 | 818 | 0.455 | 44.2% |
| Logistic Regression | 730 | 10 | 0.177 | 32.8% |

**Why LightGBM?** It narrowly led the chosen validation measure: three more frauds within the same 1,000-review budget. On later historical payments, LightGBM and XGBoost tied at 869 in the top 1,000. XGBoost had the higher threshold-based F1. The selection is defensible under the stated validation rule; it does not establish that LightGBM is universally better.

The saved aggregate results are in [`results/`](results/) and [`dist/metrics.json`](dist/metrics.json). The earlier Random Forest pilot had already examined this historical test period, so these results are not a fresh blind benchmark. Logistic Regression had 1,045 payments tied at its maximum score, making its top-1,000 result sensitive to tie order.

## Optional local API

The Python service provides health, aggregate metrics and batch prediction endpoints. To run it separately:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On Windows, activate with `.venv\Scripts\activate` instead.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Loaded model name and version |
| `GET /api/metrics` | Saved aggregate evaluation |
| `POST /api/predict` | JSON object containing a `transactions` list |
| `GET /docs` | Interactive API documentation |

The local API retains a **2,000-record JSON batch limit**. This is separate from the browser's 100 MB CSV limit. It is a development service without authentication or persistent cases; binding to localhost is the default documented setup.

## Reproduce the research

See [the reproduction guide](docs/REPRODUCING.md). The included export can run immediately; retraining requires authorized access to the IEEE-CIS competition dataset and substantially more RAM and time. Raw data, row-level predictions, cleaned files and fitted estimator binaries are not included in this repository.

## Repository map

```text
FraudGuard-AI/
├── README.md
├── dist/                    # Current website, exported model and synthetic examples
│   ├── index.html           # Page layout
│   ├── style.css            # Responsive styling
│   ├── app.js               # Review workflow and notifications
│   ├── engine.js            # Preprocessing, model scoring and CSV validation
│   ├── upload-worker.js     # Background file processing
│   ├── model.json           # Exported model and feature contract
│   ├── examples.json        # Synthetic demonstration inputs
│   ├── metrics.json         # Aggregate historical results
│   └── fonts/               # Manrope files and their OFL notice
├── app.py                   # Optional local FastAPI service
├── inference.py             # Python implementation of exported-model scoring
├── train.py                 # Audit, cleaning and baseline training
├── compare_models.py        # Five-model comparison
├── export_selected.py       # Validation-based selection and export
├── prepare_unlabeled.py     # Separate processing of unlabeled source records
├── finalize_artifacts.py    # Local research artifact assembly
├── verify_source.py         # Source-data reconciliation
├── test_csv.js              # Dataset-free CSV contract checks
├── test_release.js          # Dataset-free JavaScript/Python scoring checks
├── test_pipeline.py         # Full checks requiring private training artifacts
├── requirements-api.txt     # Minimal local API dependencies
├── requirements.txt         # Recorded research environment dependencies
├── results/                 # Aggregate comparison results only
└── docs/                    # Screenshots, reproduction and GitHub upload guides
```

## Limitations

- The model is evaluated on historical IEEE-CIS data, not on a specific merchant's current transactions.
- Synthetic examples demonstrate behavior; they do not measure real-business fraud accuracy.
- Missing inputs, hashed-category collisions and changing transaction patterns can affect results.
- There are no accounts, shared assignments, persistent review cases or audit logs.
- There is no live payment integration or automatic payment blocking.
- Large files need browser memory and time. Displaying every row can be slower than a limited view.

## Future scope

- Support common merchant export formats using meaningful data mappings and a model trained on those fields.
- Evaluate on fresh, representative transactions with confirmed outcomes.
- Calibrate probabilities and compare fraud capture at different review capacities.
- Add useful explanations for individual predictions.
- Introduce secure accounts, saved cases, assignments and audit history.
- Evaluate server-side processing and payment-system integrations for larger workflows.

## Data and acknowledgements

IEEE-CIS competition data must be obtained separately through its authorized distribution. Dataset access and reuse remain subject to the applicable terms. Manrope's font license is included at [`dist/fonts/OFL.txt`](dist/fonts/OFL.txt). Python dependencies retain their respective licenses.

This package does not assign a new license to the project source. The repository owner can add a license after deciding the intended reuse terms.

---

**FraudGuard AI · Harsh Patel · AAI 627 · Current website snapshot: December 3, 2026**
