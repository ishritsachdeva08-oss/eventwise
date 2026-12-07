# EventWise - School-Event Resource Estimator
CBSE Class XII AI (843) capstone. Estimates chairs, water (20 L containers and 500 ml bottles) and tables for a
school event from information known before the event. **All data is synthetic** (made by `src/generate_data.py`);
the scores show how the workflow works, not real-school accuracy.

**Live website:** `https://<your-github-username>.github.io/<repository-name>/`

## Run the project on your computer (Windows / Spyder / Jupyter)
1. `pip install -r requirements.txt`
2. **Spyder:** open `eventwise_pipeline.py`, press F5 (or run cell by cell with Ctrl+Enter).
   **Jupyter:** `jupyter notebook EventWise.ipynb` -> Run All.
3. Outputs appear in `outputs/` (charts, Excel workbook, model files, `model_export.json` for the website).

## What is in this repository
| File | Purpose |
|---|---|
| eventwise_pipeline.py / EventWise.ipynb | Full 10-stage project (same code) |
| src/generate_data.py | Seeded synthetic dataset generator |
| src/build_web.py | Puts `outputs/model_export.json` into `web/template.html` -> `docs/index.html` (the website) |
| src/build_docs.py | Builds the report and logbook PDFs (not stored here) |
| src/check_real_data.py | Checks a real data file before use |
| web/template.html | Source of the website (HTML + JavaScript, runs the model in the browser) |
| .github/workflows/pages.yml | Publishes the website on GitHub Pages automatically |
| data/, outputs/ | synthetic data, charts, Excel workbook, model files |

## Model in one paragraph
Linear Regression with interaction features (attendance x event type, attendance x duration x event type) is
deployed. It is compared with a tuned Decision Tree, a tuned Random Forest and two baselines using a train-test
split, 5-fold cross-validation and a time-based check. Numbers are in `outputs/results_summary.json`.

## Publish the website on GitHub Pages
1. Create a free GitHub account -> **New repository** (Public, e.g. `eventwise`).
2. **Add file -> Upload files**, drag in the contents of the upload folder (keep the folders) -> **Commit changes**.
3. **Settings -> Pages -> Build and deployment -> Source: GitHub Actions**.
4. Open the **Actions** tab; the "Publish EventWise website" run turns green in 1-2 minutes. The link is shown
   in that run and under Settings -> Pages.
5. Google Sites: **Insert -> Embed -> By URL**, paste the link.

**Never upload real school data to a public repository.** Real data stays on your computer (`data/real_*` is ignored by git).

## Using real data later
`python src/check_real_data.py data/<file>.csv`, set `RAW_FILE` in `eventwise_pipeline.py`, rerun, then
`python src/build_notebook.py`, `python src/build_web.py`, `python src/build_docs.py <site-url> <repo-url>`.
