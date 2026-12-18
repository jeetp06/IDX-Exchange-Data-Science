# IDX Exchange | California single-family home valuation

## Final presentation and prediction demo

[Demo setup and tests](handoff/DEMO.md) | [Final model card](FINAL_MODEL_CARD.md)

Run these commands from the project root in the prepared Windows environment. For a separate checkout, first configure the trusted private folder as described in the demo guide.

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
~~~

Choose **Estimate sale price** with the example values. The app only loads the frozen pipeline. For a separate CLI comparison and input checks, run ` .\.venv\Scripts\python.exe scripts/check_demo.py ` in another terminal. Keep the model, boundaries, executed notebooks and internal results outside public Git.

[Field glossary](docs/METADATA_NOTES.md) | [Source distribution notes](docs/README.md)

Notebook source for the California single-family home price prediction internship project. Week 7 is `notebooks/week07_feature_importance.ipynb`; Week 8 is `notebooks/06_evaluation.ipynb`.

## Week 8 evaluation

Week 8 evaluates the saved Linear Regression, Decision Tree and Random Forest pipelines from Weeks 4–7. It calculates MAE, RMSE, R², MAPE, MdAPE and prediction bias, with price categories learned from training quantiles. April validation and May test results are labeled separately, as are all-cleaned and training-price-bounded populations. The April assessment is frozen before May predictions. May was examined in earlier project work and is not an untouched holdout.

## Weeks 9 and 10

- [Week 9 advanced modeling](notebooks/week09_advanced_modeling.ipynb) covers chronological hyperparameter search and April model comparison.
- [Week 10 final evaluation](notebooks/week10_final_evaluation.ipynb) covers final selection, robustness, retrospective May evaluation and inference.

The public notebooks contain cleared outputs. With the corresponding authorized local artifacts, run the notebooks to display tables and charts without retraining. From the project environment, run `python scripts/run_week9.py` and `python scripts/run_week10.py` to regenerate the artifacts, and use the matching `verify_week9.py` and `verify_week10.py` scripts to check them. The full Week 9 comparison uses optional packages `xgboost==3.4.1` and `lightgbm==4.7.0`. Retain the authorized data, district snapshot and verified earlier outputs described below.

To score the hypothetical example after running Week 10, use `python scripts/predict_sale_price.py docs/week10_example_property.json`.

## Run locally

Use the existing project Python environment, or install `requirements.txt` in a virtual environment. Execution requires authorized CRMLS files under `data/raw/`, the existing local district snapshot under `data/external/school_districts/`, and the saved Weeks 4–7 model artifacts and historical outputs. Those prerequisites are intentionally excluded from this repository; a fresh clone alone cannot reproduce the evaluation.

Open and execute `notebooks/06_evaluation.ipynb`, or run:

```powershell
.\.venv\Scripts\python.exe scripts\run_week8.py
.\.venv\Scripts\python.exe scripts\verify_week8.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Results are generated locally under `outputs/week08/`, including `metrics_summary.csv`, PNG/PDF figures, model inventory and verification evidence. The executed report is written to `docs/WEEK8_RESULTS.md`. Earlier project outputs are preserved.

## Data sharing

Raw or transformed MLS records, fitted models, predictions, licensed aggregate results, credentials and executed notebook outputs must remain local. Public notebooks have saved outputs removed. The ignore rules protect the data, external snapshots and generated outputs. Do not publish generated results reports without the applicable sharing authorization.
