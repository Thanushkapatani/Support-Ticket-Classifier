# Intelligent Support Ticket Classifier & Auto-Resolver

This portfolio project builds a support-ticket triage and resolution assistant in stages. The current phase trains a category classifier on the repository workbook and publishes the data audit, model comparison, and confusion matrix. The remaining features are tracked in the [project roadmap](PROJECT_ROADMAP.md).

## Run the current phase

Use Python 3.10 or newer and run the commands from the repository root. The checked-in benchmark ran on Python 3.12 with seed 42. The [benchmark JSON](docs/results/model-comparison.json) records the workbook fingerprint and dependency versions.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

ticket-classifier explore "support tickets dataset.xlsx" --report-dir docs/results
ticket-classifier train "support tickets dataset.xlsx" --model category.joblib --report-dir docs/results
ticket-classifier predict --model category.joblib "My invoice shows the wrong amount"
```

`explore` audits the `Support Tickets Dataset` sheet. `train` prints the benchmark and saves the selected pipeline. `predict` accepts one ticket body and returns a JSON object with a `category` field. Each report command writes JSON and PNGs when given `--report-dir`. Load model files you trust in the same dependency environment used for training.

The CLI also accepts a UTF-8 CSV with `text` and `category` columns for its original holdout workflow. Use the workbook commands to reproduce the portfolio benchmark.

## What the workbook shows

The workbook has **500 rows, 24 columns, and seven category labels**. The category counts range from 57 to 90 rows, but repeated text leaves **44 distinct ticket templates**, with five to eight per category. Every subject begins with its subcategory, which in turn identifies the category. The classifier therefore uses the ticket body alone.

The **linear SVM** correctly classified 24 of 44 templates across five stratified folds, reaching **54.5% accuracy** and **0.486 macro F1**. The most-frequent baseline reached 11.4% accuracy. The score comes from the same cross-validation used to select the model. Performance on independent support tickets and any effect on resolution time remain unmeasured.

Priority and sentiment labels are populated, but identical ticket bodies regularly have different labels. The current phase audits those fields and leaves their prediction to later PRs. The **60% reduction in mean time to resolution** is a project objective.

- [Data audit, feature inventory, modeling decisions, and results](docs/WORKBOOK_ANALYSIS.md)
- [Remaining implementation phases](PROJECT_ROADMAP.md)

## Build and test

```bash
python -m pip install build
python -m build
python -m unittest discover -s tests -v
```
