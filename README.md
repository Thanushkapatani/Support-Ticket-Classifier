# Intelligent Support Ticket Classifier & Auto-Resolver

This portfolio project builds a support-ticket triage and resolution assistant in stages. The current phase audits repeated wording and label disagreements in the uploaded workbook, exports a cleaned dataset, and compares category classifiers using grouped validation. [Project roadmap](PROJECT_ROADMAP.md)

## Run the current phase

Use Python 3.10 or newer and run the commands from the repository root. The checked-in evaluation used Python 3.12 and seed 42. The model comparison records the source workbook fingerprint, dependency versions, and exact validation groups.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

ticket-classifier explore "support tickets dataset.xlsx" --report-dir docs/results
ticket-classifier quality "support tickets dataset.xlsx" --cleaned data/cleaned_tickets.csv --report-dir docs/optimization
ticket-classifier train "support tickets dataset.xlsx" --model category.joblib --report-dir docs/optimization
ticket-classifier predict --model category.joblib "My invoice shows the wrong amount"
```

`explore` audits the workbook's columns. `quality` writes a cleaned CSV with source row references and review flags, plus template and similarity reports. `train` applies the same cleaning and grouping rules, compares models, and saves the pipeline chosen by grouped tuning. `predict` returns a category for one ticket body. Load saved models you trust in the same dependency environment used for training.

The CLI also accepts a UTF-8 CSV with `text` and `category` columns for its original holdout workflow. Use the workbook commands to reproduce the grouped evaluation.

## Findings

- The 500 workbook rows contain 174 distinct exact bodies, 44 normalized templates, and 43 validation groups. One pair shares a long phrase across two categories. Both labels were preserved and flagged for review. Exact bodies disagree on priority in 43 groups and sentiment in 45. [Quality report and charts](docs/DATA_QUALITY_AND_OPTIMIZATION.md)
- Across four grouped outer folds, tuned logistic regression reached **50.0% accuracy and 0.468 macro F1**. The previous SVM configuration reached **47.7% and 0.438** on the same folds. The procedure that also selected a model family within each fold reached **47.7% and 0.437**. An independently collected test set is needed to validate an improvement. [Grouped model comparison](docs/optimization/model-comparison.json)
- Priority and sentiment prediction await label review. The **60% reduction in mean time to resolution** remains a project objective. [Remaining phases](PROJECT_ROADMAP.md)

## Build and test

```bash
python -m pip install build
python -m build
python -m unittest discover -s tests -v
```
