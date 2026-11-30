# Intelligent Support Ticket Classifier & Auto-Resolver

This portfolio project builds a support-ticket triage and resolution assistant in stages. The FastAPI backend and Streamlit dashboard bring category, priority, sentiment, routing, and grounded resolution drafts into a single local application. [Project roadmap](PROJECT_ROADMAP.md)

## Start the dashboard on Windows

From the repository root, run these commands in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\ticket-dashboard.exe
```

Open the [Streamlit dashboard](http://127.0.0.1:8501) or [Swagger API docs](http://127.0.0.1:8000/docs). The first launch trains the model if needed. Subsequent launches reuse it. The dashboard defaults to offline resolution. [Application guide, endpoints, and macOS/Linux startup](docs/APPLICATION.md)

## Run the CLI

Use Python 3.10 or newer and run the commands from the repository root. The checked-in evaluation used Python 3.12 and seed 42. The model comparison records the source workbook fingerprint, dependency versions, and exact validation groups.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

ticket-classifier explore "support tickets dataset.xlsx" --report-dir docs/results
ticket-classifier quality "support tickets dataset.xlsx" --cleaned data/cleaned_tickets.csv --report-dir docs/optimization
ticket-classifier train "support tickets dataset.xlsx" --model category.joblib --report-dir docs/optimization
ticket-classifier analyze --model category.joblib --impact widespread \
  "The service is down for all our customers."
ticket-classifier audit-triage "support tickets dataset.xlsx"
ticket-classifier resolve --model category.joblib "Can you help us set up email-to-ticket conversion?"
```

`explore` audits the workbook's columns. `quality` writes a cleaned CSV with source row references and review flags, plus template and similarity reports. `train` applies the same cleaning and grouping rules, compares models, and saves the pipeline chosen by grouped tuning. `analyze` returns category, priority, sentiment, and human-review reasons. `predict` still returns only the category. Supply a JSON file with `--config` to adjust thresholds. Load saved models you trust in the same dependency environment used for training.

`resolve` looks up labeled demo articles and returns an editable draft, references, and a queue recommendation. Every draft requires human review. The default mode is offline. Optional OpenAI-compatible and Ollama adapters require explicit `--use-llm` and environment settings. Provider behavior is covered by mock tests. Live integration remains unverified. [Provider setup and interview guide](docs/RESOLUTION_AND_ROUTING.md)

The CLI also accepts a UTF-8 CSV with `text` and `category` columns for a duplicate-aware grouped holdout. Use the workbook commands to reproduce the grouped evaluation.

## Customer ticket review cases

The dashboard works offline without model downloads. For an optional local pretrained sentiment model, install the `sentiment` extra and follow the setup instructions. The separate evaluation set contains 36 hand-labeled support scenarios with an annotation note for each label. [Ticket acceptance cases and sentiment evaluation](docs/SUPPORT_UAT.md)

## Findings

- The 500 workbook rows contain 174 distinct exact bodies, 44 normalized templates, and 43 validation groups. One pair shares a long phrase across two categories. Both labels were preserved and flagged for review. Exact bodies disagree on priority in 43 groups and sentiment in 45. [Quality report and charts](docs/DATA_QUALITY_AND_OPTIMIZATION.md)
- Across four grouped outer folds, tuned logistic regression reached **50.0% accuracy and 0.468 macro F1**. The previous SVM configuration reached **47.7% and 0.438** on the same folds. The procedure that also selected a model family within each fold reached **47.7% and 0.437**. An independently collected test set is needed to validate an improvement. [Grouped model comparison](docs/optimization/model-comparison.json)
- Identical ticket bodies receive conflicting labels across 361 priority rows and 365 sentiment rows. Priority uses intake evidence and review flags. Sentiment uses VADER's published lexicon. The workbook lacks independently reviewed references, so the audit reports coverage and label consistency. [Priority and sentiment guide](docs/PRIORITY_AND_SENTIMENT.md)
- The **60% reduction in mean time to resolution** remains a project objective. [Remaining phases](PROJECT_ROADMAP.md)

## Build and test

```bash
python -m pip install build
python -m build
python -m unittest discover -s tests -v
```
