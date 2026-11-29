# Support Ticket Classifier

Train a text classifier to route customer support tickets into categories. The project includes a synthetic example dataset and a command-line interface for exploring data, evaluating a model, and classifying new tickets.

## Quick start

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
ticket-classifier explore data/sample_tickets.csv
ticket-classifier train data/sample_tickets.csv --model tickets.joblib
ticket-classifier predict --model tickets.joblib "I forgot my password and cannot sign in"
```

The prediction command returns a JSON object with a `category` field. Load only model files you trust and use the same dependency versions for training and prediction.

## Training data and evaluation

The UTF-8 training CSV needs `text` and `category` columns. Each record needs ticket text containing at least one word and a nonempty category. Training requires at least two categories with at least two tickets each. The bundled CSV has 75 synthetic tickets across account access, billing, shipping, subscription, and technical support.

The classifier strips HTML tags and URLs, normalizes whitespace and case, and uses TF-IDF word unigrams and bigrams with logistic regression that weights categories inversely by their frequency. Training reserves approximately one quarter of each category for evaluation, with at least one ticket from each category in both partitions. The JSON report includes holdout accuracy, macro F1, per-category metrics, and accuracy for a most-frequent-category baseline. Use `--seed` to change the split. After evaluation, the command refits on the full dataset and saves the model.

The sample dataset supports a local demonstration. Evaluate a model with representative labeled tickets from your support workflow to measure its performance in that workflow.

## Build and test

```bash
python -m pip install -e . build
python -m build
python -m unittest discover -s tests -v
```
