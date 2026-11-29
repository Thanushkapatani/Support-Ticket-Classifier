# Workbook audit and category benchmark

This page records the initial workbook baseline. The current CLI trains with nested grouped validation. [Data quality and optimization](DATA_QUALITY_AND_OPTIMIZATION.md)

## Data examined

The workbook contains a 500-row, 24-column ticket sheet, a summary dashboard, and a data dictionary. The analysis uses the `Support Tickets Dataset` sheet for records and the dictionary to interpret fields. The audit JSON records every column's stored type, missing count, and number of distinct nonmissing values, plus the workbook's SHA-256 fingerprint. [Dataset audit JSON](results/dataset-audit.json)

### Feature and target inventory

| Workbook fields | Role and decision |
| --- | --- |
| Ticket Body | The only current model feature. It is the message available when a ticket arrives. |
| Category (Label) | The workbook's seven-class category target. |
| Subject, Subcategory | Subject starts with the labeled subcategory on all 500 rows. Each of the 36 subcategories maps to one category. Both fields would give the model a shortcut. |
| AI Predicted Category, AI Confidence Score | The prediction is a one-to-one recoding of the category across all 500 rows. The dictionary describes the confidence score as simulated. Both fields are excluded. |
| Ticket ID, Client Name | Identifiers for audit and grouping. Excluding them keeps the model from learning ticket IDs or client identities. |
| Created Date, Client Tier, Plan, Channel, Product Area | Candidate intake context. Excluded in this phase. A future experiment should verify availability and whether the fields add signal for new tickets. |
| Priority, Sentiment | Candidate classification targets with complete labels and conflicting assignments for identical text. Both are excluded as category inputs. |
| Status, Assigned Agent, Internal Notes, Tags | Operational fields. They can be set during triage or later, and the tags include category-related terms. Their intake availability or independence from the target is unverified. |
| Resolved Date, Resolution Time (hrs), Resolution Note, Auto-Resolved by AI, CSAT Score (1-5) | Historical outcome and workflow fields. Resolution time and CSAT are possible numeric targets, auto-resolution is a possible binary target, and notes may help curate resolution references. These fields are excluded from category prediction. |

### Missing values, duplicates, and class balance

- All 500 bodies have usable text, and every row has category, priority, and sentiment labels. Four fields are missing on the same 242 rows: resolved date, resolution time, resolution note, and CSAT. Every missing entry in these four fields belongs to an open, in-progress, or pending-customer ticket. Internal notes are missing on 404 rows. The data audit treats whitespace-only values as missing and keeps outcome fields out of training.
- There are zero duplicate full rows and zero repeated ticket IDs. There are **174 distinct exact bodies**, so 326 rows repeat a body already present. Text normalization reveals **44 distinct templates**. All 44 have consistent category labels.
- At row level, the smallest category has 57 tickets and the largest 90. Onboarding & Setup, Performance & Downtime, and SLA & Compliance each have only five distinct templates despite having 72 to 90 rows. The positive sentiment label has 16 rows, or 3.2% of the workbook.

![Counts for category, priority, and sentiment labels](results/label-distributions.png)

![Missing-value counts and ticket body length distribution](results/data-quality.png)

### Priority and sentiment assessment

| Target | Available labels | Conflicts in identical raw bodies | Assessment |
| --- | --- | --- | --- |
| Priority | Medium 168, High 150, Critical 97, Low 85 | 43 body groups, covering 361 rows | The labels make a supervised experiment possible. Whether priority can be inferred reliably at intake requires checking triage rules and whether an impact or SLA field is available when the ticket arrives. |
| Sentiment | Negative 160, Urgent 144, Frustrated 92, Neutral 88, Positive 16 | 45 body groups, covering 365 rows | The workbook calls these labels inferred and mixes urgency with emotional tone. A reviewed labeling guide and more distinct positive texts are needed before treating it as dependable supervision. |

After normalization, every template contains more than one priority and more than one sentiment label. A body-only classifier sees identical input within each template and cannot reconstruct the different row-level assignments. Context may explain some priority differences, while the source and consistency of the sentiment labels need review. Neither target was trained or relabeled in this phase.

## How the category experiment works

1. **Clean the ticket body.** Decode HTML entities, remove markup and URLs, lowercase text, and tokenize it. Replace variable dates, email addresses, and numbers with placeholders. The workbook also repeats a few patterns with substituted plan names and a transfer-of-ownership recipient, which the normalizer masks in those contexts. This keeps a date or ID change from turning the same message into a new evaluation example. The rules are workbook-specific and cannot catch every possible paraphrase.
2. **Give each template one vote.** Collapse rows with identical normalized wording into one template. Splitting the 500 rows at random would put repeated wording on both sides and reward memorization. Deduplication also keeps common templates from dominating the reported metrics. Training rejects any template with conflicting category labels so it cannot silently select one.
3. **Turn text into numeric features.** TF-IDF counts words and neighboring word pairs, giving more weight to terms that appear in fewer tickets. Pairs can capture phrases such as “audit log.” Vocabulary and weights are fitted inside each fold using the training portion, so held-out text has no influence on either.
4. **Compare simple models on the same five folds.** A stratified split keeps each category represented while each template gets exactly one out-of-fold prediction. The fold sizes are 9, 9, 9, 9, and 8. The most-frequent model tests the value of using any text at all. Complement Naive Bayes is a fast comparison for sparse text, logistic regression learns weighted relationships between words and labels, and a linear SVM learns boundaries between categories in the same sparse representation. Logistic regression and SVM weight classes inversely to their training-fold frequency.
5. **Choose by macro F1 and refit.** Accuracy is the fraction of correct predictions. Precision asks how often a predicted category was right, and recall asks how many examples of that category were found. F1 balances precision and recall, and a macro average gives each category equal weight. The highest macro F1 wins among the learned models, with accuracy as a tiebreaker. The winner is then fitted on all 44 templates for CLI predictions.

## Measured results

The table pools the 44 out-of-fold predictions for each model. The source JSON gives full precision, recall, F1, support, and confusion matrices for every category and model. [Benchmark JSON](results/model-comparison.json)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Most Frequent | 11.4% | 0.049 | 0.092 | 0.063 |
| Logistic Regression | 52.3% | 0.479 | 0.486 | 0.473 |
| Complement Naive Bayes | 50.0% | 0.496 | 0.474 | 0.467 |
| Linear SVM | **54.5%** | **0.496** | **0.503** | **0.486** |

The most-frequent label is recomputed on each training fold and can change between folds. The linear SVM had seven correct Feature Request predictions out of eight, but only one correct prediction each for Account Management, Onboarding & Setup, and Performance & Downtime. Three of the five Performance & Downtime templates were predicted as Technical Bug. These confusions point to categories that need more distinct wording and clearer examples.

![Accuracy, macro precision, macro recall, and macro F1 by model](results/model-comparison.png)

![Linear SVM confusion matrix with actual categories as rows and predicted categories as columns](results/confusion-matrix.png)

The folds are both the model comparison and the basis for selection. They provide an exploratory estimate for this workbook. With 44 templates and only five to eight per category, individual errors materially affect the scores. A separate set of independently collected tickets is needed to validate generalization and any routing thresholds. The workbook dashboard and the classifier benchmark provide no measurement of a resolution-time reduction.
