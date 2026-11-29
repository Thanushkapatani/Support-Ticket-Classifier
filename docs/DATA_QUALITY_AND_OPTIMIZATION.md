# Data quality and model optimization

## What changed

This phase uses the uploaded workbook and its original labels. The workbook remains byte-for-byte unchanged. The cleaned CSV retains all 500 records, original category, priority and sentiment values, source ticket IDs, and Excel row numbers. It adds a normalized body, duplicate counts, template and validation group IDs, category training eligibility, and separate review flags for each target. The CSV omits client metadata and fields that become available during resolution. [Cleaned dataset](../data/cleaned_tickets.csv) · [Source fingerprint and audit JSON](optimization/quality-audit.json)

## Duplicate and near-duplicate review

| Level | Result | Why it matters |
| --- | ---: | --- |
| Complete workbook rows | 0 repeated rows | Ticket IDs and metadata can differ even when the underlying text repeats. |
| Exact ticket bodies | 174 distinct, with 326 repeat rows | Exact duplicate wording is a direct source of evaluation leakage. |
| Normalized bodies | 44 templates, including 16 that contain multiple distinct raw bodies | Masking dates, numbers, emails, and specific substituted plan or person names collapses 130 additional raw variants. Each normalized template contributes one category example. |
| Near-duplicate candidate screening | 946 pairs screened, one linked pair | A small change in phrasing can survive normalization. Linking similar templates keeps them together in validation. |
| Validation groups | 43, including one with two templates | A group acts as an indivisible unit when splitting the data. |

Every normalized template is listed with its record count, raw-body count, original label counts, and review flags. The pair table shows the similarity scores and grouping decision for each of the 946 comparisons. [44-template inventory](optimization/template-inventory.csv) · [Pairwise comparison](optimization/template-pairs.csv)

The screening combines two signals. The first measures the fraction of characters in matching sequences across the full normalized texts. Pairs at or above 0.80 are linked. The second measures overlap in character fragments of two to five characters using cosine similarity. A pair can also be linked if its overlap is at least 0.42 and it has six consecutive shared words. The longer phrase condition prevents common short phrases and shared vocabulary from grouping unrelated tickets. The comparison uses wording alone. Category, priority, and sentiment are examined after grouping.

The only linked pair shares the opening “we are getting intermittent number errors.” One describes failing page loads, and the other describes failing REST API automation. Their full-text similarity is 0.557, character overlap is 0.531, and they share six opening words. The symptoms support keeping these as separate issues, so the 20 Performance & Downtime labels and 10 Technical Bug labels remain intact. The pair is flagged for human review and kept together in validation as a precaution. Thresholds were chosen after examining the workbook's wording, so this is an exploratory screening rule. It can miss differently worded paraphrases and may combine distinct incidents. A larger sample should validate the rule with reviewed examples.

![Workbook count through the stages of grouping, and rows flagged for each target](optimization/quality-counts.png)

![Full-text scores and the shared-phrase rule across all template pairs](optimization/similarity-screen.png)

## Label review

| Target | Exact bodies with conflicting labels | Normalized templates with conflicting labels | Validation groups with mixed labels |
| --- | --- | --- | --- |
| Category | 0 | 0 | 1 group, 30 rows |
| Priority | 43 groups, 361 rows | 44 templates, 500 rows | 43 groups, 500 rows |
| Sentiment | 45 groups, 365 rows | 44 templates, 500 rows | 43 groups, 500 rows |

To review a target, filter the CSV on its `*_exact_body_review`, `*_template_review`, or `*_group_review` column, then use `source_row` or `Ticket ID` to find the original record. Exact-body flags identify identical raw strings. Template flags include substitutions that normalization removes. Group flags may also indicate a pair with similar wording and different meanings. The three levels overlap.

A conflict on the category of the same normalized text makes that entire template ineligible for category training. This workbook has zero such conflicts. Templates with internally consistent categories in a mixed near-duplicate group retain their own labels while sharing a split. Priority and sentiment need human review before training. Priority may depend on intake-time impact or service commitments beyond the text, and the workbook's sentiment taxonomy mixes tone with urgency. Both targets have identical text with competing labels.

## How optimization was evaluated

1. **Keep the model's inputs available at intake.** The model sees normalized ticket bodies. Subject prefixes and related fields reveal the category, while assignments and resolution details come from the support workflow. The earlier workbook audit documents these exclusions. [Feature inventory](WORKBOOK_ANALYSIS.md)
2. **Hold out complete groups.** Four outer folds each hold out 11 templates, with 10 or 11 groups per fold. Each template receives one outer prediction. Both members of the flagged pair are held out together. Each outer training set is split into three inner folds that keep groups intact and include every category. The fold manifest in the JSON records the held-out templates and groups. [Validation manifest](optimization/model-comparison.json)
3. **Learn vocabulary inside each fold.** TF-IDF weights terms by how often they occur in a ticket and how rare they are across training tickets. Word features use individual words or words plus neighboring pairs. Character features use fragments of two to four or three to five characters inside word boundaries. Word pairs can capture a phrase like “audit log,” while character fragments can share evidence between forms like “billing” and “billed.” The model fits its TF-IDF vocabulary and weights inside each inner fit, which keeps held-out wording out of the learned features.
4. **Tune a small grid.** Logistic regression and linear SVM test regularization strengths using `C` values of 0.1, 1, and 10. Lower values penalize large coefficients more. Optional balanced class weights give rarer categories more influence. Multinomial Naive Bayes compares smoothing values of 0.1, 0.5, and 1, plus learned or uniform class priors. Smoothing helps with terms that rarely or never occur in a class. Each model family tests 24 configurations. The inner folds choose the setting with the highest mean macro F1, giving each category equal weight. The outer fold evaluates the chosen setting on unseen groups.
5. **Separate family comparison from automatic selection.** The per-family rows show how each tuned model performed. The “Inner-selected family” row scores a policy that also chooses the model family within each outer training set. The saved model applies that policy to all 44 eligible templates using fresh grouped tuning, which selected logistic regression with balanced weights, `C=10`, and two-to-four-character fragments. The reported family scores pool outer predictions, where settings can differ by fold.

## Measured results

The previous SVM used balanced class weights, `C=1`, and word unigrams and bigrams. It was rerun without tuning on exactly the same four outer folds. The old **54.5% accuracy and 0.486 macro F1** used five folds before the near-duplicate grouping and is kept for historical context. [Earlier benchmark](WORKBOOK_ANALYSIS.md#measured-results)

| Model or selection procedure | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Most Frequent | 15.9% | 0.039 | 0.128 | 0.058 |
| Previous Linear SVM, same folds | 47.7% | 0.475 | 0.450 | 0.438 |
| Tuned Logistic Regression | 50.0% | 0.502 | 0.478 | 0.468 |
| Tuned Multinomial Naive Bayes | 47.7% | 0.423 | 0.444 | 0.419 |
| Tuned Linear SVM | 50.0% | 0.498 | 0.468 | 0.457 |
| Inner-selected family | 47.7% | 0.478 | 0.450 | 0.437 |

Tuned logistic regression correctly classified 22 of 44 templates, one more than the previous fixed configuration. The family-selection procedure correctly classified 21 and had nearly the same macro F1 as the previous SVM. These small differences provide weak evidence for a repeatable gain. The results JSON includes per-category precision, recall, F1, supports, and confusion matrices for each row. [Full optimization results](optimization/model-comparison.json)

| Model family | Word-only accuracy / macro F1 | Character-only accuracy / macro F1 |
| --- | ---: | ---: |
| Logistic Regression | 50.0% / 0.468 | 43.2% / 0.407 |
| Multinomial Naive Bayes | 45.5% / 0.398 | 47.7% / 0.412 |
| Linear SVM | 50.0% / 0.457 | 56.8% / 0.563 |

Each feature-restricted comparison tunes the other settings on inner folds. Character-only SVM was the strongest observed feature variant. That finding comes from inspecting several results on the same outer predictions. It is a candidate for a follow-up on new tickets. The saved model follows the inner-selection procedure above.

![Grouped out-of-fold accuracy, precision, recall, and F1 by model](optimization/model-comparison.png)

![Out-of-fold logistic regression confusion matrix](optimization/confusion-matrix.png)

## Independent evaluation and data recommendation

The workbook has only 43 validation groups, with five to eight templates per category, and its content was already explored during the previous phase. A separate split would reduce the already small sets used for training and tuning and leave too few examples of each category for stable estimates. Nested grouped validation reuses the data efficiently but supplies no independent external test.

A larger, more diverse dataset is required before relying on the system for automated routing. Collect distinct incidents written by different customers, including unusual wording and categories that are easily confused. In this run the logistic-regression family found only one of six Account Management templates and one of five Onboarding & Setup templates. Review priority and sentiment labels against written guidelines. Reserve a newly collected, incident-grouped set before further feature or model selection, ideally from a later time period. Resolution-time improvement remains a project objective and requires a separate operational comparison.
