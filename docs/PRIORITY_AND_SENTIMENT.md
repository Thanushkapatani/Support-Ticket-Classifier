# Priority, sentiment, and unified ticket analysis

## What the workbook supports

The original workbook and cleaned export retain their recorded labels. The reproducible audit describes label consistency and how often the fixed rules or VADER return each output. [Workbook triage audit](triage/workbook-audit.json) · [Row-level conflict flags](../data/cleaned_tickets.csv)

| Historical field | Label counts | Identical bodies with multiple labels |
| --- | --- | --- |
| Priority | Medium 168, High 150, Critical 97, Low 85 | 43 groups covering 361 rows |
| Sentiment | Negative 160, Urgent 144, Frustrated 92, Neutral 88, Positive 16 | 45 groups covering 365 rows |

There are 174 distinct exact bodies. Of those, 124 appear only once and seven repeat with one consistent priority label. Agreement on repeated rows cannot establish that the label is correct. After normalizing variables such as dates and IDs, all 44 templates contain conflicting priority labels and conflicting sentiment labels.

Identical text can only receive one output from a deterministic text-only classifier. Even an oracle that already knew the majority priority for each exact body could agree with at most **322 of 500 recorded labels (64.4%)**. On normalized bodies, that maximum is **251 of 500 (50.2%)**. These are upper bounds on agreement with the historical workbook and were computed from that same workbook. The disagreement shows why the body alone is insufficient to reproduce the recorded priority assignments reliably. Text can still provide useful evidence such as “the service is down.” A triager may also know the number of affected customers, an operational deadline, or whether an incident is confirmed.

No independently reviewed label set was identifiable in the workbook. On the 500 bodies using text alone, the rules recommended **11 low, 460 medium, 19 high, and 10 critical**. The priority component recommended human review on **484 rows**, largely because text supplied too little impact information. These counts describe rule coverage. They do not estimate accuracy. VADER returned 176 positive, 153 neutral, and 171 negative suggestions on the same bodies. The historical sentiment field combines emotion, tone, and urgency, and those counts cannot be compared as if they used the same labels.

## How priority works

The rules add points from signals available at intake. Each signal records its source, points, and a plain-language reason. Repeated use of the same signal still contributes its points once.

| Evidence | Default points |
| --- | ---: |
| Text report of a service outage | 5 |
| Widespread impact | 2 |
| Team impact supplied at intake | 1 |
| Business workflow blockage | 3 |
| Confirmed security incident supplied at intake | 7 |
| Reported potential security incident or data loss | 4 |
| Intake deadline within four hours | 2 |
| Reported duplicate charge or payment | 2 |
| Reported nonresponse for at least 48 hours | 2 |
| Urgency wording such as “ASAP” | 1 |
| Routine request or single-user scope | 0 |

High starts at four points. Critical starts at seven and also requires a reported widespread outage or a confirmed security incident supplied at intake. Medium has an evidence cutoff of two and is also the fallback when the evidence is sparse. Low requires routine request language without escalation signals. An outage with narrower scope can still receive high. A single word like “urgent” leads to medium with a request for more context. The rules look for common negations and qualifiers such as “service is not down,” “outage is resolved,” and “down for scheduled maintenance.”

Supply verified intake context with `--impact` (`unknown`, `single_user`, `team`, or `widespread`), `--business-blocked` or `--no-business-blocked`, `--deadline-hours`, and `--confirmed-security-incident` or `--no-confirmed-security-incident`. Omitted context is unknown. Explicit scope and blockage context take precedence over contradictory text evidence, and disagreements trigger review. Flagged critical cases need prompt confirmation. The rules use English phrase patterns and may miss synonyms, arbitrary negation or timelines, and paraphrases. Treat the score as an urgency checklist and confirm the impact with the reporter.

## How sentiment and confidence work

The default offline analyzer uses VADER with an explicit context check for unresolved duplicate payments or prolonged waits. VADER uses a published English sentiment dictionary plus rules for emphasis, including negation, punctuation, and capitalization. The pipeline strips markup and URLs while preserving those cues. The compound score summarizes tone on a scale from −1 to +1. The positive, neutral, and negative component scores describe the mix of language. They describe tone rather than prediction confidence. [VADER documentation](https://github.com/cjhutto/vaderSentiment)

The default compound cutoffs are −0.05 and +0.05. Scores in between are neutral, and equality meets the corresponding polarity cutoff. Scores near a boundary or with both positive and negative signals can ask for review. VADER was designed for general English social text, and technical jargon, sarcasm, and non-English text can affect its results. A ticket can be critical and written in a neutral tone. Sentiment therefore has no effect on urgency. The optional local RoBERTa model and separate sentiment comparison are documented in the acceptance review. [Support acceptance review](SUPPORT_UAT.md)

The category component reuses the trained TF-IDF model. Some models provide a raw category probability. The JSON exposes it as `uncalibrated_model_probability` when supported and when the body matches the model vocabulary. `confidence` is null because the available validation cannot establish category probability calibration. A configurable cutoff on the raw number is a heuristic for requesting review. Models without probability output and tickets with zero recognized features also request review.

## Run and configure the unified analysis

```bash
ticket-classifier analyze --model category.joblib --impact widespread \
  "The service is down for all our customers. We cannot access the system."
ticket-classifier audit-triage "support tickets dataset.xlsx"
```

`analyze` returns `category`, `priority`, `sentiment`, `human_review`, and the effective `thresholds`. Review reasons are grouped by component. Both audit and analysis support `--config thresholds.json` with optional overrides. For example, a more conservative review configuration could contain the following.

```json
{
  "category_review_below": 0.65,
  "urgent_deadline_hours": 2,
  "sentiment_review_margin": 0.04
}
```

Other configurable keys are `priority_medium`, `priority_high`, `priority_critical`, `sentiment_negative`, `sentiment_positive`, and `mixed_sentiment_min`. Score and cutoff values are reported with the output so a run can be reproduced.

## Evaluate when reviewed labels are available

Use a separate UTF-8 CSV with `text,priority,reviewed` headers. Mark an independently reviewed label `true` in the `reviewed` column and other records `false`. The evaluator excludes false rows. Optional columns are `impact`, `business_blocked`, `deadline_hours`, and `confirmed_security_incident`. Include only context available at intake. Blank optional fields mean unknown. Use the four priority labels in any capitalization and true or false for Boolean context.

```bash
ticket-classifier evaluate-priority reviewed_priority.csv --config thresholds.json
```

The evaluator reports class support, accuracy, per-priority precision, recall and F1, macro averages, and a confusion matrix ordered low through critical. The macro averages include all four levels, so check support before interpreting them. Use a written prioritization policy, separate duplicate incidents, and set aside the reviewed evaluation set before adjusting thresholds. The automated tests verify rule behavior and evaluation mechanics on small fixtures. Independently measured priority and sentiment performance remains open.

## Placement interview discussion

- **Why use different methods for each output?** Category has a consistent target, so the project learns from examples. Priority needs impact context and explainable escalation. VADER provides a starting point for tone without learning inconsistent workbook labels.
- **Why keep confidence separate from raw probability?** A model can emit a large number from its scoring formula. Calibration requires testing whether similarly scored predictions are correct at the corresponding rate on independent data.
- **Why send so many cases to review?** When someone says “urgent” without explaining the impact, the tool can highlight that evidence and ask a targeted question. The human triager can supply the information the text lacks.

Continue with retrieval, prompts, hallucinations, and ticket routing in the [Phase 5 placement interview guide](RESOLUTION_AND_ROUTING.md#placement-interview-discussion).
