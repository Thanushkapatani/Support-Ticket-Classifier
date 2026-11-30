# Support ticket acceptance review

## Billing complaint

The acceptance report described a duplicate payment, a three-day wait without a response, and explicit urgency. Case N01 reconstructs those details and adds courtesy language. The original VADER path scored the wording positive. Words such as “help” and “thank you” can carry more lexical weight than a factual complaint such as “charged twice.” Early retrieval also discarded all articles outside the predicted category, and the drafting gate withheld replies when the category was uncertain.

Urgency now scores a reported duplicate payment, an elapsed nonresponse of at least 48 hours, and explicit urgency as separate signals. In N01 they produce a High recommendation. A single reported duplicate payment, a long wait on its own, or the word “urgent” on its own does not reach High. A widespread outage or a confirmed security incident remains a separate Critical path. Hypothetical charges and successful reversals do not add duplicate-payment evidence.

Retrieval combines text similarity with predicted category. A specific, unresolved duplicate-payment cue can support the billing article even when the category model disagrees. The suggestion stays in Manual Triage when category confidence is uncertain or the topics disagree. The assistant can return the cited offline draft for approval and skips provider calls for those cases. Critical or unsupported cases still withhold drafts. The demo article asks for an invoice or masked transaction reference and does not offer a refund or state a company policy.

## Sentiment comparison

[The evaluation dataset](../data/evaluation/support_sentiment.csv) contains 36 support examples written and labeled case by case with a review note. It is separate from the training workbook. It covers 12 complaints, 12 factual or hypothetical requests, and 12 positive outcomes. Examples include polite complaints, sarcasm, factual scope and timing, service outages, follow-up delays, and completed refunds. Labels use the unresolved issue as the main tone when it conflicts with a courtesy sign-off. The examples were prepared for this task and have not been independently reviewed by support agents. Results are exploratory and do not represent accuracy on live traffic.

The comparison runs raw VADER, the new offline support fallback, and the raw pretrained CardiffNLP RoBERTa model exported by Xenova. The offline fallback preserves VADER's numeric score and can override the label when an explicit unresolved payment or delay makes the score misleading. The application uses the same narrow context check if the optional transformer misreads such a complaint. Raw transformer results evaluate the model itself. The transformer is pretrained on social-media sentiment data, and it may misread support terminology or sarcasm.


| Method | Correct cases | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Raw VADER | 26/36 | 72.2% | 0.713 |
| Offline VADER with support context | 31/36 | 86.1% | 0.861 |
| Pretrained RoBERTa, quantized ONNX | 36/36 | 100% | 1.000 |

Both improved paths classified N01 as Negative. The fallback still missed two negative and three neutral cases, so the optional transformer gives a useful comparison for mixed or indirect wording. RoBERTa's 36/36 result is limited to this small, hand-labeled development set. A fresh evaluation using independently labeled customer tickets is required before estimating generalization. [Per-case results, model revision, and confusion matrices](triage/support-sentiment-evaluation.json) · [Evaluation run](https://github.com/Thanushkapatani/Support-Ticket-Classifier/actions/runs/46375761235)

## Run locally

The default application needs no additional model or download. Use the optional dependencies to enable locally run RoBERTa.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[sentiment]"
.\.venv\Scripts\ticket-classifier.exe install-sentiment --directory artifacts/sentiment
.\.venv\Scripts\ticket-classifier.exe evaluate-sentiment data/evaluation/support_sentiment.csv --model-dir artifacts/sentiment
$env:TICKET_SENTIMENT_MODEL_DIR = (Resolve-Path artifacts/sentiment).Path
.\.venv\Scripts\ticket-dashboard.exe
```

The download is an explicit setup step. Ticket text is scored locally. If the configured model fails to load or run, the analyzer returns the lightweight fallback with a review reason. The dashboard distinguishes raw VADER scores from transformer tone scores. The scores are signals for tone review and are not calibrated accuracy estimates.
