# Project roadmap

The portfolio project will progress through one pull request per phase. Each PR should include reproduction steps, tests, and an explanation of what changed and how it was evaluated.

| Phase | Pull request scope | Evidence before advancing |
| --- | --- | --- |
| 1. Category baseline | Audit the uploaded workbook, compare TF-IDF models with duplicate-aware evaluation, and save a model for individual CLI analysis. | PR #1 contains the measured results, confusion matrix, and caveats. |
| 2. Data quality and model optimization | Export traceable cleaned records and label-review flags, screen all template pairs, and tune category models with grouped validation. | PR #1 contains the grouped comparison, data recommendation, and independent-test limitation. |
| 3. Priority prediction | Review how Critical, High, Medium, and Low are assigned. Test intake-time fields such as product area, verified SLA or impact signals when available, and ticket text. Compare against a simple triage rule. | Document label provenance and conflicting examples. Evaluate with duplicate-aware folds and report Critical recall, macro F1, and cases that need manual triage. |
| 4. Sentiment analysis | Define a reviewed tone taxonomy and decide how to represent urgency separately. Collect distinct, labeled examples, with attention to the rare Positive class. Benchmark only once the labels are reviewable. | Publish the annotation guide, disagreement analysis, class support, and per-class metrics. |
| 5. LLM resolution suggestions and routing | Generate editable drafts grounded in approved help articles or reviewed historical notes. Recommend queues through an explicit category-to-queue mapping with a manual fallback. | Review grounding, actionable steps, and privacy on held-out cases. Test failure modes, uncertain categories, unsupported requests, and manual approval flows. |
| 6. FastAPI service | Expose individual analysis and a bounded CSV/XLSX batch endpoint with input validation and per-row errors. Load versioned model artifacts and include a health endpoint. | Verify request schemas, inference parity with the CLI, batch limits, empty inputs, and provider failure handling. |
| 7. Streamlit interface | Add a single-ticket form, bulk file upload and export, an analytics dashboard, and model performance views with data and model version labels. | Test the individual and batch flows, chart totals, empty states, and how users review suggestions before acting. |
| 8. Deployment and pilot | Package configuration and secrets for a hosted demo, use approved demo data, and monitor errors, latency, routing overrides, and resolution times. | Run smoke tests after deployment. Establish the human-triage baseline and compare a pilot with a similar ticket mix and a defined review window. |

The business objective is a **60% reduction in mean time to resolution**. Measure time from ticket creation to resolution, report how unresolved tickets are handled, and compare equivalent cohorts. Track suggestion acceptance, routing overrides, and resolution quality alongside speed. No reduction has been measured in the current phase.
