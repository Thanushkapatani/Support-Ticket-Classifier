# Project roadmap

PR #1 contains the category baseline, dataset quality work, unified triage, grounded resolution drafts, and the local API and dashboard. The final review records the release scope and merge checks. [Final review](docs/FINAL_REVIEW.md) Subsequent phases should include reproduction steps, tests, and an explanation of how the change was evaluated.

| Phase | Pull request scope | Evidence before advancing |
| --- | --- | --- |
| 1. Category baseline | Audit the uploaded workbook, compare TF-IDF models with duplicate-aware evaluation, and save a model for individual CLI analysis. | PR #1 contains the measured results, confusion matrix, and caveats. |
| 2. Data quality and model optimization | Export traceable cleaned records and label-review flags, screen all template pairs, and tune category models with grouped validation. | PR #1 contains the grouped comparison, data recommendation, and independent-test limitation. |
| 3. Priority recommendation | Audit competing priority labels and implement four explainable urgency levels using ticket text and optional verified intake context. | PR #1 includes rules, review flags, and an evaluator for independently reviewed records. Subsequent validation should measure critical recall, macro F1, and review volume. |
| 4. Sentiment and unified analysis | Add VADER tone scores and combine category, priority, and sentiment into one configurable JSON output. | PR #1 includes the pipeline and workbook audit. Collect a separate tone-labeled set and publish class support, agreement, and per-class metrics. |
| 5. LLM resolution suggestions and routing | Retrieve from labeled demo articles, compose reviewable drafts with optional model-selected snippets, and recommend queues through configurable rules. | PR #1 covers mock-provider calls, validation and fallbacks. A future pilot needs approved articles, authorized live-provider checks, and agent review of draft usefulness and routing. |
| 6. FastAPI and Streamlit application | Serve validated single-ticket, resolution, and bounded batch requests. Provide six dashboard pages, session charts, downloads, model evaluation views, and a cross-platform launcher. | PR #1 includes API and dashboard integration tests plus local workflow verification. |
| 7. Deployment and pilot | Package configuration and secrets for a hosted demo, use approved demo data, and monitor errors, latency, routing overrides, and resolution times. | Run smoke tests after deployment. Establish the human-triage baseline and compare a pilot with a similar ticket mix and a defined review window. |

The business objective is a **60% reduction in mean time to resolution**. Measure time from ticket creation to resolution, report how unresolved tickets are handled, and compare equivalent cohorts. Track suggestion acceptance, routing overrides, and resolution quality alongside speed. No reduction has been measured in the current phase.
