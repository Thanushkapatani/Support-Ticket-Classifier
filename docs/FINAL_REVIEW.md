# Final code review and merge checks

## Findings addressed

| Area | Finding and correction |
| --- | --- |
| Evaluation leakage | The optional CSV trainer split rows, so repeated wording could inflate the holdout. CSV training now deduplicates normalized text, rejects conflicting labels for one normalized body, and groups near-duplicates before splitting. The existing workbook results still describe nested grouped evaluation with fitting inside each fold. |
| Priority assessment | A generic “all users” phrase could supply widespread impact even when the message said those users could still sign in. The rule now requires wording describing impact or a blocked action, or explicit intake scope. The saved workbook audit reproduced exactly. |
| Sentiment and knowledge | VADER and routing stay independent. Reviewed the citation allowlist and draft construction. Provider text can select stored article and step IDs, and every draft requires a human review decision. |
| Provider transport | The adapter previously buffered the response before checking selection length. It now enforces a 64 KiB response cap while reading, rejects unexpected compression, and uses explicit provider settings without implicit proxy or credential lookup. |
| Backend and dashboard | The API validates that saved metrics match their category labels, including confusion-matrix shape. The dashboard handles non-object responses and escapes spreadsheet formula or control-character prefixes in CSV exports. XLSX parsing discards external link data and maps malformed workbooks to a validation response. Local API host validation and direct HTTP sessions reinforce loopback defaults. |
| Installation | The documented PowerShell paths use standard Windows separators, and setup upgrades pip before installing packages. Cross-platform CI installs the wheel in a new environment, runs the complete suite, and starts the actual launcher without a saved model. |

The review included source and tracked history checks for common credential formats. Provider credentials come from server-side environment settings and local ignored files. Live calls need explicit server and client opt-in. Keep independently sourced or user-submitted credentials out of the workbook, prompts, and repository.

## Verification

- Run the automated suite with `python -m unittest discover -s tests -v` in the installed environment.
- Run `python tests/smoke_startup.py` from the repository checkout. It trains the workbook model with a fresh path containing spaces, starts both local services, verifies resolution citations, and sends all 500 workbook rows through the API.
- Check the native Windows and Linux results in the pull request's Checks tab. A Windows-target binary dependency download checks installability only. A green Windows runtime job is the required evidence for a completed native Windows verification.
- Follow the [exact PowerShell startup instructions](../README.md#start-the-dashboard-on-windows).

## Remaining limitations

- The workbook has 500 records but only 44 normalized templates and 43 validation groups. Nested grouped results measure this exploratory corpus. Workbook patterns informed normalization and grouping, and wording outside those patterns can still escape duplicate detection. Independent accuracy, probability calibration, and operational impact remain unknown.
- Identical bodies carry inconsistent priority and sentiment labels. Urgency uses intake context and English phrase rules. VADER estimates English tone and can misread jargon, sarcasm, or other languages. Reviewed labels are needed before claiming accuracy for either output.
- Retrieval uses seven labeled demonstration articles and can miss paraphrases or retrieve wording that does not fit a case. The historical resolution notes describe specific case outcomes. Use organization-approved articles for operational work.
- OpenAI-compatible and Ollama adapters were verified with mocks. Live model compatibility, response quality, and cost remain unverified. The default workflow uses no provider. Opting into a hosted provider may send ticket content to that endpoint, so use authorized and reviewed input.
- The app is designed for a local portfolio demo. Public deployment needs authentication, rate limiting, tenant and data-handling controls, and a production review. Joblib artifacts and custom knowledge files must come from a trusted source. Session analytics are transient. The 60% resolution-time reduction remains an objective.

**Merge gate.** Merge only for the documented local-demo scope after the fresh-install checks are green, including native Windows. Production deployment and live-provider verification are separate milestones.
