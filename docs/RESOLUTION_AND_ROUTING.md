# Grounded drafts and ticket routing

## Why the workbook notes stay out of retrieval

The workbook data dictionary describes `Resolution Note` as an agent's account of how an issue was resolved. There are 258 notes across 500 tickets, with 102 distinct note strings. All 258 notes belong to the 161 resolved and 97 closed tickets. The 242 open, in-progress, or pending-customer tickets have no note. Notes are eight to fifteen words long, with a median of 12 words. [Workbook](../support%20tickets%20dataset.xlsx) · [Workbook audit](results/dataset-audit.json)

| Related fields | What they can tell us |
| --- | --- |
| Resolution Note | Past case outcomes, including credits, account changes, and actions involving legal documents. They do not establish current policy, eligibility, or authorization for a new request. |
| Internal Notes | Present on 96 rows, with one distinct value about an internal escalation. This gives little troubleshooting detail. |
| Resolved Date and Resolution Time (hrs) | Present on 258 rows. These describe when a past case ended. |
| CSAT Score (1-5) and Auto-Resolved by AI | Historical outcome fields. They provide no evidence that this resolution engine improves satisfaction or time to resolution. |
| Status and Assigned Agent | Workflow context, including the prior agent. Neither field supplies reusable support policy. |

The workbook provides examples of issues an agent handled. Reusing its notes directly could carry a past refund, account reset, or legal statement into an unrelated draft. Any future use would require authorized review, redaction, and rewriting the material as current instructions. The workbook and cleaned export are unchanged.

## Knowledge and retrieval

The default knowledge base contains seven demonstration articles, covering the seven workbook categories. Each article has a stable ID, category, status, search phrases, an opening for the draft, troubleshooting steps with IDs, and an internal agent note. Demo material asks for details or suggests checks and leaves policy decisions with an agent. Supply an organization-approved file with `--knowledge` when approved content becomes available. The application treats the file as a trusted source and uses the declared status in its references. [Bundled knowledge JSON](../src/support_ticket_classifier/resources/knowledge.json)

The retriever represents the ticket and articles with TF-IDF, which gives informative words and pairs of words more weight. Cosine similarity measures how much their word patterns overlap. An article must meet the relevance cutoff and match a curated search cue. Ordinary cues require category agreement. Strong reported-incident cues, such as duplicate payment, can qualify an article across categories. The default cutoff is 0.15 and can be overridden with `--minimum-knowledge-score`. The top three candidates are passed to the provider when enabled. A similarity score measures text overlap. It does not measure whether the article resolves the issue.

## Run the CLI

```bash
ticket-classifier resolve --model category.joblib \
  "Can you help us set up email-to-ticket conversion?"
```

This runs locally and returns three JSON objects.

- `analysis` contains the existing category, priority, sentiment, and review reasons.
- `routing` contains a suggested department, recommended queue, priority, escalation flag, and reasons.
- `resolution` contains a customer-facing draft, troubleshooting steps, internal notes, retrieved references, supporting references, an escalation recommendation, and a human-review requirement. In a manual-only case the draft is null. Each supporting reference identifies the article that supplied the displayed wording.

The routing map can be replaced with `--routing path/to/routing.json`. The four keys are `departments`, `review_queue`, `critical_queue`, and `review_priorities`. The default map sends topics such as billing and onboarding to their respective departments. High and critical priority mark a recommendation as expedited. Critical tickets always go to incident review. An ambiguous category or missing knowledge or department sends the ticket to manual triage. Strong text evidence for one topic can support an offline cited draft despite category uncertainty. Unsupported topics and critical tickets withhold the draft. When the topic is supported but priority needs confirmation, the queue remains manual and a reviewable draft can still help the agent. Sentiment remains separate from urgency. [Bundled routing JSON](../src/support_ticket_classifier/resources/routing.json)

### Optional providers

Copy [`.env.example`](../.env.example) to `.env`, set your provider and model, and export the settings in the shell. For OpenAI-compatible chat, set the base URL ending in `/v1` or the provider's corresponding API prefix. The adapter uses `/chat/completions` with `max_completion_tokens`. For Ollama, set the provider to `ollama`, use the server base URL such as `http://127.0.0.1:11434`, and name a model you have already installed. Ollama uses `/api/chat`.

```bash
cp .env.example .env
# Edit .env for your approved environment before sourcing it.
set -a
. ./.env
set +a

ticket-classifier resolve --model category.joblib --use-llm \
  "Can you help us set up email-to-ticket conversion?"
```

The default command needs no key or network. `--use-llm` opts in to a provider request for an eligible case. A hosted service may bill for the request and receive the ticket text. Use only an authorized endpoint and authorized ticket data. Real credentials belong in environment variables and ignored local files. The test suite mocks HTTP requests. Live provider integration and model behavior were left unverified, and no paid requests were made.

### What happens when the model output is unusable?

The system message defines the task and exact JSON fields. The second message contains the ticket body as quoted JSON data, the category, priority, sentiment, and evidence from retrieved articles. The provider selects an article ID, one to three step IDs in order, and an escalation flag. The program checks each ID and builds the reply from the article's vetted text. A provider-supplied refund promise, policy claim, or action confirmation cannot enter the reply because the program never renders free-form provider text. The application exposes no tools for issuing refunds, updating accounts, or sending messages. An agent reviews every draft, including the demonstration wording.

| Resolution status | Behavior |
| --- | --- |
| `offline_draft` | Uses stored snippets from the best match without contacting a provider. |
| `generated_draft` | Uses the vetted snippets selected by the provider. Provider escalation can add a review recommendation. |
| `manual_review` | Returns routes, reasons, and available references. Drafting is withheld before any provider call. |
| `provider_unavailable` | A missing setting, timeout, HTTP error, or malformed API envelope produces a knowledge-only draft and an explanation of the failure. |
| `invalid_model_output` | A response with invalid JSON, extra fields, or invalid references is discarded. The program uses the knowledge-only draft. |

The last two statuses are returned as structured JSON with an error and a usable fallback. Check the status in automation. Transport errors exclude credentials and raw provider responses. The adapter reads at most 64 KiB of provider JSON, requests an uncompressed response, and uses an independent HTTP session without implicit proxy or credential configuration. The candidate and supporting references let a reviewer check whether each draft is relevant. A good reference still requires an agent to validate the draft against the customer's case.

## Placement interview discussion

- **What is RAG?** Retrieval-augmented generation first looks up relevant information and then supplies it to the language model. Here the knowledge comes from a small, inspectable library so an agent can check the source for each step.
- **What is prompt engineering?** It means designing the instructions, context, and expected output given to the model. Separating instructions from ticket data and asking for a few structured fields makes the output easier to verify.
- **What is a hallucination?** A model can produce a plausible statement such as an invented refund policy. A prompt helps frame the task, while validating the chosen IDs and rendering only stored wording limits what can appear in the draft.
- **Why use routing rules alongside an LLM?** A queue assignment should follow an explicit policy an agent can inspect. The category suggests a department, priority determines urgency, and missing evidence triggers human review. The language model can suggest extra review and has no authority to remove it.
- **What do mocked tests prove?** They cover request shapes, response validation, and fallback paths with controlled examples. Independent live checks are needed to assess provider compatibility and response quality. Resolution-time impact requires an operational pilot.
