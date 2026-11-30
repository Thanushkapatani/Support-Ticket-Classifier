# FastAPI and Streamlit application

## Start the local application

Run from the repository root with Python 3.10 or newer. Python 3.12 was used for verification. The launcher trains and saves `category.joblib` on first use if it is missing. Later launches reuse the artifact, and the backend loads it once per server process.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\ticket-dashboard.exe
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/ticket-dashboard
```

Open the [dashboard](http://127.0.0.1:8501) or [Swagger API documentation](http://127.0.0.1:8000/docs). Press Ctrl+C in the launch terminal to stop both processes. Use `--model` to reuse a trusted trained artifact and `--api-port` or `--dashboard-port` to use other ports. Use the same Python dependencies for training and serving an artifact.

For a quick demonstration, enter “Can you help us set up email-to-ticket conversion?” in Ticket Analyzer or AI Resolution Assistant. For a batch, save a UTF-8 CSV with the following rows, then upload it in Bulk Ticket Analysis.

```csv
ticket_id,text
T-1,Can you help us set up email-to-ticket conversion?
T-2,The service is down for all customers.
T-3,
```

The third row shows how a failed record appears alongside successful rows. Download the CSV to see the queue recommendations and row errors. Analytics charts reflect successful analyses in the current browser session. Model Performance reads the checked-in workbook evaluation and is independent of session activity.

## How the pieces communicate

```mermaid
flowchart LR
    User[Browser] --> UI[Streamlit dashboard]
    UI -->|HTTP JSON or multipart upload| API[FastAPI service]
    API --> Validate[Pydantic validation and upload limits]
    Validate --> Pipeline[TF-IDF classifier, urgency rules, VADER, and routing]
    Pipeline --> Knowledge[Curated knowledge articles]
    Pipeline -. optional and operator enabled .-> Provider[LLM provider]
    API --> Benchmark[Recorded workbook evaluation]
    API -->|Structured JSON| UI
```

Streamlit sends requests from its Python process, so the browser receives the dashboard and does not need access to provider settings. FastAPI loads the model, knowledge base, routing map, and recorded benchmark as it starts. It shares the CLI's prediction, routing, and resolution functions. The API omits internal model probability numbers while retaining the review decision and explanation. Charts use actual session results or the recorded workbook evaluation, with the source and validation limitations visible.

`GET /model-metrics` describes the recorded workbook benchmark, including its selected model and class results. Loading a different model with `--model` does not replace or re-score that benchmark. The workbook benchmark used grouped validation and no independent test set. It supplies category metrics only.

## API endpoints

| Endpoint | Request and response |
| --- | --- |
| `GET /health` | Returns model readiness, benchmark availability, and whether the operator enabled live provider requests. Missing inference assets return HTTP 503. |
| `POST /analyze` | Accepts a `text` body and optional `context`. Returns category, urgency, sentiment, review reasons, and routing. |
| `POST /resolve` | Accepts the analysis request plus optional `use_llm`, which defaults to false. Returns analysis, route, draft text, steps, notes, citations, and escalation. |
| `POST /batch-analyze` | Accepts multipart field `file` with UTF-8 CSV or XLSX. Returns row numbers, optional IDs, result or error for each row, and summary counts. |
| `GET /model-metrics` | Returns the recorded model comparisons, confusion matrices, class metrics, and quality findings. |
| `GET /categories` | Lists the loaded model's classes and configured departments. |

For example, in Windows PowerShell with the launcher running:

```powershell
$body = @{ text = "The service is down for all customers."; context = @{ impact = "widespread" } } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/analyze -Method Post -ContentType "application/json" -Body $body
```

Single-ticket bodies can be up to 8,000 characters. Uploads are limited to 2 MiB and 500 ticket rows, with a separate limit on expanded XLSX size. The first worksheet must include one `text` or `Ticket Body` column. `ticket_id` or `Ticket ID` is optional. Header matching ignores case and outer whitespace. Workbook formulas are skipped when reading ticket cells. Oversized or unreadable uploads return an HTTP error. Invalid rows within an otherwise readable file appear in the results. Uploaded bodies are not returned in batch responses. API request logs contain methods, route patterns, and status codes.

## Offline behavior and provider configuration

The launcher binds both services to loopback. By default the API accepts only localhost and 127.0.0.1 host headers. The default resolution mode uses the bundled demonstration articles and produces an agent-review draft. The dashboard distinguishes offline drafting, provider fallback, live model selection, and manual-only review. The UI never sends a customer reply.

An operator can explicitly set `TICKET_ENABLE_LLM=true` on the backend and provide the server-side settings in [`.env.example`](../.env.example) to enable the live option for eligible tickets. A client must also opt in for each request. Hosted calls may bill or transfer ticket data. Use approved credentials and ticket content. The local demo does not include authentication or rate limiting. Keep it on loopback pending deployment controls. [Resolution and provider guide](RESOLUTION_AND_ROUTING.md)

An operator can set `TICKET_ALLOWED_HOSTS` to explicit comma-separated hostnames for a separately configured API. The backend also accepts optional `TICKET_METRICS_DIR`, `TICKET_KNOWLEDGE_PATH`, and `TICKET_ROUTING_PATH` settings. If running the processes separately, set `TICKET_MODEL_PATH` on the API and `TICKET_API_URL` on the dashboard. API keys stay in the server process.

## Tests

```bash
python -m unittest discover -s tests -v
```

API integration tests exercise real FastAPI handlers, schemas, single and batch requests, error responses, and the provider boundary. Streamlit AppTest tests submit the dashboard forms through the same FastAPI handlers and check visible results, analytics, and recorded metrics. The local browser smoke test also exercised CSV and XLSX upload and downloaded results over the actual HTTP connection. Provider responses in tests are mocked. The first-start smoke test uses offline resolution only. Run it with the installed environment's Python as `python tests/smoke_startup.py` from the checkout. [Final review and merge checks](FINAL_REVIEW.md)
