"""HTTP client for Streamlit and helpers for batch results."""

import os

import requests


class DashboardError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("TICKET_API_URL", "http://127.0.0.1:8000")).rstrip("/")

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.request(
                    method, self.base_url + path, timeout=(3, 125 if path == "/resolve" else 45),
                    allow_redirects=False, **kwargs,
                )
        except requests.RequestException as error:
            raise DashboardError("The dashboard could not reach the API. Check that the backend is running.") from error
        try:
            data = response.json()
        except ValueError as error:
            raise DashboardError("The API returned an unreadable response.") from error
        if not isinstance(data, dict):
            raise DashboardError("The API returned an unreadable response.")
        if path == "/health" and response.status_code == 503 and "model_loaded" in data:
            return data
        if not 200 <= response.status_code < 300:
            detail = data.get("detail")
            if isinstance(detail, list):
                detail = " ".join(
                    item["message"] for item in detail
                    if isinstance(item, dict) and isinstance(item.get("message"), str)
                )
            raise DashboardError(detail if isinstance(detail, str) else "The API could not complete the request.")
        return data

    def health(self) -> dict:
        return self._request("GET", "/health")

    def categories(self) -> dict:
        return self._request("GET", "/categories")

    def metrics(self) -> dict:
        return self._request("GET", "/model-metrics")

    def analyze(self, text: str, context: dict) -> dict:
        return self._request("POST", "/analyze", json={"text": text, "context": context})

    def resolve(self, text: str, context: dict, use_llm: bool = False) -> dict:
        return self._request(
            "POST", "/resolve", json={"text": text, "context": context, "use_llm": use_llm},
        )

    def batch(self, name: str, content: bytes) -> dict:
        content_type = (
            "text/csv" if name.lower().endswith(".csv")
            else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        return self._request("POST", "/batch-analyze", files={"file": (name, content, content_type)})


def result_record(result: dict) -> dict:
    analysis, route = result["analysis"], result["routing"]
    return {
        "category": analysis["category"]["label"],
        "priority": analysis["priority"]["level"],
        "sentiment": analysis["sentiment"]["label"],
        "tone_score": analysis["sentiment"]["scores"]["compound"],
        "department": route["suggested_department"],
        "queue": route["recommended_queue"],
        "human_review": analysis["human_review"]["recommended"] or route["escalation_recommended"],
    }


def batch_records(batch: dict) -> list[dict]:
    return [
        {
            "row": row["row_number"],
            "ticket_id": row["ticket_id"],
            **(result_record(row["result"]) if row["result"] else {}),
            "error": row["error"],
        }
        for row in batch["rows"]
    ]


def safe_spreadsheet_value(value):
    """Keep uploaded IDs and other strings literal in spreadsheet exports."""
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return "'" + value
    return value
