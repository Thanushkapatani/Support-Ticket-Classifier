"""Verify the installed launcher's first startup without an LLM provider."""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests


def _port() -> int:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


def _wait_for_ready(process, api_url: str, ui_url: str, session: requests.Session) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("The launcher exited before both services were ready.")
        try:
            if session.get(f"{api_url}/health", timeout=2).ok and session.get(
                f"{ui_url}/_stcore/health", timeout=2
            ).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError("The launcher did not start both local services within 180 seconds.")


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False)
    else:
        process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> None:
    if os.name == "nt":
        launcher = Path(sys.executable).with_name("ticket-dashboard.exe")
    else:
        launcher = Path(sys.executable).with_name("ticket-dashboard")
    api_port, dashboard_port = _port(), _port()
    while api_port == dashboard_port:
        dashboard_port = _port()
    api_url, ui_url = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{dashboard_port}"
    env = {key: value for key, value in os.environ.items() if not key.startswith("TICKET_")}
    env.update(TICKET_ENABLE_LLM="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="ticket launcher ") as directory, requests.Session() as session:
        session.trust_env = False
        model = Path(directory) / "first model.joblib"
        with (Path(directory) / "startup.log").open("w+", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(launcher), "--model", str(model), "--api-port", str(api_port),
                 "--dashboard-port", str(dashboard_port)],
                env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                _wait_for_ready(process, api_url, ui_url, session)
                assert model.is_file(), "The launcher did not train and save the missing model."
                assert session.get(f"{api_url}/health", timeout=5).json()["llm_enabled"] is False
                assert len(session.get(f"{api_url}/categories", timeout=5).json()["categories"]) == 7
                assert "Swagger UI" in session.get(f"{api_url}/docs", timeout=5).text
                assert session.get(ui_url, timeout=5).ok
                text = "Can you help us set up email-to-ticket conversion?"
                result = session.post(f"{api_url}/analyze", json={"text": text}, timeout=5).json()
                assert result["analysis"]["category"]["label"] == "Onboarding & Setup"
                draft = session.post(f"{api_url}/resolve", json={"text": text}, timeout=5).json()["resolution"]
                assert draft["status"] == "offline_draft"
                assert draft["supporting_knowledge_references"][0]["article_id"] == "DEMO-SETUP-01"
                with Path("support tickets dataset.xlsx").open("rb") as workbook:
                    batch = session.post(
                        f"{api_url}/batch-analyze",
                        files={"file": ("support tickets dataset.xlsx", workbook)}, timeout=45,
                    ).json()
                assert batch["total"] == batch["succeeded"] == 500
            except Exception:
                log.seek(0)
                print(log.read(), file=sys.stderr)
                raise
            finally:
                _stop(process)
    print("Fresh startup, offline resolution, and all 500 workbook rows verified.")


if __name__ == "__main__":
    main()
