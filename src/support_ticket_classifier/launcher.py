"""Start the local API and dashboard and stop both on exit."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def _stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("TICKET_MODEL_PATH", "category.joblib")))
    parser.add_argument("--workbook", type=Path, default=Path("support tickets dataset.xlsx"))
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--dashboard-port", type=int, default=8501)
    args = parser.parse_args(argv)
    ports = (args.api_port, args.dashboard_port)
    if min(ports) < 1 or max(ports) > 65535 or args.api_port == args.dashboard_port:
        parser.error("Choose two distinct ports from 1 to 65535.")

    if not args.model.exists():
        if not args.workbook.is_file():
            parser.error("Provide a trained model or run from the repository root with the workbook present.")
        args.model.parent.mkdir(parents=True, exist_ok=True)
        print("Training the category model for the first launch. This can take a minute.", flush=True)
        trained = subprocess.run(
            [sys.executable, "-m", "support_ticket_classifier.cli", "train",
             str(args.workbook), "--model", str(args.model)],
            stdout=subprocess.DEVNULL,
        )
        if trained.returncode:
            return trained.returncode

    dashboard_path = Path(__file__).with_name("dashboard.py")
    api_url = f"http://127.0.0.1:{args.api_port}"
    dashboard_url = f"http://127.0.0.1:{args.dashboard_port}"
    environment = {
        **os.environ,
        "TICKET_MODEL_PATH": str(args.model.resolve()),
        "TICKET_API_URL": api_url,
    }
    dashboard_environment = {
        key: value for key, value in environment.items()
        if not key.startswith("TICKET_") or key == "TICKET_API_URL"
    }
    processes = []
    try:
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "support_ticket_classifier.api:app",
             "--host", "127.0.0.1", "--port", str(args.api_port), "--no-access-log"],
            env=environment,
        ))
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(dashboard_path),
             "--server.address", "127.0.0.1", "--server.port", str(args.dashboard_port),
             "--server.headless", "true", "--server.maxUploadSize", "2",
             "--browser.gatherUsageStats", "false"],
            env=dashboard_environment,
        ))
        print(f"Dashboard: {dashboard_url}   Swagger: {api_url}/docs", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(0.25)
        return next(process.returncode or 1 for process in processes if process.poll() is not None)
    except KeyboardInterrupt:
        return 0
    finally:
        _stop(processes)


if __name__ == "__main__":
    raise SystemExit(main())
