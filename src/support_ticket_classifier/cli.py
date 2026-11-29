"""Command-line interface for ticket exploration, training, and prediction."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import joblib

from .benchmark import benchmark_categories
from .classifier import explore, load_tickets, predict, train_and_evaluate
from .workbook import audit_workbook, read_workbook


def _save_model(model, path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary_path = Path(output.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _workbook_source(path: Path) -> dict:
    return {"filename": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ticket-classifier", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    explore_parser = commands.add_parser("explore", help="Audit a workbook or summarize a CSV")
    train_parser = commands.add_parser("train", help="Evaluate and save a category classifier")
    for subparser in (explore_parser, train_parser):
        subparser.add_argument("dataset", type=Path, help="Ticket workbook (.xlsx) or labeled CSV")
        subparser.add_argument("--report-dir", type=Path, help="Write workbook JSON and charts")

    train_parser.add_argument("--model", type=Path, required=True, help="Output model path")
    train_parser.add_argument("--seed", type=int, default=42, help="Evaluation split seed")

    predict_parser = commands.add_parser("predict", help="Classify a ticket body")
    predict_parser.add_argument("--model", type=Path, required=True, help="Saved model path")
    predict_parser.add_argument("text", help="Ticket body")

    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            result = {"category": predict(joblib.load(args.model), args.text)}
        else:
            is_workbook = args.dataset.suffix.lower() == ".xlsx"
            if args.report_dir and not is_workbook:
                raise ValueError("--report-dir requires an .xlsx workbook.")
            if args.command == "train":
                if args.dataset.resolve() == args.model.resolve():
                    raise ValueError("Choose a model path different from the dataset.")
                if args.report_dir and args.model.resolve().parent == args.report_dir.resolve():
                    if args.model.name in {
                        "model-comparison.json", "model-comparison.png", "confusion-matrix.png"
                    }:
                        raise ValueError("Choose a model filename different from the report files.")
            tickets = read_workbook(args.dataset) if is_workbook else load_tickets(args.dataset)
            if args.command == "explore":
                result = audit_workbook(tickets) if is_workbook else explore(tickets)
                if is_workbook:
                    result["source"] = _workbook_source(args.dataset)
                if args.report_dir:
                    from .reporting import write_audit

                    write_audit(args.report_dir, result)
            elif is_workbook:
                model, result = benchmark_categories(tickets, seed=args.seed)
                result["source"] = _workbook_source(args.dataset)
                result["dependencies"] = {
                    name: version(name) for name in ("numpy", "pandas", "openpyxl", "scikit-learn")
                }
                if args.report_dir:
                    from .reporting import write_benchmark

                    write_benchmark(args.report_dir, result)
                _save_model(model, args.model)
            else:
                model, result = train_and_evaluate(tickets, seed=args.seed)
                _save_model(model, args.model)
    except (BadZipFile, EOFError, OSError, ValueError) as error:
        parser.exit(2, f"ticket-classifier: {error}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
