"""Command-line interface for ticket exploration, training, and prediction."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import joblib

from .classifier import explore, load_tickets, predict, train_and_evaluate
from .knowledge import KnowledgeBase
from .llm import provider_from_env
from .optimization import optimize_categories
from .quality import prepare_quality
from .resolution import resolve_ticket
from .routing import RoutingRules
from .sentiment_evaluation import evaluate_sentiment
from .sentiment_model import MODEL_REVISION, download_sentiment_model
from .triage import IMPACTS, AnalysisThresholds, PriorityContext, analyze_ticket
from .triage_evaluation import audit_triage, evaluate_reviewed_priority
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


def _load_thresholds(path: Path | None) -> AnalysisThresholds:
    if path is None:
        return AnalysisThresholds()
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("The threshold config must be a JSON object.")
    try:
        return AnalysisThresholds(**source)
    except TypeError as error:
        raise ValueError(f"Invalid threshold config: {error}") from error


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

    quality_parser = commands.add_parser("quality", help="Inspect and export cleaned workbook rows")
    quality_parser.add_argument("dataset", type=Path, help="Source ticket workbook (.xlsx)")
    quality_parser.add_argument("--cleaned", type=Path, required=True, help="Output CSV path")
    quality_parser.add_argument("--report-dir", type=Path, required=True, help="Audit output directory")

    predict_parser = commands.add_parser("predict", help="Classify a ticket body")
    predict_parser.add_argument("--model", type=Path, required=True, help="Saved model path")
    predict_parser.add_argument("text", help="Ticket body")

    analysis = commands.add_parser("analyze", help="Analyze category, urgency, and sentiment")
    resolution = commands.add_parser("resolve", help="Draft a grounded resolution and recommend a queue")
    resolution.add_argument("--knowledge", type=Path, help="Override the bundled knowledge JSON")
    resolution.add_argument("--routing", type=Path, help="Override the bundled routing JSON")
    resolution.add_argument("--minimum-knowledge-score", type=float, default=0.15)
    resolution.add_argument("--use-llm", action="store_true", help="Explicitly request the configured provider")
    for subparser in (analysis, resolution):
        subparser.add_argument("--model", type=Path, required=True, help="Saved category model path")
        subparser.add_argument("--impact", choices=IMPACTS, default="unknown")
        subparser.add_argument("--business-blocked", action=argparse.BooleanOptionalAction, default=None)
        subparser.add_argument("--confirmed-security-incident", action=argparse.BooleanOptionalAction, default=None)
        subparser.add_argument("--deadline-hours", type=float)
        subparser.add_argument("text", help="Ticket body")

    triage_audit = commands.add_parser("audit-triage", help="Audit workbook labels and triage coverage")
    triage_audit.add_argument("dataset", type=Path, help="Source ticket workbook (.xlsx)")

    priority_evaluation = commands.add_parser("evaluate-priority", help="Score rules against reviewed labels")
    priority_evaluation.add_argument("dataset", type=Path, help="Separate reviewed priority CSV")

    for subparser in (analysis, resolution, triage_audit, priority_evaluation):
        subparser.add_argument("--config", type=Path, help="JSON object overriding default thresholds")

    sentiment_install = commands.add_parser("install-sentiment", help="Download the optional local RoBERTa model")
    sentiment_install.add_argument("--directory", type=Path, required=True)
    sentiment_install.add_argument("--revision", default=MODEL_REVISION)
    sentiment_evaluation = commands.add_parser("evaluate-sentiment", help="Compare tone labels on reviewed cases")
    sentiment_evaluation.add_argument("dataset", type=Path)
    sentiment_evaluation.add_argument("--model-dir", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            result = {"category": predict(joblib.load(args.model), args.text)}
        elif args.command in {"analyze", "resolve", "audit-triage", "evaluate-priority"}:
            thresholds = _load_thresholds(args.config)
            if args.command in {"analyze", "resolve"}:
                context = PriorityContext(
                    impact=args.impact,
                    business_blocked=args.business_blocked,
                    deadline_hours=args.deadline_hours,
                    confirmed_security_incident=args.confirmed_security_incident,
                )
                model = joblib.load(args.model)
                if args.command == "analyze":
                    result = analyze_ticket(model, args.text, context, thresholds)
                else:
                    result = resolve_ticket(
                        model, args.text, KnowledgeBase.load(args.knowledge), RoutingRules.load(args.routing),
                        context=context, thresholds=thresholds, minimum_knowledge_score=args.minimum_knowledge_score,
                        provider_factory=provider_from_env if args.use_llm else None,
                    )
            elif args.command == "audit-triage":
                result = audit_triage(read_workbook(args.dataset), thresholds)
                result["source"] = _workbook_source(args.dataset)
                result["sentiment_dependency"] = {"vaderSentiment": version("vaderSentiment")}
            else:
                result = evaluate_reviewed_priority(args.dataset, thresholds)
            result["thresholds"] = asdict(thresholds)
        elif args.command == "install-sentiment":
            result = download_sentiment_model(args.directory, args.revision)
        elif args.command == "evaluate-sentiment":
            result = evaluate_sentiment(args.dataset, args.model_dir)
        elif args.command == "quality":
            if args.cleaned.resolve() == args.dataset.resolve() or args.cleaned.suffix.lower() != ".csv":
                raise ValueError("Choose a separate .csv path for the cleaned dataset.")
            from .reporting import write_quality

            cleaned, inventory, pairs, result = prepare_quality(read_workbook(args.dataset))
            result["source"] = _workbook_source(args.dataset)
            write_quality(args.report_dir, args.cleaned, cleaned, inventory, pairs, result)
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
                cleaned, _, _, quality = prepare_quality(tickets)
                model, result = optimize_categories(cleaned, seed=args.seed)
                result["grouping_thresholds"] = quality["thresholds"]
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
