"""Command-line interface for ticket exploration, training, and prediction."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from .classifier import explore, load_tickets, predict, train_and_evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ticket-classifier", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    explore_parser = commands.add_parser("explore", help="Summarize a labeled CSV")
    explore_parser.add_argument("csv", type=Path)

    train_parser = commands.add_parser("train", help="Evaluate and save a classifier")
    train_parser.add_argument("csv", type=Path)
    train_parser.add_argument("--model", type=Path, required=True, help="Output model path")
    train_parser.add_argument("--seed", type=int, default=42, help="Holdout split seed")

    predict_parser = commands.add_parser("predict", help="Classify a ticket")
    predict_parser.add_argument("--model", type=Path, required=True, help="Saved model path")
    predict_parser.add_argument("text", help="Ticket text")

    args = parser.parse_args(argv)
    try:
        if args.command == "explore":
            result = explore(load_tickets(args.csv))
        elif args.command == "train":
            if args.csv.resolve() == args.model.resolve():
                raise ValueError("Choose a model path different from the input CSV.")
            model, result = train_and_evaluate(load_tickets(args.csv), seed=args.seed)
            with NamedTemporaryFile(dir=args.model.parent, delete=False) as output:
                temporary_path = Path(output.name)
            try:
                joblib.dump(model, temporary_path)
                temporary_path.replace(args.model)
            finally:
                temporary_path.unlink(missing_ok=True)
        else:
            result = {"category": predict(joblib.load(args.model), args.text)}
    except (EOFError, OSError, ValueError) as error:
        parser.exit(2, f"ticket-classifier: {error}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
