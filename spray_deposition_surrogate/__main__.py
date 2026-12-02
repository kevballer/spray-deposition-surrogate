"""Local browser and command-line entry points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict a CFD-derived spray deposition snapshot.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="open the local browser app")
    serve.add_argument("--model-dir", type=Path, required=True)
    serve.add_argument("--port", type=int, default=8765)
    predict = commands.add_parser("predict", help="read inputs and export a prediction ZIP")
    predict.add_argument("inputs", type=Path)
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from .bundle import read_bundle
    from .inputs import validate

    try:
        payload = validate(json.loads(args.inputs.read_text(encoding="utf-8"))) if args.command == "predict" else None
        release, files = read_bundle(args.model_dir)
        from .predictor import Predictor

        predictor = Predictor(release, files)
        if args.command == "serve":
            from .web import run_server

            run_server(predictor, args.port)
        else:
            from .export import prediction_zip

            prediction = predictor.predict(payload)
            content = prediction_zip(prediction)
            with args.output.open("xb") as handle:
                handle.write(content)
            for note in prediction.metadata["warnings"]:
                print(f"Warning: {note}", file=sys.stderr)
            print(args.output)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
