from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .config import load_config, validate_config
from .experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neurocircuit",
        description="Train and perturb an explainable E/I recurrent circuit model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run training, sweeps, rescue, and registration")
    run.add_argument("--config", default="configs/quickstart.yaml")
    validate = subparsers.add_parser("validate-config", help="Parse and display a configuration")
    validate.add_argument("--config", default="configs/quickstart.yaml")
    dashboard = subparsers.add_parser("dashboard", help="Open the Streamlit result explorer")
    dashboard.add_argument("--outputs", default="outputs")
    inspect = subparsers.add_parser("inspect", help="Print a registered experiment summary")
    inspect.add_argument("--run", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-config":
        config = load_config(args.config)
        import yaml

        print(yaml.safe_dump(config.to_dict(), sort_keys=False))
        for warning in validate_config(config):
            print(f"WARNING: {warning}")
        return 0
    if args.command == "run":
        output = run_experiment(load_config(args.config))
        print(f"Experiment complete: {output.resolve()}")
        return 0
    if args.command == "inspect":
        run_path = Path(args.run)
        manifest_path = run_path / "manifest.json" if run_path.is_dir() else run_path
        print(json.dumps(json.loads(manifest_path.read_text(encoding="utf-8")), indent=2))
        return 0
    dashboard_path = Path(__file__).with_name("dashboard.py")
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(dashboard_path),
            "--",
            "--outputs",
            args.outputs,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
