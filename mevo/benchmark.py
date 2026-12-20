"""Compare raw checkpoint and preset output on a shared narration plan."""
import argparse
import json
from pathlib import Path

from mevo.evaluate import report
from mevo.narrate import run_plan
from mevo.quality import PRESETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--presets", nargs="+", choices=["default", *PRESETS], default=["default"])
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.variants < 1:
        parser.error("variants must be positive")
    plan = json.loads(args.plan.read_text())
    plan = plan.get("plan", plan)
    manifests = []
    for i, model in enumerate(args.models):
        for preset in args.presets:
            directory = args.out / f"{i}-{Path(model).name}-{preset}"
            trial = dict(plan, model=model, preset=None if preset == "default" else preset,
                         temperature=None, verify=False, variants=args.variants, name="trial")
            trial.setdefault("level", "peak")
            trial.setdefault("lufs", -16.)
            run_plan(trial, directory)
            manifests.append(directory / "manifest.json")
    report(manifests, args.out / "report.html")


if __name__ == "__main__":
    main()
