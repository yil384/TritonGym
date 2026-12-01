"""Command-line checks for the family split manifest.

    python -m benchmark.splits.cli validate
    python -m benchmark.splits.cli check-tasks --purpose development_and_selection --tasks add matmul
    python -m benchmark.splits.cli check-plan --plan reports/plan.json [--strict-partitions]
    python -m benchmark.splits.cli admission-gaps

Exit status 0 means allowed/valid; 1 means refused/invalid. Nothing is executed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import manifest as split_manifest


def _emit(result, output):
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
    sys.stdout.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=split_manifest.MANIFEST)
    parser.add_argument("--taxonomy", type=Path, default=split_manifest.TAXONOMY)
    parser.add_argument("--output", type=Path, help="Also write the JSON result here.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="Check invariants and that every pinned hash is current.")
    tasks = sub.add_parser("check-tasks", help="Refuse tasks whose split is not allowed for a purpose.")
    tasks.add_argument("--tasks", nargs="+", required=True)
    tasks.add_argument("--purpose", choices=sorted(split_manifest.PURPOSES), required=True)
    tasks.add_argument("--pack", help="Pack name in the manifest (default: family source pack).")
    plan = sub.add_parser("check-plan", help="Refuse a plan that schedules or mislabels a split.")
    plan.add_argument("--plan", type=Path, required=True)
    plan.add_argument("--purpose", default="development_and_selection",
                      choices=["development", "selection", "development_and_selection"])
    plan.add_argument("--strict-partitions", action="store_true")
    gaps = sub.add_parser("admission-gaps", help="Statuses each task still needs before use in its split.")
    gaps.add_argument("--inventory", type=Path,
                      default=split_manifest.REPO_ROOT / "benchmark/taskpacks/admission.json")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {args.manifest.resolve(), args.taxonomy.resolve()}:
        parser.error("output must not overwrite the manifest or taxonomy")

    manifest, error = split_manifest.load_manifest(args.manifest, taxonomy_path=args.taxonomy)
    result = None
    if error is None:
        if args.command == "validate":
            result, error = split_manifest.summarize(manifest), None
        elif args.command == "check-tasks":
            result, error = split_manifest.check_task_ids(manifest, args.tasks, args.purpose,
                                                          pack=args.pack)
        elif args.command == "check-plan":
            plan_data, error = split_manifest.load_json(args.plan)
            if error is None:
                result, error = split_manifest.check_plan(
                    manifest, plan_data, purpose=args.purpose,
                    strict_partitions=args.strict_partitions)
        else:
            inventory, error = split_manifest.load_json(args.inventory)
            if error is None:
                result, error = split_manifest.admission_gaps(manifest, inventory)
    if error:
        print(f"Refused: {error}", file=sys.stderr)
        return 1
    if manifest["status"] != "frozen":
        print(f"Note: split manifest {manifest['proposal_id']} is {manifest['status']}; "
              "it is a proposal, not a frozen partition.", file=sys.stderr)
    _emit(result, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
