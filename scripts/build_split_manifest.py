#!/usr/bin/env python3
"""Build the proposed family split manifest deterministically; --check detects drift.

Reads benchmark/splits/taxonomy-v1.json (hand-reviewed clusters and overlap
links), the task packs, and the legacy datasets. Writes
benchmark/splits/proposal-v1.json. Runs no model, reference, or kernel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.splits import manifest as split_manifest  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Fail if the committed manifest is stale.")
    parser.add_argument("--taxonomy", type=Path, default=split_manifest.TAXONOMY)
    parser.add_argument("--output", type=Path, default=split_manifest.MANIFEST)
    args = parser.parse_args(argv)
    protected = {args.taxonomy.resolve()} | {
        (ROOT / p).resolve() for p in ("benchmark/taskpacks/development.json",
                                       "benchmark/taskpacks/performance.json",
                                       "benchmark/taskpacks/admission.json")}
    if args.output.resolve() in protected:
        parser.error("output must not overwrite the taxonomy or a task pack")
    manifest, error = split_manifest.build_manifest(args.taxonomy, ROOT)
    if error is None:
        _, error = split_manifest.check_invariants(manifest)
    if error:
        print(f"Cannot build split manifest: {error}", file=sys.stderr)
        return 1
    text = split_manifest.manifest_text(manifest)
    if args.check:
        if not args.output.exists() or args.output.read_text() != text:
            print("Split manifest is stale. Review the change, then run "
                  "python scripts/build_split_manifest.py", file=sys.stderr)
            return 1
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(json.dumps(split_manifest.summarize(manifest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
