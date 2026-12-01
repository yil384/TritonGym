"""Score one frozen candidate corpus with pinned old and repaired evaluator revisions.

Subcommands (see docs/tritongym2-reliability-study.md):

  freeze       write manifest.json, content-addressed sources/ and the frozen task spec
  score        score every candidate with every revision (fresh process each, resumable)
  independent  evaluator-independent float64 recomputation for disagreements (or all)
  report       report.json, adjudication.json/.csv, summary.md and usage.json
  run          freeze (or reuse) + score + independent + report

Example (CPU, deliberate probes only):

  CUDA_VISIBLE_DEVICES="" python scripts/reliability_study.py run \
      --out /nvme2n1/yichen/tritongym-evidence/reports/reliability/probes-cpu --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.reliability import corpus as corpus_mod  # noqa: E402
from benchmark.reliability import report as report_mod  # noqa: E402
from benchmark.reliability import revisions as rev_mod  # noqa: E402
from benchmark.reliability import study  # noqa: E402


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _natural_roots(values):
    roots = []
    for value in values or []:
        label, sep, path = value.partition("=")
        if not sep or not label or not path:
            return None, f"--natural-root expects LABEL=PATH, got {value!r}"
        roots.append((label, Path(path)))
    return roots, None


def _materialize(args, out: Path):
    chosen, err = rev_mod.parse_revision_args(args.revision)
    if err:
        return None, err
    records = {}
    for label, ref in chosen.items():
        record, err = rev_mod.materialize_revision(Path(args.repo), label, ref, out / "revisions")
        if err:
            return None, err
        records[label] = record
    (out / "revisions.json").write_text(json.dumps(
        {label: {k: v for k, v in r.items() if k != "tree"} for label, r in records.items()},
        indent=1, sort_keys=True) + "\n")
    return records, None


def _pairs(args, labels):
    if not args.pair:
        return report_mod.default_pairs(labels), None
    pairs = []
    for value in args.pair:
        older, sep, newer = value.partition(":")
        if not sep or older not in labels or newer not in labels:
            return None, f"--pair {value!r} must be OLDER:NEWER using scored labels {labels}"
        pairs.append((older, newer))
    return pairs, None


def cmd_freeze(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roots, err = _natural_roots(args.natural_root)
    if err:
        return _fail(err)
    manifest, err = corpus_mod.build_manifest(
        Path(args.repo), out, include_probes=not args.no_probes, natural_roots=roots, suites=args.suites,
        spec_commit=args.spec_commit, max_input_numel=args.max_input_numel, operators=args.operators)
    if err:
        return _fail(err)
    print(json.dumps({"corpus_sha256": manifest["corpus_sha256"], "counts": manifest["counts"],
                      "exclusions": manifest["exclusions"]}, indent=1))
    return 0


def _selected_ids(manifest, provenance):
    if provenance == "all":
        return None
    want = corpus_mod.PROBE if provenance == "probe" else corpus_mod.NATURAL
    return {c["candidate_id"] for c in manifest["candidates"] if c["provenance"] == want}


def cmd_score(args) -> int:
    out = Path(args.out)
    manifest, err = corpus_mod.load_manifest(out)
    if err:
        return _fail(err)
    records, err = _materialize(args, out)
    if err:
        return _fail(err)
    counts, err = study.score_corpus(out, manifest, records, args.device, jobs=args.jobs, timeout=args.timeout,
                                     threads=args.threads, triton_interpret=args.triton_interpret,
                                     limit=args.limit, candidate_ids=_selected_ids(manifest, args.provenance))
    if err:
        return _fail(err)
    print(json.dumps(counts, indent=1, sort_keys=True))
    return 0


def cmd_independent(args) -> int:
    out = Path(args.out)
    manifest, err = corpus_mod.load_manifest(out)
    if err:
        return _fail(err)
    records, err = _materialize(args, out)
    if err:
        return _fail(err)
    if args.scope == "all":
        ids = {c["candidate_id"] for c in manifest["candidates"]}
    else:
        pairs, err = _pairs(args, list(records))
        if err:
            return _fail(err)
        rows = report_mod.load_revision_rows(out, manifest, records, args.device, args.triton_interpret)
        ids = report_mod.disagreement_ids(manifest, rows, pairs)
    selected = _selected_ids(manifest, args.provenance)
    if selected is not None:
        ids &= selected
    counts, err = study.run_independent(out, manifest, ids, args.device, jobs=args.jobs, timeout=args.timeout,
                                        threads=args.threads, triton_interpret=args.triton_interpret)
    if err:
        return _fail(err)
    print(json.dumps({"selected": len(ids), **counts}, indent=1, sort_keys=True))
    return 0


def cmd_report(args) -> int:
    out = Path(args.out)
    manifest, err = corpus_mod.load_manifest(out)
    if err:
        return _fail(err)
    records, err = _materialize(args, out)
    if err:
        return _fail(err)
    pairs, err = _pairs(args, list(records))
    if err:
        return _fail(err)
    report, err = report_mod.build_report(out, manifest, records, args.device, pairs, bootstrap=args.bootstrap,
                                          triton_interpret=args.triton_interpret)
    if err:
        return _fail(err)
    print((out / "summary.md").read_text())
    return 0


def cmd_run(args) -> int:
    out = Path(args.out)
    if not (out / "manifest.json").is_file() or args.natural_root or args.no_probes:
        code = cmd_freeze(args)
        if code:
            return code
    for step in (cmd_score, cmd_independent, cmd_report):
        code = step(args)
        if code:
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Old-versus-repaired evaluator reliability study.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, scoring=True):
        p.add_argument("--out", required=True, help="study directory (keep it outside the source tree)")
        p.add_argument("--repo", default=str(REPO), help="Git repository that holds the pinned commits")
        if scoring:
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            p.add_argument("--revision", action="append",
                           help="LABEL or LABEL=COMMIT (repeatable; default legacy, pr6, repaired)")
            p.add_argument("--jobs", type=int, default=4, help="parallel worker processes")
            p.add_argument("--timeout", type=float, default=120.0, help="seconds per candidate, including startup")
            p.add_argument("--threads", type=int, default=1, help="torch/BLAS threads per worker")
            p.add_argument("--triton-interpret", action="store_true",
                           help="set TRITON_INTERPRET=1 (CPU execution of Triton candidates; not a GPU protocol). "
                                "Results and reports only use records made under the same setting")
            p.add_argument("--provenance", choices=["all", "probe", "natural"], default="all")
            p.add_argument("--limit", type=int, help="score only the first N candidates (smoke use)")
            p.add_argument("--pair", action="append", help="OLDER:NEWER revision pair (repeatable)")
            p.add_argument("--scope", choices=["disagreements", "all"], default="disagreements")
            p.add_argument("--bootstrap", type=int, default=1000, help="task-level bootstrap resamples for Kendall tau")

    def freeze_args(p):
        p.add_argument("--no-probes", action="store_true")
        p.add_argument("--natural-root", action="append", help="LABEL=PATH of a generated_code directory (read only)")
        p.add_argument("--suites", nargs="+", default=["data_v2", "data_ood_v2"])
        p.add_argument("--spec-commit", default=corpus_mod.DEFAULT_SPEC_COMMIT)
        p.add_argument("--max-input-numel", type=int, help="predeclared natural subset: first-case input elements")
        p.add_argument("--operators", nargs="+", help="restrict natural candidates to these operators")

    p = sub.add_parser("freeze")
    common(p, scoring=False)
    freeze_args(p)
    p.set_defaults(func=cmd_freeze)
    for name, func in (("score", cmd_score), ("independent", cmd_independent), ("report", cmd_report)):
        p = sub.add_parser(name)
        common(p)
        p.set_defaults(func=func)
    p = sub.add_parser("run")
    common(p)
    freeze_args(p)
    p.set_defaults(func=cmd_run)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
