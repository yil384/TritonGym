#!/usr/bin/env python3
"""Build the pinned KernelBench level-1 transfer packs; --check detects drift.

Reads a KernelBench checkout as data (ast only, no upstream code is imported or
run), verifies it is at the pinned commit, applies the predeclared selection
rule, and writes under benchmark/transfer/kernelbench/:

  level1/<task_id>.py     upstream problem bytes + generated reference wrapper
  level1_reduced.json     CPU-checkable reduced-size pack (5 trial seeds)
  level1_actual.json      KernelBench's own shapes (GPU only; see manifest)
  manifest.json           pins, protocol, every level-1 problem and its status
  overlap.json            reviewed overlap with TritonGym tasks/legacy operators

--cpu-smoke additionally runs core.validate_pack on the reduced pack on CPU and
writes the report to --report (outside the repository).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.transfer import kernelbench as kb  # noqa: E402
from benchmark.transfer.kernelbench_overlap_review import REVIEW  # noqa: E402

DEFAULT_SOURCE = Path("/nvme2n1/yichen/tritongym-evidence/external/KernelBench")


def build(source: Path):
    catalog, error = kb.tritongym_catalog(ROOT)
    if error:
        return None, error
    return kb.build_bundle(source, overlap_review=REVIEW, tritongym_catalog=catalog)


def check(bundle):
    """Return the list of generated files that differ from the repository."""
    drift = []
    for rel, text in bundle["files"].items():
        path = ROOT / rel
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            drift.append(rel)
    generated = {ROOT / rel for rel in bundle["files"]}
    for path in sorted((ROOT / kb.REFERENCE_DIR_REL).glob("*.py")):
        if path not in generated:
            drift.append(str(path.relative_to(ROOT)) + " (stale)")
    return drift


def cpu_smoke(report_path: Path):
    from benchmark.taskpacks import core
    import torch
    pack_path = ROOT / "benchmark/transfer/kernelbench/level1_reduced.json"
    pack = core.load_pack(pack_path)
    torch.manual_seed(0)
    torch.set_num_threads(4)  # shared server: bound CPU use
    report = core.validate_pack(pack, device="cpu")
    report["pack_path"] = str(pack_path.relative_to(ROOT))
    report["pack_sha256"] = kb.sha256_bytes(pack_path.read_bytes())
    report["scope"] = "CPU reference health on reduced KernelBench shapes; not GPU, not KernelBench sizes, no timing."
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernelbench-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--check", action="store_true", help="fail if committed files differ from a rebuild")
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--report", type=Path,
                        default=Path("/nvme2n1/yichen/tritongym-evidence/reports/kernelbench-l1-reduced-cpu.json"))
    args = parser.parse_args(argv)
    bundle, error = build(args.kernelbench_root)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.check:
        drift = check(bundle)
        if drift:
            print("drift:\n  " + "\n  ".join(drift), file=sys.stderr)
            return 1
        print(f"ok: {len(bundle['files'])} generated files match KernelBench {bundle['commit']}")
    else:
        stale = [p for p in (ROOT / kb.REFERENCE_DIR_REL).glob("*.py")
                 if str(p.relative_to(ROOT)) not in bundle["files"]]
        for path in stale:
            path.unlink()
        for rel, text in bundle["files"].items():
            path = ROOT / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
        counts = json.loads(bundle["files"]["benchmark/transfer/kernelbench/manifest.json"])["counts"]
        print(f"wrote {len(bundle['files'])} files from KernelBench {bundle['commit']}: {counts}")
    if args.cpu_smoke:
        report = cpu_smoke(args.report)
        print(f"cpu smoke: all_healthy={report['all_healthy']} tasks={report['task_count']} "
              f"cases={report['case_count']} -> {args.report}")
        if not report["all_healthy"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
