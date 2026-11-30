#!/usr/bin/env python3
"""Compose the public development pack deterministically; --check detects drift."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "benchmark/taskpacks"
SOURCES = ("pilot.json", "repairs_indexed.json", "repairs_stateful.json")
FAMILIES = {
    "add": "elementwise", "log_softmax": "normalization", "matmul": "matrix_multiplication",
    "dropout": "elementwise", "dequantize_rowwise": "quantization", "adam_update": "optimizer",
    "per_block_int8": "quantization", "fused_bias_gelu": "activation",
    "masked_softmax": "normalization", "segmented_sum": "indexed_reduction",
    "token_attn_llama2": "attention", "flash_decode2": "attention",
}
PILOT_LEGACY = {name: [f"standard/{name}"] for name in (
    "add", "log_softmax", "matmul", "dropout", "dequantize_rowwise", "adam_update", "per_block_int8"
)}
# This legacy wrapper changes how the same matrix product is implemented, not
# the mathematical task. Keep it with matmul rather than inflate task counts.
PILOT_LEGACY["matmul"].append("standard/iv_dependent_matmul")


def build():
    tasks, seen, legacy_mapping, sources = [], set(), {}, {}
    for filename in SOURCES:
        path = PACKS / filename
        raw = path.read_bytes()
        fragment = json.loads(raw)
        sources[filename] = hashlib.sha256(raw).hexdigest()
        for original in fragment["tasks"]:
            task = copy.deepcopy(original)
            name = task["id"]
            if name in seen:
                raise ValueError(f"duplicate composed task: {name}")
            seen.add(name)
            task["family"] = FAMILIES.get(name, task.get("family"))
            if not task["family"]:
                raise ValueError(f"missing family: {name}")
            task.setdefault("legacy_sources", PILOT_LEGACY.get(name, []))
            if name == "matmul":
                task["contract_changes"] = (
                    "Use the supplied matrices. The iv_dependent_matmul wrapper's internal "
                    "re-randomization is removed by mapping it to this existing product task."
                )
            for source in task["legacy_sources"]:
                if source in legacy_mapping:
                    raise ValueError(f"legacy source assigned twice: {source}")
                legacy_mapping[source] = name
            tasks.append(task)
    return {
        "schema_version": 1,
        "protocol_version": "tritongym-2-development-v2",
        "purpose": "Public development cases; GPU oracles, timing, and private evaluation are not certified.",
        "source_fragments_sha256": sources,
        "legacy_to_canonical_task": legacy_mapping,
        "family_policy": "Keep aliases and close variants together in development/selection splits.",
        "tasks": tasks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=PACKS / "development.json")
    args = parser.parse_args(argv)
    if args.output.resolve() in {(PACKS / filename).resolve() for filename in SOURCES}:
        parser.error("output must not overwrite a source fragment")
    pack = build()
    text = json.dumps(pack, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.check:
        if not args.output.exists() or args.output.read_text() != text:
            print("Development pack is stale. Run python scripts/build_development_pack.py")
            return 1
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(f"{len(pack['tasks'])} tasks / {sum(len(t['cases']) for t in pack['tasks'])} public cases / "
          f"{len({t['family'] for t in pack['tasks']})} families")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
