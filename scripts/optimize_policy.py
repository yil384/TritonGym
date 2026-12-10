#!/usr/bin/env python3
"""Run the bounded policy-configuration optimizer from a validated manifest.

Without --execute this only validates the manifest, plan, anchors, and budget
reservations; it never calls a model or evaluator. See
docs/tritongym2-policy-optimizer.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.experiments import optimizer, runner  # noqa: E402
from benchmark.experiments.models import HTTPModelBackend  # noqa: E402


def _http(provider, model, args, prefix):
    return HTTPModelBackend(provider, model, api_key_env=getattr(args, prefix + "api_key_env"),
                            base_url=getattr(args, prefix + "base_url"),
                            api_version=getattr(args, prefix + "api_version"),
                            temperature=getattr(args, prefix + "temperature"),
                            max_output_tokens=getattr(args, prefix + "max_output_tokens"),
                            timeout=args.model_timeout, thinking=getattr(args, prefix + "thinking"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--pack", type=Path, default=ROOT / "benchmark/taskpacks/development.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("scripted", "deepseek", "anthropic"), required=True,
                        help="Inner (deployment) model provider for screening/selection runs.")
    parser.add_argument("--fixture", type=Path, help="Inner scripted fixture (offline smoke only).")
    parser.add_argument("--outer-provider", choices=("scripted", "deepseek", "anthropic"), required=True)
    parser.add_argument("--outer-model", help="Exact outer model version (required for HTTP providers).")
    parser.add_argument("--outer-fixture", type=Path, help="Outer scripted fixture (offline smoke only).")
    for prefix in ("", "outer-"):
        parser.add_argument(f"--{prefix}api-key-env")
        parser.add_argument(f"--{prefix}base-url")
        parser.add_argument(f"--{prefix}api-version")
        parser.add_argument(f"--{prefix}temperature", type=float, default=None)
        parser.add_argument(f"--{prefix}max-output-tokens", type=int, default=4096)
        parser.add_argument(f"--{prefix}thinking", choices=("enabled", "disabled"),
                            help="DeepSeek only: switch hidden reasoning, which counts against the output-token cap.")
    parser.add_argument("--model-timeout", type=float, default=60)
    parser.add_argument("--check-timeout", type=float, default=30)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true",
                        help="Actually invoke models/checkers; otherwise validate and print reservations only.")
    args = parser.parse_args(argv)
    try:
        bundle, error = optimizer.load_manifest(args.manifest, args.plan, args.pack)
        if error:
            raise ValueError(f"invalid optimizer manifest: {error}")
        if bundle["profiling"] is not None and args.device != "cuda":
            raise ValueError("profiling requires --device cuda")
        if (args.provider == "scripted") != (args.outer_provider == "scripted"):
            raise ValueError("scripted inner and outer models must be used together (offline smoke)")
        if args.provider == "scripted":
            if args.fixture is None or args.outer_fixture is None:
                raise ValueError("offline smoke requires --fixture and --outer-fixture")
            if args.thinking or args.outer_thinking:
                raise ValueError("model API options do not apply to a scripted fixture")
            inner = lambda job: runner.ScriptedBackend(args.fixture, job)  # noqa: E731
            outer = optimizer.ScriptedOuterBackend(args.outer_fixture,
                                                   model=args.outer_model or "scripted-outer")
            mode = "offline_smoke"
        else:
            if args.fixture is not None or args.outer_fixture is not None:
                raise ValueError("fixtures apply only to scripted offline smoke runs")
            if not args.outer_model:
                raise ValueError("--outer-model must name an exact outer model version")
            inner = lambda job: _http(args.provider, job["model"], args, "")  # noqa: E731
            outer = _http(args.outer_provider, args.outer_model, args, "outer_")
            mode = "model_experiment"
        if not args.execute:
            for job in bundle["plan"]["jobs"]:
                inner(job)  # configuration validation only; never reads an API key
            print(json.dumps({"execution_status": "not_run", "mode": mode,
                              "manifest_sha256": bundle["manifest_sha256"],
                              "per_candidate_reservation": bundle["reservations"],
                              "maximum_reservations": bundle["maximum_reservations"],
                              "declared_budgets": bundle["manifest"]["budgets"]}, indent=2))
            return 0
        result = optimizer.run_optimizer(args.manifest, args.plan, args.pack, args.output, inner, outer,
                                         device=args.device, timeout=args.check_timeout, resume=args.resume,
                                         execution_mode=mode)
        print(json.dumps({"output": str(args.output), "mode": mode,
                          "selected_policy_sha256": result["selected_policy_sha256"],
                          "promoted": result["promoted"],
                          "outer_calls": result["costs"]["outer_search"]["outer_model"]["calls"],
                          "outer_failed_calls": result["costs"]["outer_search"]["outer_model"]["failed_calls"]},
                         indent=2))
        return 0
    except (ValueError, OSError, optimizer.OptimizerError, runner.IdentityChanged) as exc:
        print(f"Optimizer error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
