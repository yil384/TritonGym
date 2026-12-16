#!/usr/bin/env python3
"""Run the bounded policy-configuration optimizer from a validated manifest.

Without --execute this only validates the manifest, plan, anchors, and budget
reservations; it never calls a model or evaluator. See
docs/tritongym2-policy-optimizer.md.

With --cycle and --method the frozen cycle manifest is checked first and
supplies the manifest, plan, pack, model settings, timeouts, and device. A
flag that disagrees with the cycle is refused before any model is built. See
docs/tritongym2-optimizer-cycle.md.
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
from scripts import optimizer_cycle  # noqa: E402

FALLBACKS = {"pack": ROOT / "benchmark/taskpacks/development.json", "max_output_tokens": 4096,
             "outer_max_output_tokens": 4096, "model_timeout": 60, "check_timeout": 30, "device": "cuda"}
# Not recorded in a cycle manifest, so not accepted for a cycle run.
UNPINNED = ("base_url", "api_version", "outer_base_url", "outer_api_version", "fixture", "outer_fixture")


def _apply_cycle(args):
    """Take every run setting from the checked cycle; refuse a flag that disagrees."""
    if args.method is None:
        raise ValueError("--cycle requires --method")
    given = [name for name in UNPINNED if getattr(args, name) is not None]
    if given:
        raise ValueError(f"not allowed with --cycle (not pinned by the cycle manifest): {given}")
    frozen = optimizer_cycle.launch_settings(args.cycle, args.method)
    args.cycle_sha256 = frozen.pop("cycle_sha256")
    for name, value in frozen.items():
        flag = getattr(args, name)
        if flag is not None and (Path(flag).resolve() if isinstance(value, Path) else flag) != value:
            raise ValueError(f"--{name.replace('_', '-')} differs from the frozen cycle: "
                             f"{str(flag)!r} given, {str(value)!r} frozen")
        setattr(args, name, value)


def _http(provider, model, args, prefix):
    return HTTPModelBackend(provider, model, api_key_env=getattr(args, prefix + "api_key_env"),
                            base_url=getattr(args, prefix + "base_url"),
                            api_version=getattr(args, prefix + "api_version"),
                            temperature=getattr(args, prefix + "temperature"),
                            max_output_tokens=getattr(args, prefix + "max_output_tokens"),
                            timeout=args.model_timeout, thinking=getattr(args, prefix + "thinking"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, help="Frozen cycle manifest; checked before anything runs.")
    parser.add_argument("--method", choices=("typed", "dynamic"), help="Method of the cycle to run.")
    parser.add_argument("--manifest", type=Path, help="Required without --cycle.")
    parser.add_argument("--plan", type=Path, help="Required without --cycle.")
    parser.add_argument("--pack", type=Path, help="Default: benchmark/taskpacks/development.json.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("scripted", "deepseek", "anthropic"),
                        help="Inner (deployment) model provider for screening/selection runs. "
                             "Required without --cycle.")
    parser.add_argument("--fixture", type=Path, help="Inner scripted fixture (offline smoke only).")
    parser.add_argument("--outer-provider", choices=("scripted", "deepseek", "anthropic"),
                        help="Required without --cycle.")
    parser.add_argument("--outer-model", help="Exact outer model version (required for HTTP providers).")
    parser.add_argument("--outer-fixture", type=Path, help="Outer scripted fixture (offline smoke only).")
    for prefix in ("", "outer-"):
        parser.add_argument(f"--{prefix}api-key-env")
        parser.add_argument(f"--{prefix}base-url")
        parser.add_argument(f"--{prefix}api-version")
        parser.add_argument(f"--{prefix}temperature", type=float, default=None)
        parser.add_argument(f"--{prefix}max-output-tokens", type=int, help="Default 4096.")
        parser.add_argument(f"--{prefix}thinking", choices=("enabled", "disabled"),
                            help="DeepSeek only: switch hidden reasoning, which counts against the output-token cap.")
    parser.add_argument("--model-timeout", type=float, help="Default 60.")
    parser.add_argument("--check-timeout", type=float, help="Default 30.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default cuda.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true",
                        help="Actually invoke models/checkers; otherwise validate and print reservations only.")
    args = parser.parse_args(argv)
    try:
        args.cycle_sha256 = None
        if args.cycle is not None:
            _apply_cycle(args)
        elif args.method is not None:
            raise ValueError("--method applies only with --cycle")
        else:
            missing = [name for name in ("manifest", "plan", "provider", "outer_provider")
                       if getattr(args, name) is None]
            if missing:
                raise ValueError(f"required without --cycle: {missing}")
        for name, value in FALLBACKS.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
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
            print(json.dumps({"execution_status": "not_run", "mode": mode, "cycle_sha256": args.cycle_sha256,
                              "manifest_sha256": bundle["manifest_sha256"],
                              "per_candidate_reservation": bundle["reservations"],
                              "maximum_reservations": bundle["maximum_reservations"],
                              "declared_budgets": bundle["manifest"]["budgets"]}, indent=2))
            return 0
        result = optimizer.run_optimizer(args.manifest, args.plan, args.pack, args.output, inner, outer,
                                         device=args.device, timeout=args.check_timeout, resume=args.resume,
                                         execution_mode=mode)
        print(json.dumps({"output": str(args.output), "mode": mode, "cycle_sha256": args.cycle_sha256,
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
