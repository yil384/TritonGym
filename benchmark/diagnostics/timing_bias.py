"""DIAGNOSTIC ONLY: measure synchronization and candidate-instrumentation bias.

The shared public scorer times the candidate with a lightweight runtime guard
and a device-wide completion barrier before the end CUDA event; the trusted
oracle is timed without the guard. Before publication timing claims, this tool
quantifies those effects on reviewed oracle code. For each task/case it reports:

(a) production self-vs-self: ``scoring.profile_candidate(task, oracle, oracle)``;
    the same code on the guarded candidate path and the unguarded oracle path.
    A ratio away from 1.0 estimates candidate-instrumentation bias;
(b) one fresh worker per task timing the same oracle in paired rounds whose
    variant order follows a Williams (carry-over balanced) Latin square, with
    plain CUDA events, with/without the pre-end device synchronize and
    with/without the candidate launch guard (``eligibility.guarded_call``), plus
    the production ``scoring._checked_call`` paths reused read-only as a check
    that the replica matches the production ordering;
(c) ``triton.testing.do_bench`` as an external reference with a different
    protocol (same inputs reused, no per-call checks); skipped for tasks with
    declared mutations, whose repeated in-place calls would change the workload.

Every timed output is checked against the reference outside the timed interval.
Bootstrap intervals resample within-process invocation rounds; those samples
are NOT independent task-level observations. Reports are labeled
``diagnostic_bias_measurement`` and are never scored results. This module must
not be imported by the policy-facing experiment session or its policies.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from benchmark.diagnostics import common
from benchmark.taskpacks import core, eligibility, scoring


REPORT_KIND = "diagnostic_bias_measurement"
DIAGNOSTIC_PROTOCOL = "tritongym.timing-bias-diagnostic.v1"
DEFAULT_PACK = core.REPO_ROOT / "benchmark/taskpacks/derived/starting-oracles.json"
DEFAULT_ORACLE_DIR = core.REPO_ROOT / "examples/experiments/oracles"
LABELS = {"report_kind": REPORT_KIND, "scored_result": False, "scored_submission": False,
          "leaderboard_ready": False, "private_evaluation": "not_run",
          "sample_independence": ("Bootstrap intervals resample within-process invocation rounds; "
                                  "they are not independent task-level observations.")}
# name -> (guarded, pre-end device synchronize, implementation)
VARIANTS = {
    "unguarded_sync_before_end": (False, True, "replica"),
    "unguarded_no_sync_before_end": (False, False, "replica"),
    "guarded_sync_before_end": (True, True, "replica"),
    "guarded_no_sync_before_end": (True, False, "replica"),
    "production_oracle_path": (False, True, "scoring._checked_call"),
    "production_candidate_path": (True, True, "scoring._checked_call"),
}
GUARDED_VARIANTS = tuple(name for name, (guarded, _, _) in VARIANTS.items() if guarded)
# name -> (numerator variant, denominator variant, interpretation)
RATIOS = {
    "barrier_effect_unguarded": ("unguarded_sync_before_end", "unguarded_no_sync_before_end",
                                 "pre-end device synchronize, oracle-style path"),
    "barrier_effect_guarded": ("guarded_sync_before_end", "guarded_no_sync_before_end",
                               "pre-end device synchronize, candidate-style path"),
    "guard_effect_with_barrier": ("guarded_sync_before_end", "unguarded_sync_before_end",
                                  "candidate launch guard under the production barrier"),
    "guard_effect_without_barrier": ("guarded_no_sync_before_end", "unguarded_no_sync_before_end",
                                     "candidate launch guard without the barrier"),
    "production_candidate_over_oracle_path": ("production_candidate_path", "production_oracle_path",
                                              "production paths on identical code, same worker"),
    "replica_check_oracle_path": ("production_oracle_path", "unguarded_sync_before_end",
                                  "replica fidelity; expected near 1"),
    "replica_check_candidate_path": ("production_candidate_path", "guarded_sync_before_end",
                                     "replica fidelity; expected near 1"),
}
SELF_VS_SELF = "production_self_vs_self_candidate_over_oracle"
DEFAULT_SETTINGS = {"warmup_iterations": 5, "measured_iterations": 50, "max_relative_iqr": 0.25,
                    "bootstrap_resamples": 2000, "bootstrap_seed": 0, "do_bench": True,
                    "do_bench_warmup_ms": 25, "do_bench_rep_ms": 100, "timeout": 600}
IDENTITY_FIELDS = ("pack_sha256", "protocol_version", "settings", "oracle_sha256", "scorer_sources",
                   "diagnostic_sha256")
ENVIRONMENT_FIELDS = ("gpu", "gpu_uuid", "gpu_pci_bus_id", "cuda_visible_devices", "compute_capability",
                      "driver_version", "torch", "triton", "cuda_runtime", "python")
# The physical device must be identified; a missing UUID is never treated as a match.
REQUIRED_DEVICE_FIELDS = ("gpu_uuid",)
# Pairs built to have equal distributions (replica vs production path). Their
# order is noise, so they never count as a ranking change.
EQUIVALENT_VARIANT_PAIRS = (frozenset({"production_oracle_path", "unguarded_sync_before_end"}),
                            frozenset({"production_candidate_path", "guarded_sync_before_end"}))
# Ratios that are ~1.0 in every case by construction; their case order is noise.
RANKING_EXCLUDED_RATIOS = ("replica_check_oracle_path", "replica_check_candidate_path")
ORDER_DESIGN = "williams_balanced_latin_square"
COMPARE_EXIT_STATUS = {"consistent": 0, "inconsistent": 1, "incomplete": 4}


def normalize_settings(settings=None):
    """``(settings, None)`` or ``(None, error)``; unknown knobs are rejected."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or set(settings) - set(DEFAULT_SETTINGS):
        return None, "unknown diagnostic settings"
    result = {**DEFAULT_SETTINGS, **settings}
    integer_ranges = {"warmup_iterations": (1, 100), "measured_iterations": (5, 200),
                      "bootstrap_resamples": (100, 100_000), "bootstrap_seed": (0, 2**63 - 1),
                      "do_bench_warmup_ms": (1, 10_000), "do_bench_rep_ms": (1, 60_000)}
    for name, (lower, upper) in integer_ranges.items():
        if type(result[name]) is not int or not lower <= result[name] <= upper:
            return None, f"{name} must be an integer in [{lower}, {upper}]"
    if type(result["do_bench"]) is not bool:
        return None, "do_bench must be a boolean"
    value = result["max_relative_iqr"]
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1:
        return None, "max_relative_iqr must be finite and in [0, 1]"
    value = result["timeout"]
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 < value <= 3600:
        return None, "timeout must be finite and in (0, 3600]"
    result["max_relative_iqr"] = float(result["max_relative_iqr"])
    return result, None


def summarize(samples, max_relative_iqr):
    """Production sample summary (reused read-only); ``(summary, None)`` or ``(None, error)``."""
    try:
        return scoring.summarize_samples(list(samples), max_relative_iqr), None
    except ValueError as exc:
        return None, str(exc)


def _median_ratio(numerator, denominator):
    return statistics.median(numerator) / statistics.median(denominator)


def bootstrap_ratio(numerator, denominator, *, resamples, seed):
    """Ratio of medians with a percentile 95% interval over paired rounds.

    Round ``i`` of the numerator and denominator were measured together, so the
    same round indices are resampled for both. Returns ``(result, None)`` or
    ``(None, error)``. Rounds are within-process, not independent observations.
    """
    numerator, denominator = list(numerator), list(denominator)
    if len(numerator) != len(denominator) or len(numerator) < 5:
        return None, "paired bootstrap needs equal-length sample lists with at least five rounds"
    if any(type(value) not in {int, float} or not math.isfinite(value) or value <= 0
           for value in numerator + denominator):
        return None, "bootstrap samples must be finite and positive"
    if type(resamples) is not int or resamples < 1:
        return None, "resamples must be a positive integer"
    generator = random.Random(seed)
    count = len(numerator)
    estimates = []
    for _ in range(resamples):
        indices = [generator.randrange(count) for _ in range(count)]
        estimates.append(_median_ratio([numerator[i] for i in indices], [denominator[i] for i in indices]))
    estimates.sort()
    return {"ratio": _median_ratio(numerator, denominator),
            "ci95": [scoring._quantile(estimates, 0.025), scoring._quantile(estimates, 0.975)],
            "resamples": resamples, "seed": seed, "paired_rounds": count,
            "interval_scope": "within_process_rounds_not_independent_observations"}, None


def analyze_case(variant_samples, settings, *, self_vs_self=None):
    """Summaries and bias ratios from raw samples (pure; CPU-testable)."""
    result = {"variants": {}, "ratios": {}, "analysis_errors": {}}
    for name, samples in variant_samples.items():
        summary, error = summarize(samples, settings["max_relative_iqr"])
        if error:
            result["analysis_errors"][name] = error
        else:
            result["variants"][name] = summary
    pairs = {name: (numerator, denominator) for name, (numerator, denominator, _) in RATIOS.items()}
    sources = dict(variant_samples)
    if self_vs_self is not None:
        sources["__self_candidate"], sources["__self_oracle"] = self_vs_self
        pairs[SELF_VS_SELF] = ("__self_candidate", "__self_oracle")
    for index, (name, (numerator, denominator)) in enumerate(pairs.items()):
        if numerator not in sources or denominator not in sources:
            continue
        ratio, error = bootstrap_ratio(sources[numerator], sources[denominator],
                                       resamples=settings["bootstrap_resamples"],
                                       seed=settings["bootstrap_seed"] + index)
        if error:
            result["analysis_errors"][name] = error
        else:
            result["ratios"][name] = ratio
    return result


def williams_orders(count):
    """Variant-index orders of a Williams design; each ordered neighbor pair is balanced.

    For an even ``count`` the ``count`` rows contain every ordered adjacent pair
    exactly once; for an odd ``count`` the ``2 * count`` rows (square plus its
    mirror) contain every pair exactly twice. Position and first-order
    carry-over effects are therefore balanced over full cycles.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    base, low, high = [0], 1, count - 1
    while len(base) < count:
        base.append(low)
        low += 1
        if len(base) < count:
            base.append(high)
            high -= 1
    rows = [[(value + shift) % count for value in base] for shift in range(count)]
    if count % 2:
        rows += [list(reversed(row)) for row in rows]
    return rows


def _timed_invocation(fn, args, kwargs, expected, task, *, guarded, sync_before_end, events, execution_state):
    """Replica of the production timed-call ordering with the barrier/guard as factors."""
    fresh = core.clone_args(args)
    call_kwargs = copy.deepcopy(kwargs)
    scoring._assert_execution_state(execution_state, "oracle", "diagnostic")
    torch.cuda.synchronize()
    evidence = None
    with torch.no_grad():
        events[0].record()
        events[0].synchronize()
        if guarded:
            output, evidence = eligibility.guarded_call(fn, fresh, call_kwargs, device="cuda")
        else:
            output = fn(*fresh, **call_kwargs)
        if sync_before_end:
            torch.cuda.synchronize()
        events[1].record()
    torch.cuda.synchronize()
    elapsed = float(events[0].elapsed_time(events[1]))
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("CUDA event duration must be finite and positive")
    if guarded and evidence.get("eligible") is not True:
        raise RuntimeError(f"guarded invocation not eligible: {evidence.get('reason')}")
    scoring._assert_execution_state(execution_state, "oracle", "diagnostic")
    if scoring._mismatches(output, fresh, args, expected, task):
        raise RuntimeError("diagnostic invocation produced an incorrect output")
    return elapsed


def _do_bench(fn, args, kwargs, expected, task, settings):
    if task.get("observe_args"):
        return {"status": "not_applicable_declared_mutations",
                "note": "do_bench reuses inputs; repeated in-place calls would change the workload."}
    try:
        import triton.testing
    except Exception as exc:  # recorded, never substituted
        return {"status": "unavailable", "error_type": type(exc).__name__}
    fresh = core.clone_args(args)
    call_kwargs = copy.deepcopy(kwargs)
    with torch.no_grad():
        quantiles = triton.testing.do_bench(lambda: fn(*fresh, **call_kwargs), warmup=settings["do_bench_warmup_ms"],
                                            rep=settings["do_bench_rep_ms"], quantiles=[0.25, 0.5, 0.75])
        output = fn(*fresh, **call_kwargs)
    torch.cuda.synchronize()
    if scoring._mismatches(output, fresh, args, expected, task):
        return {"status": "incorrect_output_after_do_bench"}
    return {"status": "measured", "protocol": "triton.testing.do_bench (different protocol; not comparable "
            "to synchronized invocation latency)", "q1_ms": float(quantiles[0]),
            "median_ms": float(quantiles[1]), "q3_ms": float(quantiles[2]),
            "warmup_ms": settings["do_bench_warmup_ms"], "rep_ms": settings["do_bench_rep_ms"]}


def _summarize_evidence(evidence):
    return {key: evidence.get(key) for key in ("eligible", "status", "reason")} | {
        "triton_launches": len(evidence.get("triton_launches", [])),
        "cuda_kernel_events": len(evidence.get("cuda_kernel_events", []))}


def _measure_inline(task, oracle_code, settings, max_input_elements):
    execution_state = scoring._execution_state()
    reference = core.load_reference(task)
    rows = []
    with tempfile.TemporaryDirectory(prefix="tritongym-bias-") as directory:
        fn = scoring._load_callable(oracle_code, Path(directory) / "oracle.py", task["entry_point"], "_bias_oracle")
        scoring._assert_execution_state(execution_state, "oracle", "import")
        events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for case in task["cases"]:
            row = {"case_id": case["id"], "status": "not_measured", "samples_ms": {}, "skipped_variants": {}}
            rows.append(row)
            try:
                args, kwargs, expected = core._reference_case(task, case, reference, "cuda", max_input_elements)
                fresh = core.clone_args(args)
                with torch.no_grad():
                    output = fn(*fresh, **copy.deepcopy(kwargs))
                torch.cuda.synchronize()
                if scoring._mismatches(output, fresh, args, expected, task):
                    row["status"] = "oracle_incorrect"
                    break
                _, evidence = eligibility.observe_call(fn, core.clone_args(args), copy.deepcopy(kwargs), device="cuda")
                row["eligibility"] = _summarize_evidence(evidence)
                active = list(VARIANTS)
                if evidence.get("eligible") is not True:
                    active = [name for name in active if name not in GUARDED_VARIANTS]
                    row["skipped_variants"] = {name: "oracle_not_eligible_for_candidate_guard"
                                               for name in GUARDED_VARIANTS}
                work, guard_rows = scoring._empty_work(), []

                def run(name):
                    guarded, barrier, implementation = VARIANTS[name]
                    if implementation == "replica":
                        return _timed_invocation(fn, args, kwargs, expected, task, guarded=guarded,
                                                 sync_before_end=barrier, events=events,
                                                 execution_state=execution_state)
                    return scoring._checked_call(fn, args, kwargs, expected, task,
                                                 role="candidate" if guarded else "oracle", phase="measured",
                                                 work=work, events=events, guarded=guarded,
                                                 evidence_rows=guard_rows, execution_state=execution_state)

                for _ in range(settings["warmup_iterations"]):
                    for name in active:
                        run(name)
                samples = {name: [] for name in active}
                design = williams_orders(len(active))
                round_orders = []
                for index in range(settings["measured_iterations"]):
                    order = [active[position] for position in design[index % len(design)]]
                    round_orders.append(order)
                    for name in order:
                        samples[name].append(run(name))
                row["samples_ms"] = samples
                row["order"] = ORDER_DESIGN
                row["round_orders"] = round_orders
                row["do_bench"] = (_do_bench(fn, args, kwargs, expected, task, settings) if settings["do_bench"]
                                   else {"status": "disabled"})
                row["status"] = "measured"
            except Exception as exc:  # a CUDA fault can poison the context; stop this worker
                row.update(status="measurement_error", error_type=type(exc).__name__,
                           error_message=str(exc)[:300])
                break
    return {"status": "measured" if rows and all(r["status"] == "measured" for r in rows) else "incomplete",
            "cases": rows}


def _worker(connection, task, oracle_code, settings, max_input_elements):
    try:
        core._redact_worker_environment(())
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        torch.set_default_dtype(torch.float32)
        torch.set_default_device("cpu")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        result = _measure_inline(task, oracle_code, settings, max_input_elements)
        result["precision"] = scoring._precision()
        connection.send(result)
    except BaseException as exc:
        connection.send({"status": "worker_error", "error_type": type(exc).__name__, "cases": []})
    finally:
        connection.close()


def _run_worker(task, oracle_code, settings, max_input_elements):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(send, task, oracle_code, settings, max_input_elements))
    process.start()
    send.close()
    try:
        if receive.poll(settings["timeout"]):
            try:
                result = receive.recv()
            except EOFError:
                result = {"status": "worker_error", "error_type": "EOFError", "cases": []}
        else:
            result = {"status": "timeout", "cases": []}
    finally:
        receive.close()
        process.join(timeout=0.2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
    return result


def resolve_oracles(task_ids, *, oracle_dir=None, profile_config=None):
    """``({task: (path, code) or None}, None)``; a missing source stays an explicit ``None``."""
    if (oracle_dir is None) == (profile_config is None):
        return None, "choose exactly one of oracle_dir or profile_config"
    if profile_config is not None:
        try:
            manifest = json.loads(Path(profile_config).read_text())
            mapping = {task: Path(profile_config).parent / path for task, path in manifest["oracles"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return None, f"invalid profile configuration: {exc}"
    else:
        mapping = {task: Path(oracle_dir) / f"{task}.py" for task in task_ids}
    result = {}
    for task in task_ids:
        path = mapping.get(task)
        result[task] = (str(path), path.read_bytes().decode("utf-8")) if path is not None and path.is_file() else None
    return result, None


def measure(output, *, pack_path=DEFAULT_PACK, oracle_dir=None, profile_config=None, tasks=None,
            settings=None, max_input_elements=8_388_608):
    """Measure every selected task; ``(report, None)`` or ``(None, error)``."""
    started = time.monotonic()
    settings, error = normalize_settings(settings)
    if error:
        return None, error
    if type(max_input_elements) is not int or max_input_elements < 1:
        return None, "max_input_elements must be a positive integer"
    output = Path(output)
    if output.exists():
        return None, f"{output} exists; diagnostic evidence is never overwritten"
    pack_path = Path(pack_path)
    try:
        pack = core.load_pack(pack_path)
    except (OSError, ValueError) as exc:
        return None, f"cannot load pack: {exc}"
    available = [task["id"] for task in pack["tasks"]]
    task_ids = list(available if tasks is None else tasks)
    if not task_ids or len(task_ids) != len(set(task_ids)) or set(task_ids) - set(available):
        return None, "tasks must be a nonempty, duplicate-free subset of the pack"
    if oracle_dir is None and profile_config is None:
        oracle_dir = DEFAULT_ORACLE_DIR
    oracles, error = resolve_oracles(task_ids, oracle_dir=oracle_dir, profile_config=profile_config)
    if error:
        return None, error
    cuda = torch.cuda.is_available()
    report = {**LABELS, "schema_version": 1, "diagnostic_protocol_version": DIAGNOSTIC_PROTOCOL,
              "status": "running", "git": common.git_identity(), "environment": common.environment(cuda),
              "pack_path": str(pack_path), "pack_sha256": common.sha256_file(pack_path),
              "protocol_version": pack["protocol_version"], "settings": settings,
              "max_input_elements": max_input_elements,
              "oracle_sha256": {task: None if oracles[task] is None else core.code_sha256(oracles[task][1])
                                for task in task_ids},
              "oracle_paths": {task: None if oracles[task] is None else oracles[task][0] for task in task_ids},
              "scorer_sources": scoring.source_fingerprints(),
              "diagnostic_sha256": common.sha256_file(__file__),
              "variants": {name: {"guarded": guarded, "sync_before_end": barrier, "implementation": implementation}
                           for name, (guarded, barrier, implementation) in VARIANTS.items()},
              "ratios": {name: {"numerator": n, "denominator": d, "interpretation": text}
                         for name, (n, d, text) in RATIOS.items()} | {
                  SELF_VS_SELF: {"numerator": "scorer candidate path (guarded)",
                                 "denominator": "scorer oracle path (unguarded)",
                                 "interpretation": "profile_candidate(task, oracle, oracle) on identical code"}},
              "tasks": []}
    if not cuda:
        report.update(status="blocked_no_cuda", tasks=[{"task_id": task, "status": "blocked_no_cuda"}
                                                        for task in task_ids],
                      message="A CUDA device is required; nothing was executed and no CPU timing was substituted.",
                      wall_seconds=time.monotonic() - started)
        common.write_json(output, report)
        return report, None
    for task_id in task_ids:
        task = core.load_task(pack, task_id)
        row = {"task_id": task_id, "status": "missing_oracle", "cases": []}
        report["tasks"].append(row)
        if oracles[task_id] is None:
            continue
        code = oracles[task_id][1]
        production = scoring.profile_candidate(
            task, code, code, protocol_version=pack["protocol_version"], device="cuda",
            settings={key: settings[key] for key in ("warmup_iterations", "measured_iterations", "max_relative_iqr")},
            timeout=settings["timeout"], max_input_elements=max_input_elements)
        worker = _run_worker(task, code, settings, max_input_elements)
        row.update(production_self_vs_self=production, worker_status=worker["status"],
                   worker_error_type=worker.get("error_type"), precision=worker.get("precision"))
        production_rows = {case["case_id"]: case for case in production.get("cases", [])}
        for case in worker["cases"]:
            entry = {key: case.get(key) for key in ("case_id", "status", "eligibility", "skipped_variants",
                                                    "order", "round_orders", "do_bench", "error_type",
                                                    "error_message")}
            entry["samples_ms"] = case.get("samples_ms", {})
            production_case = production_rows.get(case["case_id"], {})
            self_vs_self = None
            if production_case.get("candidate_timing") and production_case.get("oracle_timing"):
                self_vs_self = (production_case["candidate_timing"]["samples_ms"],
                                production_case["oracle_timing"]["samples_ms"])
            if case.get("status") == "measured":
                entry.update(analyze_case(entry["samples_ms"], settings, self_vs_self=self_vs_self))
            row["cases"].append(entry)
        measured = (worker["status"] == "measured" and production["status"] in {"profiled", "timing_unstable"}
                    and len(row["cases"]) == len(task["cases"]))
        row["status"] = "measured" if measured else "incomplete"
        common.write_json(output, report)
    report["status"] = "measured" if all(row["status"] == "measured" for row in report["tasks"]) else "incomplete"
    report["wall_seconds"] = time.monotonic() - started
    common.write_json(output, report)
    return report, None


def _ratio_table(report):
    table = {}
    for task in report.get("tasks", []):
        for case in task.get("cases", []):
            for name, value in case.get("ratios", {}).items():
                table[(task["task_id"], case["case_id"], name)] = value
    return table


def _variant_rankings(report):
    rankings = {}
    for task in report.get("tasks", []):
        for case in task.get("cases", []):
            variants = case.get("variants", {})
            if variants:
                rankings[f"{task['task_id']}/{case['case_id']}"] = sorted(
                    variants, key=lambda name: (variants[name]["median_ms"], name))
    return rankings


def expected_ratio_names(case):
    """Ratios a fully measured case must have: every applicable factor ratio plus self-vs-self."""
    skipped = set(case.get("skipped_variants") or {})
    return {name for name, (numerator, denominator, _) in RATIOS.items()
            if numerator not in skipped and denominator not in skipped} | {SELF_VS_SELF}


def incomplete_items(report):
    """Every reason a report cannot support a reproducibility verdict (empty when complete)."""
    problems = []
    if report.get("status") != "measured":
        problems.append(f"report status {report.get('status')!r}")
    tasks = report.get("tasks") or []
    if not tasks:
        problems.append("no tasks")
    for task in tasks:
        task_id = task.get("task_id")
        if task.get("status") != "measured":
            problems.append(f"{task_id}: task status {task.get('status')!r}")
        if not task.get("cases"):
            problems.append(f"{task_id}: no cases")
        for case in task.get("cases") or []:
            case_id = f"{task_id}/{case.get('case_id')}"
            if case.get("status") != "measured":
                problems.append(f"{case_id}: case status {case.get('status')!r}")
                continue
            if case.get("analysis_errors"):
                problems.append(f"{case_id}: analysis errors in {sorted(case['analysis_errors'])}")
            absent = sorted(expected_ratio_names(case) - set(case.get("ratios") or {}))
            if absent:
                problems.append(f"{case_id}: missing ratios {absent}")
    return problems


def _interval(entry, kind):
    return tuple(entry["ci95"]) if kind == "ratio" else (entry["q1_ms"], entry["q3_ms"])


def _separated(a, b):
    return a[1] < b[0] or b[1] < a[0]


def _ordering(entries, kind, excluded_pairs=()):
    """Ranking plus the pairs whose order is resolved (intervals separate); others are ties."""
    value = (lambda item: entries[item]["ratio"]) if kind == "ratio" else (lambda item: entries[item]["median_ms"])
    ranking = sorted(entries, key=lambda item: (value(item), item))
    resolved, ties = {}, []
    for i, first in enumerate(ranking):
        for second in ranking[i + 1:]:
            pair = frozenset({first, second})
            if pair in excluded_pairs:
                continue
            if _separated(_interval(entries[first], kind), _interval(entries[second], kind)):
                resolved[pair] = first  # the lower item
            else:
                ties.append(sorted(pair))
    return ranking, resolved, ties


def _ranking_comparison(entries_a, entries_b, kind, excluded_pairs=()):
    """Order changes count only for pairs resolved (non-overlapping intervals) in BOTH reports."""
    common_keys = sorted(set(entries_a) & set(entries_b))
    ranking_a, resolved_a, ties_a = _ordering({k: entries_a[k] for k in common_keys}, kind, excluded_pairs)
    ranking_b, resolved_b, ties_b = _ordering({k: entries_b[k] for k in common_keys}, kind, excluded_pairs)
    flips = sorted(sorted(pair) for pair in set(resolved_a) & set(resolved_b) if resolved_a[pair] != resolved_b[pair])
    return {"first": ranking_a, "second": ranking_b, "order_changed": ranking_a != ranking_b,
            "kendall_tau": _kendall_tau(ranking_a, ranking_b), "resolved_order_flips": flips,
            "changed": bool(flips), "unresolved_pairs_first": ties_a, "unresolved_pairs_second": ties_b}


def _kendall_tau(first, second):
    position = {name: index for index, name in enumerate(second)}
    items = [name for name in first if name in position]
    concordant = discordant = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if position[items[i]] < position[items[j]]:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return None if total == 0 else (concordant - discordant) / total


def compare_reports(first, second, *, max_ratio_change=0.05):
    """Compare two independent invocations; ``(comparison, None)`` or ``(None, error)``.

    The verdict is ``consistent`` only when both reports are complete (every
    task and case measured, with every expected ratio), no ratio moves by more
    than ``max_ratio_change``, and no pair whose intervals separate in both
    reports swaps order. Orders of overlapping (tied) items are informational.
    Incomplete reports give ``incomplete``; they are never a positive result.
    """
    if type(max_ratio_change) not in {int, float} or not math.isfinite(max_ratio_change) or max_ratio_change < 0:
        return None, "max_ratio_change must be finite and nonnegative"
    for report in (first, second):
        if not isinstance(report, dict) or report.get("report_kind") != REPORT_KIND:
            return None, f"both inputs must be {REPORT_KIND} reports"
        if report.get("status") == "blocked_no_cuda":
            return None, "a blocked report has no measurements to compare"
    differences = [name for name in IDENTITY_FIELDS if first.get(name) != second.get(name)]
    differences += [f"environment.{name}" for name in ENVIRONMENT_FIELDS
                    if first.get("environment", {}).get(name) != second.get("environment", {}).get(name)]
    differences += [f"environment.{name} (unknown)" for name in REQUIRED_DEVICE_FIELDS
                    if first.get("environment", {}).get(name) is None
                    or second.get("environment", {}).get(name) is None]
    if first.get("git", {}).get("commit") != second.get("git", {}).get("commit"):
        differences.append("git.commit")
    if differences:
        return None, f"reports are not comparable; identity differs in {differences}"
    incomplete = {"first": incomplete_items(first), "second": incomplete_items(second)}
    table_a, table_b = _ratio_table(first), _ratio_table(second)
    rows = []
    for key in sorted(set(table_a) & set(table_b)):
        a, b = table_a[key], table_b[key]
        change = b["ratio"] / a["ratio"] - 1
        overlap = not _separated(a["ci95"], b["ci95"])
        rows.append({"task_id": key[0], "case_id": key[1], "ratio": key[2],
                     "first": a["ratio"], "second": b["ratio"], "first_ci95": a["ci95"], "second_ci95": b["ci95"],
                     "relative_change": change, "ci95_overlap": overlap,
                     "changed": abs(change) > max_ratio_change})
    missing = sorted("/".join(key) for key in set(table_a) ^ set(table_b))
    case_rankings = {}
    for name in sorted({key[2] for key in set(table_a) & set(table_b)} - set(RANKING_EXCLUDED_RATIOS)):
        def entries(table):
            return {f"{t}/{c}": value for (t, c, n), value in table.items() if n == name}
        case_rankings[name] = _ranking_comparison(entries(table_a), entries(table_b), "ratio")
    variant_rankings = {}
    for task_a in first.get("tasks", []):
        task_b = next((t for t in second.get("tasks", []) if t.get("task_id") == task_a.get("task_id")), None)
        cases_b = {case.get("case_id"): case for case in (task_b or {}).get("cases", [])}
        for case_a in task_a.get("cases", []):
            case_b = cases_b.get(case_a.get("case_id"))
            if case_a.get("variants") and case_b and case_b.get("variants"):
                variant_rankings[f"{task_a['task_id']}/{case_a['case_id']}"] = _ranking_comparison(
                    case_a["variants"], case_b["variants"], "variant", EQUIVALENT_VARIANT_PAIRS)
    changed = sum(row["changed"] for row in rows)
    rankings_changed = (sum(v["changed"] for v in case_rankings.values())
                        + sum(v["changed"] for v in variant_rankings.values()))
    if incomplete["first"] or incomplete["second"] or missing or not rows:
        verdict = "incomplete"
    elif changed or rankings_changed:
        verdict = "inconsistent"
    else:
        verdict = "consistent"
    return {**LABELS, "comparison_kind": "independent_invocation_comparison",
            "max_ratio_change": max_ratio_change, "ratios_compared": len(rows), "ratios_changed": changed,
            "rankings_changed": rankings_changed, "missing_in_one_report": missing,
            "incomplete": incomplete, "verdict": verdict,
            "ranking_rule": ("A ranking change counts only for a pair whose intervals separate in both reports "
                             "(ratio: bootstrap ci95; variant: q1-q3). Replica-check ratios and replica-vs-"
                             "production variant pairs are equal by design and excluded."),
            "ratios": rows, "case_rankings": case_rankings, "variant_rankings": variant_rankings,
            "note": "Two invocations are two process-level repeats on one device, not a population of devices."}, None


def _measure_cli_args(args):
    # The child runs with cwd=REPO_ROOT, so every path is resolved against the caller's cwd here.
    result = ["--pack", str(Path(args.pack).resolve()), "--max-input-elements", str(args.max_input_elements),
              "--settings-json", json.dumps(args.settings)]
    if args.oracle_dir is not None:
        result += ["--oracle-dir", str(Path(args.oracle_dir).resolve())]
    if args.profile_config is not None:
        result += ["--profile-config", str(Path(args.profile_config).resolve())]
    if args.tasks:
        result += ["--tasks", *args.tasks]
    return result


def run_twice(output_dir, measure_args, *, max_ratio_change=0.05):
    """Two separate process invocations, then a comparison; ``(comparison, None)`` or ``(None, error)``."""
    output_dir, error = common.fresh_output_dir(Path(output_dir).resolve())
    if error:
        return None, error
    reports = []
    for index in (1, 2):
        path = output_dir / f"invocation-{index}.json"
        completed = subprocess.run([sys.executable, "-m", "benchmark.diagnostics.timing_bias", "measure",
                                    "--output", str(path), *measure_args], cwd=core.REPO_ROOT,
                                   env=dict(os.environ), check=False)
        if not path.is_file():
            return None, f"invocation {index} wrote no report (exit status {completed.returncode})"
        reports.append(json.loads(path.read_text()))
    if any(report["status"] == "blocked_no_cuda" for report in reports):
        return None, "blocked_no_cuda: both invocation reports were saved; no comparison is possible"
    comparison, error = compare_reports(*reports, max_ratio_change=max_ratio_change)
    if error:
        return None, error
    common.write_json(output_dir / "comparison.json", comparison)
    return comparison, None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_measure_options(command):
        command.add_argument("--pack", "--case-pack", dest="pack", type=Path, default=DEFAULT_PACK,
                             help="Task/case pack, e.g. a realistic performance pack.")
        sources = command.add_mutually_exclusive_group()
        sources.add_argument("--oracle-dir", type=Path, help="Directory of reviewed <task_id>.py oracles.")
        sources.add_argument("--profile-config", type=Path, help="Profile manifest whose oracle map to use.")
        command.add_argument("--tasks", nargs="+", help="Task ids (default: every task in the pack).")
        command.add_argument("--settings-json", dest="settings", type=json.loads, default={},
                             help=f"Override settings; defaults {json.dumps(DEFAULT_SETTINGS)}.")
        command.add_argument("--max-input-elements", type=int, default=8_388_608)

    measure_parser = commands.add_parser("measure", help="One invocation; writes one JSON report.")
    measure_parser.add_argument("--output", type=Path, required=True)
    add_measure_options(measure_parser)
    twice = commands.add_parser("run-twice", help="Two independent process invocations plus comparison.")
    twice.add_argument("--output-dir", type=Path, required=True)
    twice.add_argument("--max-ratio-change", type=float, default=0.05)
    add_measure_options(twice)
    compare = commands.add_parser("compare", help="Compare two saved invocation reports.")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--max-ratio-change", type=float, default=0.05)
    matched = commands.add_parser(
        "matched-self", help="Self-vs-self check of the matched_replay_v1 protocol (identical oracle source "
                             "as candidate and oracle); verdict passed/failed/incomplete.")
    matched.add_argument("--output", type=Path, required=True)
    matched.add_argument("--pack", "--case-pack", dest="pack", type=Path,
                         default=core.REPO_ROOT / "benchmark/taskpacks/performance.json")
    matched_sources = matched.add_mutually_exclusive_group()
    matched_sources.add_argument("--oracle-dir", type=Path, help="Directory of reviewed <task_id>.py oracles.")
    matched_sources.add_argument("--profile-config", type=Path, help="Profile manifest whose oracle map to use.")
    matched.add_argument("--tasks", nargs="+", help="Task ids (default: every task in the pack).")
    matched.add_argument("--settings-json", dest="settings", type=json.loads, default={},
                         help="matched_replay_v1 settings overrides (see matched_timing.DEFAULT_SETTINGS).")
    matched.add_argument("--max-input-elements", type=int, default=8_388_608)
    matched.add_argument("--timeout", type=float, default=900)
    matched.add_argument("--tolerance", type=float, default=0.05,
                         help="A case passes when its bootstrap ci95 intersects [1 - tol, 1 + tol].")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        if args.output.exists():
            parser.error(f"{args.output} exists; diagnostic evidence is never overwritten")
        try:
            reports = [json.loads(Path(path).read_text()) for path in (args.first, args.second)]
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read reports: {exc}")
        comparison, error = compare_reports(*reports, max_ratio_change=args.max_ratio_change)
        if error:
            print(f"Comparison error: {error}", file=sys.stderr)
            return 2
        common.write_json(args.output, comparison)
        print(json.dumps({key: comparison[key] for key in ("verdict", "ratios_compared", "ratios_changed",
                                                           "rankings_changed", "incomplete")}, indent=2))
        return COMPARE_EXIT_STATUS[comparison["verdict"]]
    if not isinstance(args.settings, dict):
        parser.error("--settings-json must be a JSON object")
    if args.command == "matched-self":
        from benchmark.diagnostics import matched_self  # imported only for this subcommand
        report, error = matched_self.measure(args.output, pack_path=args.pack, oracle_dir=args.oracle_dir,
                                             profile_config=args.profile_config, tasks=args.tasks,
                                             settings=args.settings, max_input_elements=args.max_input_elements,
                                             timeout=args.timeout, tolerance=args.tolerance)
        if error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"report_kind": report["report_kind"], "verdict": report["verdict"],
                          "output": str(args.output)}, indent=2))
        return matched_self.EXIT_STATUS[report["verdict"]]
    if args.command == "run-twice":
        _, error = normalize_settings(args.settings)
        if error:
            parser.error(error)
        comparison, error = run_twice(args.output_dir, _measure_cli_args(args),
                                      max_ratio_change=args.max_ratio_change)
        if error:
            print(f"Diagnostic error: {error}", file=sys.stderr)
            return 3 if error.startswith("blocked_no_cuda") else 2
        print(json.dumps({key: comparison[key] for key in ("verdict", "ratios_compared", "ratios_changed",
                                                           "rankings_changed", "incomplete")}, indent=2))
        return COMPARE_EXIT_STATUS[comparison["verdict"]]
    report, error = measure(args.output, pack_path=args.pack, oracle_dir=args.oracle_dir,
                            profile_config=args.profile_config, tasks=args.tasks, settings=args.settings,
                            max_input_elements=args.max_input_elements)
    if error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"report_kind": report["report_kind"], "status": report["status"],
                      "output": str(args.output)}, indent=2))
    return {"measured": 0, "blocked_no_cuda": 3}.get(report["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
