"""Keep external transfer packs out of policy tuning.

A pack whose top-level ``pack_kind`` is ``"external_transfer"`` (for example
the KernelBench level-1 packs) is evaluation data for a *frozen* policy. The
existing experiment planner (``scripts/plan_harness_experiments.build_plan``)
labels every task of any pack ``development`` or ``selection_validation``, the
splits the policy optimizer tunes and selects on. This module does not change
that planner or the runner. It provides:

* ``check_plan_not_tuning_on_transfer`` - refuses a development/selection plan
  built over an external transfer pack. Callers that feed plans to the policy
  optimizer must call it; nothing in the existing planner or runner does.
* ``build_transfer_plan`` - builds a plan for an external transfer pack only
  when given a frozen policy file. The plan binds that file's sha256, labels
  every job ``external_transfer`` and ``tuning_allowed: false``. The existing
  ``runner.load_plan`` rejects such plans (it accepts only development/selection
  plans); executing them needs a transfer runner that is not implemented here.

Recoverable failures return ``(None, "message")``; success ``(value, None)``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXTERNAL_TRANSFER = "external_transfer"
TUNING_SPLITS = ("development", "selection_validation")
TRANSFER_SPLIT = "external_transfer"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def pack_kind(pack_path):
    """The pack's declared ``pack_kind`` (None when absent)."""
    try:
        pack = json.loads(Path(pack_path).read_text())
    except (OSError, ValueError) as exc:
        return None, f"cannot read pack {pack_path}: {exc}"
    if not isinstance(pack, dict):
        return None, f"pack {pack_path} is not a JSON object"
    return pack.get("pack_kind"), None


def is_external_transfer(pack_path):
    kind, error = pack_kind(pack_path)
    if error:
        return None, error
    return kind == EXTERNAL_TRANSFER, None


def check_plan_not_tuning_on_transfer(plan: dict, pack_path):
    """Refuse a tuning (development/selection) plan over an external transfer pack.

    Returns (True, None) when the plan may be used for tuning, i.e. the pack is
    not an external transfer pack. Fails closed on unreadable packs.
    """
    external, error = is_external_transfer(pack_path)
    if error:
        return None, error
    if not external:
        return True, None
    jobs = plan.get("jobs") if isinstance(plan, dict) else None
    partitions = plan.get("partitions") if isinstance(plan, dict) else None
    splits = {job.get("split") for job in jobs or [] if isinstance(job, dict)}
    partitioned = [split for split in TUNING_SPLITS
                   if isinstance(partitions, dict) and isinstance(partitions.get(split), dict)
                   and partitions[split].get("task_ids")]
    if splits & set(TUNING_SPLITS) or partitioned:
        return None, (f"{pack_path} is an external transfer pack; it must not be used for "
                      "development or selection_validation (policy tuning). Use "
                      "build_transfer_plan with a frozen policy instead.")
    return True, None


def load_frozen_policy(policy_path):
    """Hash a frozen policy file (any JSON object). Its bytes are what the plan binds."""
    path = Path(policy_path)
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, ValueError) as exc:
        return None, f"cannot read frozen policy {path}: {exc}"
    if not isinstance(value, dict) or not value:
        return None, f"frozen policy {path} must be a nonempty JSON object"
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}, None


def build_transfer_plan(pack_path, *, policy_path, model, operators=None, methods=None, repeats=1,
                        max_model_calls=10, max_evaluations=10):
    """A not-run plan for a frozen policy on an external transfer pack.

    Job content (fingerprints, input specs, limits) comes from the existing
    planner; only the split, partitions, policy binding and ids differ.
    """
    from scripts.plan_harness_experiments import METHODS, build_plan

    external, error = is_external_transfer(pack_path)
    if error:
        return None, error
    if not external:
        return None, f"{pack_path} is not an external transfer pack"
    policy, error = load_frozen_policy(policy_path)
    if error:
        return None, error
    try:
        pack = json.loads(Path(pack_path).read_text())
        ids = [task["id"] for task in pack["tasks"]]
        # Failures count: the plan always covers every task of the pack.
        if operators is not None and sorted(operators) != sorted(ids):
            return None, "a transfer plan must schedule every task in the pack (failures count as failures)"
        plan = build_plan(pack_path, model=model, methods=tuple(methods or METHODS[:3]),
                          operators=tuple(operators or ids), repeats=repeats,
                          max_model_calls=max_model_calls, max_evaluations=max_evaluations)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"cannot plan transfer run: {exc}"
    if policy["sha256"] != load_frozen_policy(policy_path)[0]["sha256"]:
        return None, "frozen policy changed while planning"
    families = sorted({task.get("family") for task in pack["tasks"] if task.get("family")})
    plan["partitions"] = {
        "scope": "external_transfer_pack", "is_private_final_test": False, "tuning_allowed": False,
        "note": ("External transfer evaluation of a frozen policy. Results must not select or "
                 "edit policies, prompts, models, caps, or tolerances."),
        TRANSFER_SPLIT: {"task_ids": ids, "families": families},
    }
    plan["frozen_policy"] = policy
    for job in plan["jobs"]:
        job["split"] = TRANSFER_SPLIT
        job["frozen_policy_sha256"] = policy["sha256"]
        job.pop("run_id", None)
    plan_id = _digest({"jobs": plan["jobs"], "partitions": plan["partitions"],
                       "frozen_policy": policy})[:20]
    plan["plan_id"] = plan_id
    for job in plan["jobs"]:
        job["run_id"] = f"{plan_id}-{job['task']}-{job['method']}-r{job['repeat']:03d}"
    _, error = check_plan_not_tuning_on_transfer(plan, pack_path)
    if error:
        return None, error
    return plan, None
