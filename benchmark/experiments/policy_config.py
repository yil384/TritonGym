"""Versioned, validated policy configurations for the starting policies.

A policy configuration holds only the *editable surface* of a policy: prompt
text segments and a few bounded controller settings. Tool contracts (the
dynamic action protocol and the profiling-tool descriptions), the evaluator,
tasks, splits, metrics, and resource limits are deliberately absent; they are
not configurable here and the outer optimizer cannot change them.

The default configuration reproduces the original policies byte-for-byte.
Recoverable validation failures return ``(None, "reason")``; success returns
``(value, None)``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re


SCHEMA_VERSION = 1
KIND = "tritongym_policy_config"
METHODS = ("dynamic", "fixed", "resampling", "typed")

# Original prompt text. policies.py builds its module constants from these, so
# the default configuration is the original behavior by construction.
DEFAULT_SYSTEM = (
    "You write Triton GPU kernels for an explicitly specified task. Follow the "
    "public input/output and mutation contract exactly. Tensor allocation and "
    "metadata handling may use PyTorch; implement the computation in Triton. "
    "Public checks currently establish correctness only, not Triton eligibility "
    "or performance. Never infer a speedup from a correctness pass."
)
# The typed controller (typed_controller.py) has its own base system text: it
# also tells the model that eligibility and speed are known only by state.
TYPED_SYSTEM = (
    "You write Triton GPU kernels for an explicitly specified task. Follow the "
    "public input/output and mutation contract exactly. Tensor allocation and "
    "metadata handling may use PyTorch; implement the computation in Triton. "
    "Public checks establish correctness only. Triton eligibility and speed are "
    "known only for candidates whose state says so. Never infer a speedup from a "
    "correctness pass."
)
DEFAULT_PROMPTS = {
    "system": DEFAULT_SYSTEM,
    "dynamic_guidance": "",
    "task_instruction": ("Implement the following public task. Return complete Python "
                         "source with the required entry point.\n"),
    "revision_instruction": "\nRevise the previous candidate using its public feedback:\n",
    "last_issue_prefix": "\nLast response issue: ",
}
DEFAULT_CONTROLLER = {
    "recent_history_window": 3,
    "revision_history_window": 1,
    "profile_after_correct": True,
    "profile_min_remaining_model_calls": 0,
}

# Field -> (minimum length, maximum length) in characters.
PROMPT_FIELDS = {
    "system": (1, 8000),
    "dynamic_guidance": (0, 4000),
    "task_instruction": (1, 2000),
    "revision_instruction": (1, 2000),
    "last_issue_prefix": (1, 500),
}
# Field -> ("int", minimum, maximum) or ("bool",).
CONTROLLER_FIELDS = {
    "recent_history_window": ("int", 0, 8),
    "revision_history_window": ("int", 1, 4),
    "profile_after_correct": ("bool",),
    "profile_min_remaining_model_calls": ("int", 0, 100),
}
TOP_FIELDS = {"schema_version", "kind", "name", "method", "description", "prompts", "controller"}
MAX_PROMPT_CHARACTERS = 16000
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# Characters that cannot appear in a prompt segment (NUL and other C0 controls
# except tab/newline/carriage return).
_FORBIDDEN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def default_config(method="dynamic", *, name="initial"):
    """Return the configuration equivalent to the original policy for method."""
    return {"schema_version": SCHEMA_VERSION, "kind": KIND, "name": name, "method": method,
            "description": "Frozen starting policy: original prompts and controller settings.",
            "prompts": default_prompts(method), "controller": copy.deepcopy(DEFAULT_CONTROLLER)}


def default_prompts(method):
    """Default prompt segments for method; only the typed controller differs (its system text)."""
    prompts = copy.deepcopy(DEFAULT_PROMPTS)
    if method == "typed":
        prompts["system"] = TYPED_SYSTEM
    return prompts


def behavior(config):
    """The behavior-relevant part of a validated configuration."""
    return {"schema_version": config["schema_version"], "method": config["method"],
            "prompts": config["prompts"], "controller": config["controller"]}


def policy_sha256(config):
    """Canonical hash of method, prompts, and controller settings.

    Name and description are labels and are excluded, so a renamed copy of a
    policy is the same policy.
    """
    return hashlib.sha256(_canonical(behavior(config)).encode("utf-8")).hexdigest()


def is_default(config):
    return policy_sha256(config) == policy_sha256(default_config(config["method"]))


def validate_policy_config(value):
    """Validate shape, types, and ranges before any model or evaluator call."""
    if not isinstance(value, dict):
        return None, "policy config must be an object"
    unknown = set(value) - TOP_FIELDS
    if unknown:
        return None, f"unknown policy config fields: {sorted(unknown)}"
    missing = TOP_FIELDS - set(value) - {"description"}
    if missing:
        return None, f"missing policy config fields: {sorted(missing)}"
    if type(value["schema_version"]) is not int or value["schema_version"] != SCHEMA_VERSION:
        return None, "unsupported policy config schema_version"
    if value["kind"] != KIND:
        return None, "policy config kind must be " + KIND
    if not isinstance(value["name"], str) or NAME.fullmatch(value["name"]) is None:
        return None, "policy config name must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
    if value["method"] not in METHODS:
        return None, f"policy config method must be one of {list(METHODS)}"
    description = value.get("description", "")
    if not isinstance(description, str) or len(description) > 2000:
        return None, "description must be a string of at most 2000 characters"
    prompts, controller = value["prompts"], value["controller"]
    if not isinstance(prompts, dict) or set(prompts) != set(PROMPT_FIELDS):
        return None, f"prompts must contain exactly {sorted(PROMPT_FIELDS)}"
    for field, (low, high) in PROMPT_FIELDS.items():
        text = prompts[field]
        if not isinstance(text, str) or not low <= len(text) <= high:
            return None, f"prompts.{field} must be a string of {low}..{high} characters"
        if _FORBIDDEN.search(text):
            return None, f"prompts.{field} contains control characters"
    if sum(len(text) for text in prompts.values()) > MAX_PROMPT_CHARACTERS:
        return None, f"prompt segments exceed {MAX_PROMPT_CHARACTERS} characters in total"
    if not isinstance(controller, dict) or set(controller) != set(CONTROLLER_FIELDS):
        return None, f"controller must contain exactly {sorted(CONTROLLER_FIELDS)}"
    for field, rule in CONTROLLER_FIELDS.items():
        setting = controller[field]
        if rule[0] == "bool":
            if type(setting) is not bool:
                return None, f"controller.{field} must be a boolean"
        elif type(setting) is not int or not rule[1] <= setting <= rule[2]:
            return None, f"controller.{field} must be an integer in [{rule[1]}, {rule[2]}]"
    result = {"schema_version": SCHEMA_VERSION, "kind": KIND, "name": value["name"],
              "method": value["method"], "description": description,
              "prompts": {key: prompts[key] for key in PROMPT_FIELDS},
              "controller": {key: controller[key] for key in CONTROLLER_FIELDS}}
    return result, None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("nonfinite JSON")


def parse_json(text):
    """Strict JSON parse: no duplicate keys or NaN/Infinity."""
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_constant), None
    except (ValueError, RecursionError) as exc:
        return None, f"invalid JSON: {exc}"


def load_policy_config(path):
    """Load and validate a policy configuration file."""
    try:
        raw = Path(path).read_bytes().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        return None, f"cannot read policy config: {type(exc).__name__}"
    data, error = parse_json(raw)
    if error:
        return None, error
    return validate_policy_config(data)


def render(config):
    """Policy text and controller settings used by policies.run_policy."""
    return {"prompts": dict(config["prompts"]), "controller": dict(config["controller"])}


# Fields each method actually reads in policies.run_policy. Any other field is
# inert for that method: editing it cannot change behavior. The profile
# schedule fields are read only by fixed/resampling and only when the public
# profiling tool is enabled; profile_min_remaining_model_calls is read only
# while profile_after_correct is true.
ACTIVE_FIELDS = {
    "dynamic": {"prompts": ("system", "dynamic_guidance"),
                "controller": ("recent_history_window",)},
    "fixed": {"prompts": ("system", "task_instruction", "revision_instruction", "last_issue_prefix"),
              "controller": ("revision_history_window", "profile_after_correct",
                             "profile_min_remaining_model_calls")},
    "resampling": {"prompts": ("system", "task_instruction"),
                   "controller": ("profile_after_correct", "profile_min_remaining_model_calls")},
    # The typed controller reads its base system text and one guidance segment
    # (`dynamic_guidance`, appended after its action protocol). Its states,
    # actions, selection rule, and settings stay in its frozen configuration.
    "typed": {"prompts": ("system", "dynamic_guidance"), "controller": ()},
}
PROFILING_FIELDS = ("profile_after_correct", "profile_min_remaining_model_calls")


def active_fields(method, *, profiling=True):
    """Return ({"prompts": [...], "controller": [...]}, None) for fields method reads."""
    if method not in ACTIVE_FIELDS:
        return None, f"unknown policy method: {method!r}"
    fields = ACTIVE_FIELDS[method]
    controller = [field for field in fields["controller"] if profiling or field not in PROFILING_FIELDS]
    return {"prompts": list(fields["prompts"]), "controller": controller}, None


def effective_behavior(config, *, profiling=True):
    """Behavior with every field the method does not read reset to its default.

    Two configurations with equal effective behavior produce identical model
    requests and control flow, so they are the same policy for search purposes.
    """
    fields, error = active_fields(config["method"], profiling=profiling)
    if error:
        return None, error
    defaults = default_prompts(config["method"])
    prompts = {key: (config["prompts"][key] if key in fields["prompts"] else defaults[key])
               for key in PROMPT_FIELDS}
    controller = {key: (config["controller"][key] if key in fields["controller"] else DEFAULT_CONTROLLER[key])
                  for key in CONTROLLER_FIELDS}
    if not controller["profile_after_correct"]:
        controller["profile_min_remaining_model_calls"] = DEFAULT_CONTROLLER["profile_min_remaining_model_calls"]
    return {"schema_version": config["schema_version"], "method": config["method"],
            "prompts": prompts, "controller": controller}, None


def effective_sha256(config, *, profiling=True):
    """Return (hash of effective_behavior, None) or (None, reason)."""
    value, error = effective_behavior(config, profiling=profiling)
    if error:
        return None, error
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest(), None


def editable_surface(method=None, *, profiling=True):
    """Machine-readable description of what an outer optimizer may change.

    With ``method``, only the fields that method reads are listed (see
    ACTIVE_FIELDS); without it, every configurable field is listed.
    """
    prompt_names, controller_names = list(PROMPT_FIELDS), list(CONTROLLER_FIELDS)
    if method is not None:
        fields, error = active_fields(method, profiling=profiling)
        if error:
            raise ValueError(error)
        prompt_names, controller_names = fields["prompts"], fields["controller"]
    surface = {"prompts": {field: {"type": "string", "min_length": PROMPT_FIELDS[field][0],
                                   "max_length": PROMPT_FIELDS[field][1]} for field in prompt_names},
               "controller": {field: ({"type": "boolean"} if CONTROLLER_FIELDS[field][0] == "bool" else
                                      {"type": "integer", "minimum": CONTROLLER_FIELDS[field][1],
                                       "maximum": CONTROLLER_FIELDS[field][2]})
                              for field in controller_names},
               "max_total_prompt_characters": MAX_PROMPT_CHARACTERS}
    if method is not None:
        surface["method"] = method
        surface["note"] = "Fields not listed are not read by this method; edits to them are rejected."
    return surface
