"""Outcome categories, disagreements, adjudication sheet and ranking sensitivity.

Nothing here treats the repaired evaluator as ground truth. A disagreement's cause category
describes *why the two revisions differ*; whether the candidate is semantically correct is the
adjudication sheet's separate ``semantic_verdict`` field, which starts as ``unadjudicated``.
The automatic suggestion comes only from the evaluator-independent float64 recomputation.

Helpers return ``(result, None)`` on success and ``(None, "error message")`` on failure.
"""
from __future__ import annotations

import csv
import io
import random
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Disagreement cause taxonomy (docs/tritongym2-reliability-study.md).
CAUSES = (
    "wrong_shape_broadcast", "nonfinite", "non_tensor_output", "missing_mutation", "shared_input_aliasing",
    "candidate_input_mutation", "dtype_complex_cast", "integer_precision_above_2_53", "integer_exactness",
    "tolerance_only", "large_error_not_reproduced", "large_error", "nondeterministic_reference",
    "crash_timeout", "evaluator_error", "other",
)
# Absolute tolerance shared by the pinned legacy/pr6/repaired verifiers (``tools.TOLERANCE``).
LEGACY_TOLERANCE = 1e-2
# A rejection counts as a tolerance-boundary case only when its error is within this factor of
# the tolerance; larger errors are a different kind of disagreement.
NEAR_TOLERANCE_FACTOR = 10.0
_MAX_ABS = re.compile(r"max_abs=([^)\s]+)")
UNADJUDICATED = "unadjudicated"
VERDICT_FIELDS = ("semantic_verdict", "adjudicator", "adjudication_notes")
_REFERENCE_NOTES = {"reference failure", "reference runtime failure", "reference missing", "spec invalid"}


def outcome_category(row: Optional[dict]) -> str:
    """Category of one revision's outcome, read from that revision's own verdict message."""
    if not row:
        return "missing"
    outcome = row.get("outcome")
    if outcome in ("timeout", "process_crash", "evaluator_error"):
        return outcome
    message = row.get("verifier_message") or ""
    if outcome == "accepted" and message == "":
        return "accepted"
    notes = row.get("notes") or ""
    if notes in _REFERENCE_NOTES:
        return "evaluator_error"
    if message.startswith("compile failed"):
        return "compile_error"
    if message.startswith("runtime error"):
        if notes == "metric aggregation failure":
            return "output_count"
        if notes == "correctness failure":
            return "comparison_error"
        if "missing" in message or "expected a" in message:
            return "compile_error"
        return "runtime_error"
    if message.startswith("output mismatch"):
        if "shape" in message:
            return "wrong_shape"
        if "NaN or infinity" in message:
            return "nonfinite"
        if "exact equality" in message or "negative integers" in message:
            return "integer_exactness"
        if "expected a tensor" in message:
            return "non_tensor_output"
        return "dtype_category"
    if message.startswith("tolerance exceeded"):
        return "tolerance"
    if message.startswith("exception") or message == "no metrics returned":
        # "no metrics returned": evaluate_code() produced no metrics dict (evaluator-side state).
        return "evaluator_error"
    return "other"


def rejecting_max_abs(row: Optional[dict]) -> Optional[float]:
    """The ``max_abs`` a revision quoted in its ``tolerance exceeded`` message, if any."""
    match = _MAX_ABS.search((row or {}).get("verifier_message") or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _extra_candidate_mutations(independent: Optional[dict]) -> List[int]:
    """Arguments the candidate mutates although the reference leaves them untouched."""
    if not independent or independent.get("candidate_mutated_args") is None:
        return []
    return sorted(set(independent["candidate_mutated_args"]) - set(independent.get("reference_mutated_args") or []))


def _unreproduced_mutations(independent: Optional[dict]) -> List[int]:
    """Reference-mutated arguments whose post-state the candidate does not reproduce."""
    return [c.get("arg") for c in (independent or {}).get("mutation_checks") or []
            if c.get("matches_reference_post_state") is False]


def accepted(row: Optional[dict]) -> Optional[bool]:
    if not row:
        return None
    return outcome_category(row) == "accepted"


def disagreement_cause(row_a: dict, row_b: dict, independent: Optional[dict] = None) -> Tuple[str, str]:
    """Explain why two revisions decided differently. Returns ``(cause, basis)``."""
    acc_a, acc_b = accepted(row_a), accepted(row_b)
    if acc_a == acc_b:
        return "", ""
    rejecting = row_b if acc_a else row_a
    rejecting_is_newer = bool(acc_a)  # callers order pairs (older, newer)
    cat = outcome_category(rejecting)
    basis = "rejecting_revision_message"
    if cat in ("timeout", "process_crash", "runtime_error", "compile_error"):
        return "crash_timeout", basis
    if cat in ("evaluator_error", "missing", "other"):
        return "evaluator_error", basis
    if cat in ("wrong_shape", "output_count"):
        return "wrong_shape_broadcast", basis
    if cat == "nonfinite":
        return "nonfinite", basis
    if cat == "non_tensor_output":
        return "non_tensor_output", basis
    if cat in ("dtype_category", "comparison_error"):
        return "dtype_complex_cast", basis
    ind = independent if independent and independent.get("status") in ("ok", "candidate_error") else None
    if cat == "integer_exactness":
        if ind:
            biggest = max((o.get("ref_max_abs_value") or 0 for o in ind.get("outputs") or []), default=0)
            if biggest > 2 ** 53:
                return "integer_precision_above_2_53", "independent_recomputation"
        return "integer_exactness", basis
    if cat == "tolerance":
        if ind and max((o.get("ref_max_abs_value") or 0 for o in ind.get("outputs") or []), default=0) > 2 ** 53:
            return "integer_precision_above_2_53", "independent_recomputation"
        if ind and any("complex" in str(o.get("ref_dtype", "")) for o in ind.get("outputs") or []):
            return "dtype_complex_cast", "independent_recomputation"
        tolerance = (independent or {}).get("tolerance_abs") or LEGACY_TOLERANCE
        max_abs = rejecting_max_abs(rejecting)
        near_tolerance = max_abs is None or max_abs <= NEAR_TOLERANCE_FACTOR * tolerance
        if not ind:
            if near_tolerance:
                return "tolerance_only", "messages_only_independent_check_not_run"
            return "large_error", "messages_only_independent_check_not_run"
        if not independent.get("reference_repeatable", True) or independent.get("reference_consumes_global_rng"):
            return "nondeterministic_reference", "independent_recomputation"
        if independent.get("reference_mutated_args"):
            # Missing: an argument the reference updates is left untouched by the candidate.
            untouched = set(independent["reference_mutated_args"]) - set(independent.get("candidate_mutated_args") or [])
            if rejecting_is_newer and untouched:
                return "missing_mutation", "independent_recomputation"
            return "shared_input_aliasing", "independent_recomputation"
        if _extra_candidate_mutations(independent):
            # The candidate changes inputs the reference leaves alone; a revision that reuses inputs
            # across calls (legacy timing loop) then scores a different computation.
            return "candidate_input_mutation", "independent_recomputation"
        if near_tolerance:
            return "tolerance_only", "independent_recomputation"
        if not independent.get("problems"):
            return "large_error_not_reproduced", "independent_recomputation"
        return "large_error", "independent_recomputation"
    return "other", basis


def auto_suggestion(independent: Optional[dict]) -> str:
    """Suggestion from the float64 recomputation only. Never a verdict."""
    if not independent:
        return "independent_check_not_run"
    status = independent.get("status")
    if status == "candidate_error":
        return "candidate_failed_in_independent_run"
    if status != "ok":
        return f"independent_check_{status or 'error'}"
    if not independent.get("reference_repeatable", True):
        return "manual_review_reference_nondeterministic"
    if independent.get("reference_consumes_global_rng"):
        return "manual_review_reference_draws_global_rng"
    problems = independent.get("problems") or []
    if not problems:
        # Returned values agree with float64, but input state is part of the task semantics too.
        if _unreproduced_mutations(independent):
            return "manual_review_reference_mutation_not_reproduced"
        if _extra_candidate_mutations(independent):
            return "manual_review_candidate_mutates_inputs_reference_does_not"
        return "consistent_with_float64_reference"
    outputs = independent.get("outputs") or []
    if problems == ["category"] and all(o.get("values_equal_ignoring_dtype", False) for o in outputs if o.get("problem")):
        return "manual_review_values_match_but_dtype_category_differs"
    return "inconsistent_with_float64_reference:" + ",".join(problems)


def pairwise(rows_a: Dict[str, dict], rows_b: Dict[str, dict], candidates: Sequence[dict],
             independent: Dict[str, dict]) -> dict:
    """Agreement table and disagreement list for an ordered (older, newer) revision pair."""
    table = {"both_accept": 0, "both_reject": 0, "older_accepts_only": 0, "newer_accepts_only": 0, "unscored": 0}
    by_cause: Dict[str, Dict[str, int]] = {}
    items = []
    for cand in candidates:
        cid = cand["candidate_id"]
        a, b = rows_a.get(cid), rows_b.get(cid)
        if a is None or b is None:
            table["unscored"] += 1
            continue
        acc_a, acc_b = accepted(a), accepted(b)
        if acc_a and acc_b:
            table["both_accept"] += 1
            continue
        if not acc_a and not acc_b:
            table["both_reject"] += 1
            continue
        direction = "older_accepts_only" if acc_a else "newer_accepts_only"
        table[direction] += 1
        cause, basis = disagreement_cause(a, b, independent.get(cid))
        by_cause.setdefault(cause, {}).setdefault(direction, 0)
        by_cause[cause][direction] += 1
        items.append({"candidate_id": cid, "provenance": cand["provenance"], "direction": direction,
                      "cause": cause, "cause_basis": basis})
    return {"table": table, "by_cause": dict(sorted(by_cause.items())), "disagreements": items}


def category_counts(rows: Dict[str, dict], candidates: Sequence[dict]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for cand in candidates:
        cat = outcome_category(rows.get(cand["candidate_id"]))
        bucket = out.setdefault(cand["provenance"], {})
        bucket[cat] = bucket.get(cat, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def adjudication_sheet(candidates: Sequence[dict], revision_rows: Dict[str, Dict[str, dict]],
                       pairs: Dict[str, dict], independent: Dict[str, dict],
                       previous: Optional[Iterable[dict]] = None) -> List[dict]:
    """One row per candidate in any pairwise disagreement. Human verdict fields are preserved."""
    keep = {row["candidate_id"]: row for row in previous or [] if row.get("candidate_id")}
    involved: Dict[str, Dict[str, str]] = {}
    for pair_name, pair in pairs.items():
        for item in pair["disagreements"]:
            involved.setdefault(item["candidate_id"], {})[pair_name] = f"{item['cause']} ({item['direction']})"
    by_id = {c["candidate_id"]: c for c in candidates}
    sheet = []
    for cid in sorted(involved):
        cand = by_id[cid]
        ind = independent.get(cid)
        row = {
            "candidate_id": cid, "provenance": cand["provenance"], "task": cand["task"],
            "labels": cand.get("labels", {}), "source_sha256": cand["source_sha256"],
            "source_path": cand["source_path"], "semantics_reference": cand["semantics_reference"],
            "construction": cand.get("construction"),
            "decisions": {label: {"accepted": accepted(rows.get(cid)), "category": outcome_category(rows.get(cid)),
                                  "message": (rows.get(cid) or {}).get("verifier_message", (rows.get(cid) or {}).get("reason", ""))}
                          for label, rows in revision_rows.items()},
            "pairwise_causes": involved[cid],
            "independent_check": None if not ind else {
                k: ind.get(k) for k in ("status", "reason", "problems", "outputs", "reference_repeatable",
                                        "reference_consumes_global_rng",
                                        "reference_mutated_args", "candidate_mutated_args", "mutation_checks",
                                        "float64_reference", "reference_rounding_max_abs", "tolerance_abs")},
            "auto_suggestion": auto_suggestion(ind),
            "semantic_verdict": UNADJUDICATED, "adjudicator": "", "adjudication_notes": "",
        }
        if cid in keep and keep[cid].get("source_sha256") == cand["source_sha256"]:
            for field in VERDICT_FIELDS:
                if keep[cid].get(field) not in (None, ""):
                    row[field] = keep[cid][field]
        sheet.append(row)
    return sheet


def sheet_csv(sheet: Sequence[dict], revision_labels: Sequence[str]) -> str:
    buf = io.StringIO()
    fields = (["candidate_id", "provenance", "task", "model", "method", "source_sha256"]
              + [f"{label}_accepted" for label in revision_labels] + [f"{label}_category" for label in revision_labels]
              + ["pairwise_causes", "auto_suggestion", "semantic_verdict", "adjudicator", "adjudication_notes"])
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in sheet:
        out = {"candidate_id": row["candidate_id"], "provenance": row["provenance"], "task": row["task"],
               "model": row["labels"].get("model", ""), "method": row["labels"].get("method", ""),
               "source_sha256": row["source_sha256"],
               "pairwise_causes": "; ".join(f"{k}: {v}" for k, v in sorted(row["pairwise_causes"].items())),
               "auto_suggestion": row["auto_suggestion"], "semantic_verdict": row["semantic_verdict"],
               "adjudicator": row["adjudicator"], "adjudication_notes": row["adjudication_notes"]}
        for label in revision_labels:
            dec = row["decisions"].get(label, {})
            out[f"{label}_accepted"] = dec.get("accepted")
            out[f"{label}_category"] = dec.get("category")
        writer.writerow(out)
    return buf.getvalue()


# ---------------------------------------------------------------- ranking sensitivity

def average_ranks(scores: Dict[str, float]) -> Dict[str, float]:
    """Rank 1 = highest score; tied systems share the average of their positions."""
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: Dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        for k in range(i, j + 1):
            ranks[ordered[k][0]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def kendall_tau_b(x: Dict[str, float], y: Dict[str, float]) -> Tuple[Optional[dict], Optional[str]]:
    """Kendall's tau-b between two score maps over the same systems, with pair counts."""
    keys = sorted(set(x) & set(y))
    if len(keys) < 2:
        return None, "need at least two systems scored under both revisions"
    concordant = discordant = ties_x = ties_y = ties_both = 0
    flips = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            dx, dy = x[a] - x[b], y[a] - y[b]
            if dx == 0 and dy == 0:
                ties_both += 1
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
                flips.append([a, b])
    n0 = len(keys) * (len(keys) - 1) / 2
    n1 = ties_x + ties_both  # pairs tied in x
    n2 = ties_y + ties_both  # pairs tied in y
    denom = ((n0 - n1) * (n0 - n2)) ** 0.5
    tau = (concordant - discordant) / denom if denom > 0 else None
    return {"tau_b": tau, "systems": len(keys), "pairs": int(n0), "concordant": concordant, "discordant": discordant,
            "tied_only_in_first": ties_x, "tied_only_in_second": ties_y, "tied_in_both": ties_both,
            "order_flips": flips}, None


def _unit(cand: dict) -> str:
    """One submitting configuration: every label, so model|method pairs are never merged."""
    return "|".join(f"{k}={v}" for k, v in sorted((cand.get("labels") or {}).items()))


def _accept_counts(candidates: Sequence[dict], rows: Dict[str, dict], system_key):
    """``{system: {task: accepted units}}`` and ``{system: set(units)}``."""
    counts: Dict[str, Dict[str, int]] = {}
    units: Dict[str, set] = {}
    seen = set()
    for cand in candidates:
        system, unit = system_key(cand), _unit(cand)
        if (unit, cand["task"]) in seen:
            continue  # one candidate per unit and task
        seen.add((unit, cand["task"]))
        units.setdefault(system, set()).add(unit)
        bucket = counts.setdefault(system, {})
        bucket[cand["task"]] = bucket.get(cand["task"], 0) + int(bool(accepted(rows.get(cand["candidate_id"]))))
    return counts, units


def system_scores(candidates: Sequence[dict], rows: Dict[str, dict], tasks: Sequence[str],
                  system_key) -> Dict[str, dict]:
    """Acceptance per system over a fixed task universe.

    A system groups one or more units (labelled configurations, e.g. every model using one
    method). Its rate is accepted (unit, task) pairs over units x tasks, so a missing candidate
    counts as a failure, as in ``summarize_results.py``.
    """
    counts, units = _accept_counts(candidates, rows, system_key)
    submitted: Dict[str, int] = {}
    for cand in candidates:
        submitted[system_key(cand)] = submitted.get(system_key(cand), 0) + 1
    out = {}
    for system in sorted(counts):
        accepted_n = sum(counts[system].get(t, 0) for t in tasks)
        slots = len(units[system]) * len(tasks)
        out[system] = {"accepted": accepted_n, "units": len(units[system]), "tasks": len(tasks),
                       "slots": slots, "submitted": submitted[system],
                       "rate": accepted_n / slots if slots else 0.0}
    return out


def ranking_sensitivity(candidates: Sequence[dict], rows_a: Dict[str, dict], rows_b: Dict[str, dict],
                        system_key, bootstrap: int = 0, seed: int = 0) -> Tuple[Optional[dict], Optional[str]]:
    """Rank systems by acceptance rate under two revisions and compare the orders."""
    usable = [c for c in candidates if c["candidate_id"] in rows_a and c["candidate_id"] in rows_b]
    tasks = sorted({c["task"] for c in usable})
    if not tasks:
        return None, "no candidates scored under both revisions"
    sa = system_scores(usable, rows_a, tasks, system_key)
    sb = system_scores(usable, rows_b, tasks, system_key)
    ra = average_ranks({k: v["rate"] for k, v in sa.items()})
    rb = average_ranks({k: v["rate"] for k, v in sb.items()})
    tau, err = kendall_tau_b({k: v["rate"] for k, v in sa.items()}, {k: v["rate"] for k, v in sb.items()})
    if err:
        return None, err
    systems = {k: {"older": sa[k], "newer": sb[k], "rank_older": ra[k], "rank_newer": rb[k],
                   "rank_change": ra[k] - rb[k]} for k in sorted(sa)}
    result = {"task_universe": len(tasks), "systems": systems, "kendall": tau,
              "max_abs_rank_change": max(abs(v["rank_change"]) for v in systems.values())}
    if bootstrap > 0:
        rng = random.Random(seed)
        lookups = [_accept_counts(usable, rows, system_key)[0] for rows in (rows_a, rows_b)]

        def rates(lookup, sample):
            return {system: sum(lookup[system].get(t, 0) for t in sample) / (sa[system]["units"] * len(sample))
                    for system in sa}

        taus = []
        for _ in range(bootstrap):
            sample = [rng.choice(tasks) for _ in tasks]
            t, _ = kendall_tau_b(rates(lookups[0], sample), rates(lookups[1], sample))
            if t and t["tau_b"] is not None:
                taus.append(t["tau_b"])
        taus.sort()
        if taus:
            result["bootstrap"] = {"resamples": bootstrap, "seed": seed, "unit": "task", "valid": len(taus),
                                   "tau_b_p2_5": taus[int(0.025 * (len(taus) - 1))],
                                   "tau_b_p97_5": taus[int(0.975 * (len(taus) - 1))]}
    return result, None
