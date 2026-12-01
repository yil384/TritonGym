"""Assemble the reliability report, adjudication sheet and short summary from saved results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import analysis
from .corpus import NATURAL, PROBE, UNRECORDED_MODEL
from .study import latest_by_candidate, read_jsonl, results_path


def load_revision_rows(out_dir: Path, manifest: dict, revisions: Dict[str, dict], device: str,
                       triton_interpret: Optional[bool] = None) -> Dict[str, Dict[str, dict]]:
    sources = {c["candidate_id"]: c["source_sha256"] for c in manifest["candidates"]}
    return {label: latest_by_candidate(read_jsonl(results_path(out_dir, label, device)), rev["commit"], sources,
                                       triton_interpret=triton_interpret)
            for label, rev in revisions.items()}


def load_independent(out_dir: Path, manifest: dict, device: str,
                     triton_interpret: Optional[bool] = None) -> Dict[str, dict]:
    sources = {c["candidate_id"]: c["source_sha256"] for c in manifest["candidates"]}
    return latest_by_candidate(read_jsonl(results_path(out_dir, "independent", device)), None, sources, "independent",
                               triton_interpret=triton_interpret)


def default_pairs(labels: Sequence[str]) -> List[Tuple[str, str]]:
    pairs = [(labels[i], labels[i + 1]) for i in range(len(labels) - 1)]
    if len(labels) > 2:
        pairs.append((labels[0], labels[-1]))
    return pairs


def disagreement_ids(manifest: dict, rows: Dict[str, Dict[str, dict]], pairs: Sequence[Tuple[str, str]]) -> set:
    ids = set()
    for older, newer in pairs:
        for cand in manifest["candidates"]:
            a, b = rows[older].get(cand["candidate_id"]), rows[newer].get(cand["candidate_id"])
            if a and b and analysis.accepted(a) != analysis.accepted(b):
                ids.add(cand["candidate_id"])
    return ids


def natural_rankings(natural: Sequence[dict], rows: Dict[str, Dict[str, dict]],
                     pairs: Sequence[Tuple[str, str]], bootstrap: int = 0) -> dict:
    """Ranking sensitivity per natural corpus and revision pair for model|method, method and model.

    Candidates without a recorded model (``generated_code/<method>/`` files) count for the method
    ranking only: an "unrecorded" bucket is not a model and is never ranked as one.
    """
    rankings = {}
    primary = pairs[-1] if pairs else None
    for corpus in sorted({c["labels"].get("corpus", "") for c in natural}):
        subset = [c for c in natural if c["labels"].get("corpus", "") == corpus]
        labelled = [c for c in subset if c["labels"].get("model") != UNRECORDED_MODEL]
        excluded = len(subset) - len(labelled)
        corpus_rank = {}
        for older, newer in pairs:
            per_key = {}
            for key_name, key, cands in (
                    ("model_method", lambda c: f"{c['labels']['model']}|{c['labels']['method']}", labelled),
                    ("method", lambda c: c["labels"]["method"], subset),
                    ("model", lambda c: c["labels"]["model"], labelled)):
                result, err = analysis.ranking_sensitivity(cands, rows[older], rows[newer], key,
                                                           bootstrap=bootstrap if (older, newer) == primary else 0)
                per_key[key_name] = result if result else {"error": err}
                per_key[key_name]["excluded_unrecorded_model_candidates"] = 0 if key_name == "method" else excluded
            corpus_rank[f"{older}->{newer}"] = per_key
        rankings[corpus] = corpus_rank
    return rankings


def _environment(rows: Dict[str, dict]) -> dict:
    envs = sorted({json.dumps(r.get("environment"), sort_keys=True) for r in rows.values() if r.get("environment")})
    return {"distinct_environments": [json.loads(e) for e in envs]}


def build_report(out_dir: Path, manifest: dict, revisions: Dict[str, dict], device: str,
                 pairs: Sequence[Tuple[str, str]], bootstrap: int = 0,
                 triton_interpret: Optional[bool] = None) -> Tuple[Optional[dict], Optional[str]]:
    rows = load_revision_rows(out_dir, manifest, revisions, device, triton_interpret)
    independent = load_independent(out_dir, manifest, device, triton_interpret)
    candidates = manifest["candidates"]
    by_prov = {prov: [c for c in candidates if c["provenance"] == prov] for prov in (PROBE, NATURAL)}
    pair_results = {}
    for older, newer in pairs:
        if older not in rows or newer not in rows:
            return None, f"pair {older}:{newer} names a revision that was not scored"
        name = f"{older}->{newer}"
        pair_results[name] = {prov: analysis.pairwise(rows[older], rows[newer], cands, independent)
                              for prov, cands in by_prov.items() if cands}
    flat_pairs = {name: {"disagreements": [d for prov in v.values() for d in prov["disagreements"]]}
                  for name, v in pair_results.items()}
    previous = []
    sheet_path = out_dir / "adjudication.json"
    if sheet_path.is_file():
        try:
            previous = json.loads(sheet_path.read_text()).get("rows", [])
        except (OSError, json.JSONDecodeError):
            previous = []
    sheet = analysis.adjudication_sheet(candidates, rows, flat_pairs, independent, previous)

    probes = []
    for cand in by_prov[PROBE]:
        cid = cand["candidate_id"]
        probes.append({"candidate_id": cid, "task": cand["task"], "constructed_as": cand.get("construction", {}),
                       "decisions": {label: analysis.outcome_category(r.get(cid)) for label, r in rows.items()}})

    rankings = natural_rankings(by_prov[NATURAL], rows, pairs, bootstrap)

    scored = {label: {"scored": len(r), "of": len(candidates)} for label, r in rows.items()}
    report = {
        "schema_version": 1,
        "device": device,
        "execution": _execution(rows, independent, triton_interpret),
        "corpus_sha256": manifest["corpus_sha256"],
        "spec_file_sha256": manifest["spec_file"]["sha256"],
        "revisions": {label: {k: rev[k] for k in ("commit", "evaluator_files_sha256") if k in rev}
                      for label, rev in revisions.items()},
        "manifest_counts": manifest["counts"],
        "manifest_exclusions": manifest["exclusions"],
        "scored": scored,
        "independent_checks": len(independent),
        "environment": {label: _environment(r) for label, r in rows.items()},
        "outcome_categories": {label: analysis.category_counts(r, candidates) for label, r in rows.items()},
        "pairwise": {name: {prov: {k: v[k] for k in ("table", "by_cause")} for prov, v in res.items()}
                     for name, res in pair_results.items()},
        "probe_outcomes": probes,
        "ranking_sensitivity": rankings,
        "adjudication": {"rows": len(sheet),
                         "unadjudicated": sum(1 for r in sheet if r["semantic_verdict"] == analysis.UNADJUDICATED),
                         "auto_suggestions": _count(r["auto_suggestion"] for r in sheet)},
        "interpretation_limits": [
            "Constructed probes measure evaluator behaviour on known failure shapes; they are not a prevalence estimate.",
            "Natural-candidate results depend on the device protocol recorded under 'environment'. CPU runs use "
            "float32 inputs (CUDA runs use float16) and Triton's interpreter when enabled; they are not GPU results.",
            "Cause categories explain why revisions differ. Semantic correctness is the adjudication sheet's "
            "separate verdict field; the repaired evaluator is not treated as ground truth.",
        ],
    }
    sheet_doc = {"corpus_sha256": manifest["corpus_sha256"], "device": device,
                 "verdict_values": ["unadjudicated", "semantically_correct", "semantically_incorrect", "contract_ambiguous"],
                 "rows": sheet}
    (out_dir / "adjudication.json").write_text(json.dumps(sheet_doc, indent=1, sort_keys=True) + "\n")
    (out_dir / "adjudication.csv").write_text(analysis.sheet_csv(sheet, list(revisions)))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(summary_markdown(report))
    usage = {label: {"wall_seconds_sum": round(sum(r.get("wall_seconds") or 0 for r in rws.values()), 1),
                     "timeouts": sum(1 for r in rws.values() if r.get("outcome") == "timeout")}
             for label, rws in rows.items()}
    usage["independent"] = {"wall_seconds_sum": round(sum(r.get("wall_seconds") or 0 for r in independent.values()), 1)}
    (out_dir / "usage.json").write_text(json.dumps(usage, indent=1, sort_keys=True) + "\n")
    return report, None


def _execution(rows: Dict[str, Dict[str, dict]], independent: Dict[str, dict],
               triton_interpret: Optional[bool]) -> dict:
    """The execution settings of the records that entered this report."""
    every = [r for rws in rows.values() for r in rws.values()] + list(independent.values())
    return {"triton_interpret_filter": triton_interpret,
            "triton_interpret_values": sorted({bool(r.get("triton_interpret")) for r in every}),
            "timeout_seconds_values": sorted({r.get("timeout_seconds") for r in every
                                              if r.get("timeout_seconds") is not None})}


def _count(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def summary_markdown(report: dict) -> str:
    lines = [f"# Reliability study summary ({report['device']})", "",
             f"Corpus `{report['corpus_sha256'][:16]}`; candidates by provenance: "
             f"{report['manifest_counts']['by_provenance']}.", "",
             "| Revision | Commit | Scored |", "| --- | --- | ---: |"]
    for label, rev in report["revisions"].items():
        lines.append(f"| {label} | `{rev['commit'][:12]}` | {report['scored'][label]['scored']} |")
    for name, by_prov in report["pairwise"].items():
        lines += ["", f"## {name}", "", "| Provenance | both accept | both reject | older only | newer only | unscored |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for prov, res in by_prov.items():
            t = res["table"]
            lines.append(f"| {prov} | {t['both_accept']} | {t['both_reject']} | {t['older_accepts_only']} | "
                         f"{t['newer_accepts_only']} | {t['unscored']} |")
        for prov, res in by_prov.items():
            if res["by_cause"]:
                lines.append(f"\n{prov} causes: " + ", ".join(
                    f"{cause} {sum(d.values())}" for cause, d in res["by_cause"].items()))
    for corpus, per_pair in report["ranking_sensitivity"].items():
        for name, per_key in per_pair.items():
            k = per_key.get("model_method", {})
            if "kendall" in k:
                lines.append(f"\nRanking `{corpus}` {name} (model|method, {k['task_universe']} tasks): "
                             f"Kendall tau-b {k['kendall']['tau_b']}, {k['kendall']['discordant']} order flips, "
                             f"max |rank change| {k['max_abs_rank_change']}.")
    lines += ["", "Limits:"] + [f"- {x}" for x in report["interpretation_limits"]]
    return "\n".join(lines) + "\n"
