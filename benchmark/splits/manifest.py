"""Family split manifest: build, validate, and refuse leaking schedules.

The hand-reviewed taxonomy (``benchmark/splits/taxonomy-v1.json``) groups the
task-pack families and all legacy operators into overlap clusters and records
semantic-overlap links. ``build_manifest`` applies the recorded deterministic
rule to assign each cluster (never an individual task or variant) to
``development``, ``selection_validation``, or ``final_heldout`` and pins the
hash of every member task definition. ``validate_manifest`` re-derives the
manifest from the current repository files and checks the split invariants.

``check_task_ids`` and ``check_plan`` are the integration points for the
planner and the policy optimizer: they refuse any development/selection use of
a final-split task and any split label that disagrees with the manifest. They
read plans; they never modify the planner, the packs, or the evaluator.

Helpers return ``(result, None)`` on success and ``(None, "message")`` on failure.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark.taskpacks import core

REPO_ROOT = core.REPO_ROOT
TAXONOMY = REPO_ROOT / "benchmark/splits/taxonomy-v1.json"
MANIFEST = REPO_ROOT / "benchmark/splits/proposal-v1.json"
SPLITS = ("development", "selection_validation", "final_heldout")
STATUSES = ("proposed_not_frozen", "frozen")
LINK_KINDS = ("shared_core", "shared_minor")
# Dominant computation of a cluster. One criterion decides both merges and
# blocking links: every purely pointwise kernel is a variant of the single
# pointwise cluster, and two clusters with the same non-pointwise class must be
# linked shared_core (never shared_minor).
COMPUTATION_CLASSES = ("pointwise", "in_tile_reduction", "tiled_contraction",
                       "index_addressed_movement", "prefix_scan_recurrence", "counter_rng")
JOB_FINGERPRINT_KEYS = ("task_definition_sha256", "reference_sha256")
PURPOSES = {
    "development": ("development",),
    "selection": ("selection_validation",),
    "development_and_selection": ("development", "selection_validation"),
    "final_evaluation": ("final_heldout",),
}


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode())


def _reject_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate JSON keys: {duplicates}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def load_json(path: str | Path):
    """Read strict JSON (no duplicate keys, no NaN)."""
    try:
        raw = Path(path).read_bytes()
        value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys,
                           parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        return None, f"{path}: {exc}"
    return value, None


def manifest_text(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def rank_key(seed: str, cluster_ids) -> str:
    return _sha256_bytes(f"{seed}:{'+'.join(sorted(cluster_ids))}".encode())


def assign_splits(cluster_ids, links, *, development, seed, pack_task_counts, legacy_counts):
    """Apply split-rule-v1. Returns ({cluster: {"split", "rule_step"}}, None)."""
    cluster_ids = list(cluster_ids)
    known = set(cluster_ids)
    if not set(development) <= known:
        return None, f"unknown development clusters: {sorted(set(development) - known)}"
    core_neighbors = {cid: set() for cid in cluster_ids}
    for link in links:
        a, b = link["clusters"]
        if a not in known or b not in known:
            return None, f"link names an unknown cluster: {link['clusters']}"
        if link["kind"] == "shared_core":
            core_neighbors[a].add(b)
            core_neighbors[b].add(a)
    result = {cid: {"split": "development", "rule_step": "1_starting_task"}
              for cid in cluster_ids if cid in set(development)}
    for cid in cluster_ids:
        if cid not in result and core_neighbors[cid] & set(development):
            result[cid] = {"split": "selection_validation",
                           "rule_step": "2_shared_core_with_development"}
    remaining = [cid for cid in cluster_ids if cid not in result]
    components, seen = [], set()
    for cid in remaining:
        if cid in seen:
            continue
        stack, component = [cid], set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            stack.extend(n for n in core_neighbors[node] if n in remaining and n not in component)
        seen |= component
        components.append(sorted(component))

    def total(metric, split):
        return sum(metric[cid] for cid, row in result.items() if row["split"] == split)

    ordered = sorted(components, key=lambda comp: rank_key(seed, comp))
    for phase, metric, keep in (("4a_balanced_pack_tasks", pack_task_counts, True),
                                ("4b_balanced_legacy_operators", legacy_counts, False)):
        for component in ordered:
            has_pack = any(pack_task_counts[cid] for cid in component)
            if has_pack != keep:
                continue
            selection = total(metric, "selection_validation")
            final = total(metric, "final_heldout")
            split = "selection_validation" if selection < final else "final_heldout"
            for cid in component:
                result[cid] = {"split": split, "rule_step": phase}
    return result, None


def computation_class_problems(classes, links, development):
    """Apply the one overlap criterion. ``classes`` maps cluster id -> class.

    - At most one cluster is ``pointwise``: a pointwise-only kernel (an
      optimizer update, a rotation, an activation) is a variant of that cluster,
      never a separately held-out family.
    - A link between two clusters of the same class must be ``shared_core``.
    - A cluster sharing its class with a development cluster must have a
      ``shared_core`` link to one such cluster, so it cannot reach final_heldout.
    """
    problems = []
    pointwise = sorted(cid for cid, cls in classes.items() if cls == "pointwise")
    if len(pointwise) > 1:
        problems.append(f"more than one pointwise cluster {pointwise}: merge pointwise-only "
                        "kernels into one cluster")
    core = {cid: set() for cid in classes}
    for link in links:
        a, b = link["clusters"]
        if a not in classes or b not in classes:
            continue
        if link["kind"] == "shared_core":
            core[a].add(b)
            core[b].add(a)
        elif classes[a] == classes[b]:
            problems.append(f"link {a}/{b} joins two {classes[a]} clusters but is "
                            f"{link['kind']}, not shared_core")
    for cid, cls in sorted(classes.items()):
        if cid in development:
            continue
        same = {d for d in development if classes.get(d) == cls}
        if same and not core[cid] & same:
            problems.append(f"{cid} shares class {cls} with development {sorted(same)} "
                            "but has no shared_core link to it")
    return problems


def _load_pack_entry(entry, root):
    path = Path(root) / entry["path"]
    try:
        raw = path.read_bytes()
        pack = core.load_pack(path)
    except (OSError, ValueError) as exc:
        return None, f"{entry['path']}: {exc}"
    if raw != path.read_bytes():
        return None, f"{entry['path']} changed while loading"
    return (raw, pack), None


def _task_hashes(task, root):
    """Same definitions as core.task_fingerprints, resolved against ``root``."""
    try:
        reference = (Path(root) / task["reference"]["path"]).read_bytes()
    except OSError as exc:
        return None, f"{task['id']}: {exc}"
    return {"task_definition_sha256": _canonical_sha256(task),
            "reference_sha256": _sha256_bytes(reference)}, None


def build_manifest(taxonomy_path: str | Path = TAXONOMY, root: str | Path = REPO_ROOT):
    """Derive the split manifest from the taxonomy and the current repository files."""
    root = Path(root)
    taxonomy_path = Path(taxonomy_path)
    try:
        taxonomy_raw = taxonomy_path.read_bytes()
    except OSError as exc:
        return None, f"{taxonomy_path}: {exc}"
    taxonomy, error = load_json(taxonomy_path)
    if error:
        return None, error
    problems = _check_taxonomy_shape(taxonomy)
    if problems:
        return None, "; ".join(problems)
    clusters = taxonomy["clusters"]
    cluster_of_family = {}
    for cluster in clusters:
        for family in cluster["pack_families"]:
            if family in cluster_of_family:
                return None, f"family {family} is in more than one cluster"
            cluster_of_family[family] = cluster["id"]

    packs_out, pack_tasks, packs_loaded = [], {}, {}
    for entry in taxonomy["packs"]:
        loaded, error = _load_pack_entry(entry, root)
        if error:
            return None, error
        raw, pack = loaded
        packs_loaded[entry["name"]] = pack
        packs_out.append({"name": entry["name"], "path": entry["path"],
                          "protocol_version": pack["protocol_version"],
                          "pack_sha256": _sha256_bytes(raw)})
        rows = {}
        for task in pack["tasks"]:
            family = task.get("family")
            if family not in cluster_of_family:
                return None, f"{entry['name']}/{task['id']}: family {family!r} is in no cluster"
            hashes, error = _task_hashes(task, root)
            if error:
                return None, error
            rows[task["id"]] = {"family": family, "cluster": cluster_of_family[family], **hashes}
        pack_tasks[entry["name"]] = rows

    source = taxonomy["family_source_pack"]
    if source not in pack_tasks:
        return None, f"family source pack {source!r} is not listed"
    source_families = {row["family"] for row in pack_tasks[source].values()}
    listed = set(cluster_of_family)
    if listed != source_families:
        return None, ("cluster families differ from the family source pack: missing "
                      f"{sorted(source_families - listed)}, extra {sorted(listed - source_families)}")

    legacy_out, legacy_ops = [], {}
    cluster_of_legacy = {}
    for cluster in clusters:
        for name in cluster["legacy_operators"]:
            if name in cluster_of_legacy:
                return None, f"legacy operator {name} is in more than one cluster"
            cluster_of_legacy[name] = cluster["id"]
    for dataset in taxonomy["legacy_datasets"]:
        path = root / dataset["path"]
        try:
            raw = path.read_bytes()
        except OSError as exc:
            return None, f"{dataset['path']}: {exc}"
        data, error = load_json(path)
        if error:
            return None, error
        legacy_out.append({"prefix": dataset["prefix"], "path": dataset["path"],
                           "operator_count": len(data), "dataset_sha256": _sha256_bytes(raw)})
        for name, definition in data.items():
            key = f"{dataset['prefix']}/{name}"
            if key not in cluster_of_legacy:
                return None, f"legacy operator {key} is in no cluster"
            legacy_ops[key] = {"cluster": cluster_of_legacy[key], "canonical_task": None,
                               "definition_sha256": _canonical_sha256(definition)}
    unknown = sorted(set(cluster_of_legacy) - set(legacy_ops))
    if unknown:
        return None, f"taxonomy lists legacy operators absent from the datasets: {unknown}"

    for pack_name, pack in packs_loaded.items():
        aliases = dict(pack.get("legacy_to_canonical_task", {}))
        for task in pack["tasks"]:
            for source_name in task.get("legacy_sources", []):
                if aliases.setdefault(source_name, task["id"]) != task["id"]:
                    return None, f"{pack_name}: {source_name} maps to two canonical tasks"
        for legacy, canonical in aliases.items():
            if legacy not in legacy_ops:
                return None, f"{pack_name}: alias {legacy} is not a legacy operator"
            if canonical not in pack_tasks[pack_name]:
                return None, f"{pack_name}: alias {legacy} names unknown task {canonical}"
            previous = legacy_ops[legacy]["canonical_task"]
            if previous not in (None, canonical):
                return None, f"{legacy} maps to {previous} and {canonical}"
            legacy_ops[legacy]["canonical_task"] = canonical

    canonical_tasks = {}
    for pack_name, rows in pack_tasks.items():
        for task_id, row in rows.items():
            if canonical_tasks.setdefault(task_id, row["family"]) != row["family"]:
                return None, f"task {task_id} has different families across packs"
    pack_task_counts = {c["id"]: 0 for c in clusters}
    for task_id, row in pack_tasks[source].items():
        pack_task_counts[row["cluster"]] += 1
    legacy_counts = {c["id"]: len(c["legacy_operators"]) for c in clusters}
    rule = taxonomy["rule"]
    for task_id in rule["starting_tasks"]:
        if task_id not in pack_tasks[source]:
            return None, f"starting task {task_id} is not in the family source pack"
    development = sorted({pack_tasks[source][t]["cluster"] for t in rule["starting_tasks"]})
    problems = computation_class_problems(
        {c["id"]: c["dominant_computation"] for c in clusters}, taxonomy["links"], development)
    if problems:
        return None, "; ".join(problems)
    assignment, error = assign_splits([c["id"] for c in clusters], taxonomy["links"],
                                      development=development, seed=rule["seed"],
                                      pack_task_counts=pack_task_counts,
                                      legacy_counts=legacy_counts)
    if error:
        return None, error

    for rows in pack_tasks.values():
        for row in rows.values():
            row["split"] = assignment[row["cluster"]]["split"]
    for row in legacy_ops.values():
        row["split"] = assignment[row["cluster"]]["split"]
    cluster_rows = []
    for cluster in clusters:
        cid = cluster["id"]
        cluster_rows.append({
            "id": cid, "title": cluster["title"], **assignment[cid],
            "dominant_computation": cluster["dominant_computation"],
            "rank_key": rank_key(rule["seed"], [cid]),
            "pack_families": sorted(cluster["pack_families"]),
            "pack_tasks": sorted(t for t, r in pack_tasks[source].items() if r["cluster"] == cid),
            "legacy_only": not cluster["pack_families"],
            "legacy_operator_count": legacy_counts[cid],
            "merge_rationale": cluster["merge_rationale"],
        })
    split_of = {cid: row["split"] for cid, row in assignment.items()}
    splits = {}
    for split in SPLITS:
        members = [row for row in cluster_rows if row["split"] == split]
        splits[split] = {
            "clusters": [row["id"] for row in members],
            "families": sorted(f for row in members for f in row["pack_families"]),
            "pack_tasks": sorted(t for row in members for t in row["pack_tasks"]),
            "legacy_only_clusters": [row["id"] for row in members if row["legacy_only"]],
            "legacy_operator_count": sum(row["legacy_operator_count"] for row in members),
        }
    links = []
    for link in taxonomy["links"]:
        a, b = link["clusters"]
        links.append({**link, "splits": [split_of[a], split_of[b]],
                      "cross_split": split_of[a] != split_of[b]})
    manifest = {
        "schema_version": 1,
        "manifest_kind": "tritongym.family-split-manifest.v1",
        "proposal_id": taxonomy["proposal_id"],
        "status": taxonomy["status"],
        "approval": taxonomy["approval"],
        "proposed_on": taxonomy["proposed_on"],
        "results_state_at_proposal": taxonomy["results_state_at_proposal"],
        "taxonomy": {"path": str(taxonomy_path.resolve().relative_to(root.resolve()))
                     if taxonomy_path.resolve().is_relative_to(root.resolve()) else str(taxonomy_path),
                     "version": taxonomy["taxonomy_version"],
                     "sha256": _sha256_bytes(taxonomy_raw)},
        "rule": rule,
        "link_kinds": taxonomy["link_kinds"],
        "computation_classes": taxonomy["computation_classes"],
        "split_definitions": taxonomy["split_definitions"],
        "required_admission_before_use": taxonomy["required_admission_before_use"],
        "required_admission_note": taxonomy["required_admission_note"],
        "scope_notes": taxonomy["scope_notes"],
        "family_source_pack": source,
        "packs": packs_out,
        "legacy_datasets": legacy_out,
        "splits": splits,
        "family_splits": {family: split_of[cid] for family, cid in sorted(cluster_of_family.items())},
        "clusters": cluster_rows,
        "links": links,
        "pack_tasks": pack_tasks,
        "legacy_operators": dict(sorted(legacy_ops.items())),
    }
    return manifest, None


def _check_taxonomy_shape(taxonomy):
    problems = []
    if not isinstance(taxonomy, dict) or taxonomy.get("schema_version") != 1:
        return ["unsupported taxonomy schema"]
    if taxonomy.get("status") not in STATUSES:
        problems.append(f"status must be one of {STATUSES}")
    if taxonomy.get("status") == "frozen":
        approval = taxonomy.get("approval") or {}
        if approval.get("approved") is not True or not approval.get("approved_on"):
            problems.append("a frozen manifest needs a recorded approval")
    for key in ("proposal_id", "taxonomy_version", "family_source_pack", "results_state_at_proposal"):
        if not isinstance(taxonomy.get(key), str) or not taxonomy[key]:
            problems.append(f"missing {key}")
    rule = taxonomy.get("rule")
    if (not isinstance(rule, dict) or not isinstance(rule.get("seed"), str) or not rule["seed"]
            or not isinstance(rule.get("starting_tasks"), list) or not rule["starting_tasks"]):
        problems.append("rule needs a seed and starting tasks")
    if (not isinstance(taxonomy.get("computation_classes"), dict)
            or sorted(taxonomy["computation_classes"]) != sorted(COMPUTATION_CLASSES)):
        problems.append(f"computation_classes must define exactly {COMPUTATION_CLASSES}")
    for key in ("packs", "legacy_datasets", "clusters", "links"):
        if not isinstance(taxonomy.get(key), list):
            problems.append(f"{key} must be a list")
    if problems:
        return problems
    ids = [c.get("id") for c in taxonomy["clusters"] if isinstance(c, dict)]
    if len(ids) != len(taxonomy["clusters"]) or len(ids) != len(set(ids)) or not all(
            isinstance(i, str) and i for i in ids):
        problems.append("clusters need unique ids")
    for cluster in taxonomy["clusters"]:
        if not isinstance(cluster, dict):
            continue
        for key in ("pack_families", "legacy_operators"):
            if not isinstance(cluster.get(key), list) or not all(isinstance(v, str) for v in cluster[key]):
                problems.append(f"{cluster.get('id')}: {key} must be a list of names")
        if not cluster.get("pack_families") and not cluster.get("legacy_operators"):
            problems.append(f"{cluster.get('id')}: empty cluster")
        if cluster.get("dominant_computation") not in COMPUTATION_CLASSES:
            problems.append(f"{cluster.get('id')}: dominant_computation must be one of "
                            f"{COMPUTATION_CLASSES}")
    pairs = set()
    for link in taxonomy["links"]:
        pair = link.get("clusters") if isinstance(link, dict) else None
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or link.get("kind") not in LINK_KINDS):
            problems.append(f"invalid link: {link}")
            continue
        key = frozenset(pair)
        if key in pairs:
            problems.append(f"duplicate link: {pair}")
        pairs.add(key)
    return problems


def check_invariants(manifest: dict[str, Any]):
    """Split invariants that must hold for any manifest, independent of the files."""
    errors = []
    try:
        if manifest.get("schema_version") != 1 or manifest.get("status") not in STATUSES:
            return None, "unsupported manifest schema or status"
        clusters = {row["id"]: row for row in manifest["clusters"]}
        if len(clusters) != len(manifest["clusters"]):
            errors.append("duplicate cluster ids")
        for cid, row in clusters.items():
            if row["split"] not in SPLITS:
                errors.append(f"{cid}: unknown split {row['split']!r}")
        family_owner = {}
        for cid, row in clusters.items():
            for family in row["pack_families"]:
                if family in family_owner:
                    errors.append(f"family {family} is in clusters {family_owner[family]} and {cid}")
                family_owner[family] = cid
        for family, split in manifest["family_splits"].items():
            if family not in family_owner:
                errors.append(f"family {family} has no cluster")
            elif clusters[family_owner[family]]["split"] != split:
                errors.append(f"family {family} split disagrees with its cluster")
        for split in SPLITS:
            members = [row for row in manifest["clusters"] if row["split"] == split]
            expected = {
                "clusters": [row["id"] for row in members],
                "families": sorted(f for row in members for f in row["pack_families"]),
                "pack_tasks": sorted(t for row in members for t in row["pack_tasks"]),
                "legacy_only_clusters": [row["id"] for row in members if row["legacy_only"]],
                "legacy_operator_count": sum(row["legacy_operator_count"] for row in members),
            }
            for key, value in expected.items():
                if manifest["splits"][split][key] != value:
                    errors.append(f"splits.{split}.{key} disagrees with the cluster assignment")
        for cid, row in clusters.items():
            if row["legacy_only"] != (not row["pack_families"]):
                errors.append(f"{cid}: legacy_only flag disagrees with its pack families")
            if row["dominant_computation"] not in COMPUTATION_CLASSES:
                errors.append(f"{cid}: unknown dominant_computation")
        seen_families = {}
        for split in SPLITS:
            for family in manifest["splits"][split]["families"]:
                if family in seen_families:
                    errors.append(f"family {family} is in {seen_families[family]} and {split}")
                seen_families[family] = split
        if set(seen_families) != set(manifest["family_splits"]):
            errors.append("split family lists do not cover exactly the assigned families")
        task_split = {}
        for pack_name, rows in manifest["pack_tasks"].items():
            for task_id, row in rows.items():
                cluster = clusters.get(row["cluster"])
                if cluster is None or row["family"] not in cluster["pack_families"]:
                    errors.append(f"{pack_name}/{task_id}: family not in its cluster")
                    continue
                if row["split"] != cluster["split"]:
                    errors.append(f"{pack_name}/{task_id}: split disagrees with its cluster")
                previous = task_split.setdefault(task_id, row["split"])
                if previous != row["split"]:
                    errors.append(f"task {task_id} is assigned to more than one split")
        listed = [t for split in SPLITS for t in manifest["splits"][split]["pack_tasks"]]
        source = manifest["pack_tasks"].get(manifest.get("family_source_pack"), {})
        if sorted(listed) != sorted(source) or len(listed) != len(set(listed)):
            errors.append("each family-source pack task must be listed in exactly one split")
        for split in SPLITS:
            for task_id in manifest["splits"][split]["pack_tasks"]:
                if task_split.get(task_id) != split:
                    errors.append(f"task {task_id} listed under {split} but assigned elsewhere")
        for name, row in manifest["legacy_operators"].items():
            cluster = clusters.get(row["cluster"])
            if cluster is None or row["split"] != cluster["split"]:
                errors.append(f"legacy {name}: split disagrees with its cluster")
            canonical = row.get("canonical_task")
            if canonical is not None:
                owners = {r["cluster"] for rows in manifest["pack_tasks"].values()
                          for t, r in rows.items() if t == canonical}
                if owners != {row["cluster"]}:
                    errors.append(f"alias {name} -> {canonical} is split from its canonical task")
        for task_id in manifest["rule"]["starting_tasks"]:
            if task_split.get(task_id) != "development":
                errors.append(f"starting task {task_id} must be development")
        if not manifest["splits"]["final_heldout"]["pack_tasks"]:
            errors.append("final_heldout has no pack task")
        source_counts = {cid: len(row["pack_tasks"]) for cid, row in clusters.items()}
        development = sorted({row["cluster"] for t, row in source.items()
                              if t in manifest["rule"]["starting_tasks"]})
        errors.extend(computation_class_problems(
            {cid: row["dominant_computation"] for cid, row in clusters.items()},
            manifest["links"], development))
        recomputed, error = assign_splits(
            list(clusters), manifest["links"], development=development,
            seed=manifest["rule"]["seed"], pack_task_counts=source_counts,
            legacy_counts={cid: row["legacy_operator_count"] for cid, row in clusters.items()})
        if error:
            errors.append(error)
        elif any(recomputed[cid]["split"] != row["split"]
                 or recomputed[cid]["rule_step"] != row["rule_step"] for cid, row in clusters.items()):
            errors.append("recorded assignment does not follow the recorded rule")
    except (KeyError, TypeError, AttributeError) as exc:
        return None, f"malformed manifest: {exc!r}"
    if errors:
        return None, "; ".join(errors)
    return summarize(manifest), None


def summarize(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "proposal_id": manifest["proposal_id"], "status": manifest["status"],
        "splits": {split: {"families": len(row["families"]), "pack_tasks": len(row["pack_tasks"]),
                           "clusters": len(row["clusters"]),
                           "legacy_only_clusters": len(row["legacy_only_clusters"]),
                           "legacy_operators": row["legacy_operator_count"]}
                   for split, row in manifest["splits"].items()},
        "cross_split_links": [link["clusters"] + [link["kind"]] for link in manifest["links"]
                              if link["cross_split"]],
    }


def validate_manifest(manifest: dict[str, Any], *, taxonomy_path: str | Path = TAXONOMY,
                      root: str | Path = REPO_ROOT):
    """Invariants plus an exact rebuild: any changed pack, task, reference,
    legacy operator, or taxonomy hash makes the manifest stale."""
    summary, error = check_invariants(manifest)
    if error:
        return None, error
    rebuilt, error = build_manifest(taxonomy_path, root)
    if error:
        return None, f"cannot rebuild manifest: {error}"
    if manifest_text(rebuilt) != manifest_text(manifest):
        stale = sorted(key for key in set(rebuilt) | set(manifest)
                       if rebuilt.get(key) != manifest.get(key))
        return None, f"manifest is stale or edited (differs in {stale}); rebuild and re-review"
    return summary, None


def load_manifest(path: str | Path = MANIFEST, *, validate: bool = True,
                  taxonomy_path: str | Path = TAXONOMY, root: str | Path = REPO_ROOT):
    manifest, error = load_json(path)
    if error:
        return None, error
    if validate:
        _, error = validate_manifest(manifest, taxonomy_path=taxonomy_path, root=root)
        if error:
            return None, error
    return manifest, None


def split_of_task(manifest: dict[str, Any], task_id: str, pack: str | None = None):
    pack = pack or manifest["family_source_pack"]
    row = manifest["pack_tasks"].get(pack, {}).get(task_id)
    if row is None:
        return None, f"task {task_id!r} is not in pack {pack!r} of this split manifest"
    return row["split"], None


def check_task_ids(manifest: dict[str, Any], task_ids, purpose: str, *, pack: str | None = None):
    """Refuse tasks whose split is not allowed for ``purpose``.

    Purposes: development, selection, development_and_selection, final_evaluation.
    Final evaluation additionally requires an approved, frozen manifest.
    """
    if purpose not in PURPOSES:
        return None, f"unknown purpose {purpose!r}; use one of {sorted(PURPOSES)}"
    allowed = PURPOSES[purpose]
    task_ids = list(task_ids)
    if not task_ids:
        return None, "no tasks to check"
    if purpose == "final_evaluation" and manifest.get("status") != "frozen":
        return None, "final evaluation requires an approved frozen split manifest"
    errors, splits = [], {}
    for task_id in task_ids:
        split, error = split_of_task(manifest, task_id, pack)
        if error:
            errors.append(error)
            continue
        splits[task_id] = split
        if split not in allowed:
            hint = (" (final-split tasks must never inform prompt/policy/threshold selection)"
                    if split == "final_heldout" else "")
            errors.append(f"task {task_id} is {split}, not allowed for {purpose}{hint}")
    if errors:
        return None, "; ".join(errors)
    return {"purpose": purpose, "manifest_status": manifest["status"],
            "proposal_id": manifest["proposal_id"], "task_splits": splits}, None


def check_plan(manifest: dict[str, Any], plan: dict[str, Any], *,
               purpose: str = "development_and_selection", strict_partitions: bool = False):
    """Refuse an experiment plan that schedules a disallowed split or mislabels a split.

    Jobs are always checked. The planner's whole-pack partition metadata labels
    every pack task development or selection_validation, so a final-split task
    there is a warning, or an error with ``strict_partitions``.
    """
    if purpose not in PURPOSES or purpose == "final_evaluation":
        return None, "plans are checked for development and/or selection purposes only"
    if not isinstance(plan, dict) or not isinstance(plan.get("jobs"), list) or not plan["jobs"]:
        return None, "plan needs a nonempty job list"
    pack_name = next((p["name"] for p in manifest["packs"]
                      if p["pack_sha256"] == plan.get("pack_sha256")), None)
    if pack_name is None:
        return None, "plan pack_sha256 matches no pack pinned by this split manifest"
    rows = manifest["pack_tasks"][pack_name]
    plan_pack_sha256 = plan["pack_sha256"]
    allowed = PURPOSES[purpose]
    errors, warnings, counts = [], [], {}
    for index, job in enumerate(plan["jobs"]):
        task_id = job.get("task") if isinstance(job, dict) else None
        row = rows.get(task_id)
        if row is None:
            errors.append(f"job {index}: task {task_id!r} is not in the manifest")
            continue
        if row["split"] not in allowed:
            errors.append(f"job {index}: schedules {row['split']} task {task_id} for {purpose}")
        elif job.get("split") != row["split"]:
            errors.append(f"job {index}: plan labels {task_id} {job.get('split')!r}, "
                          f"manifest says {row['split']}")
        if job.get("family") != row["family"]:
            errors.append(f"job {index}: family {job.get('family')!r} != {row['family']}")
        for key in JOB_FINGERPRINT_KEYS:
            if key not in job:
                errors.append(f"job {index}: missing {key}")
            elif job[key] != row[key]:
                errors.append(f"job {index}: {key} differs from the manifest")
        if job.get("pack_sha256") != plan_pack_sha256:
            errors.append(f"job {index}: pack_sha256 {job.get('pack_sha256')!r} differs from "
                          "the plan's pinned pack")
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    partitions = plan.get("partitions") or {}
    if not isinstance(partitions, dict):
        errors.append("plan partitions must be an object")
        partitions = {}
    for label, entry in partitions.items():
        if not isinstance(entry, dict) or "task_ids" not in entry:
            continue
        task_ids = entry["task_ids"]
        if not isinstance(task_ids, list):
            errors.append(f"partition {label!r}: task_ids must be a list")
            continue
        if label not in ("development", "selection_validation"):
            warnings.append(f"unknown partition label {label!r}")
        for task_id in task_ids:
            row = rows.get(task_id)
            if row is None:
                warnings.append(f"partition {label!r} lists {task_id!r}, not in the manifest")
            elif row["split"] != label:
                warnings.append(f"partition labels {task_id} {label}, manifest says {row['split']}")
    if strict_partitions:
        errors.extend(warnings)
        warnings = []
    if errors:
        return None, "; ".join(errors)
    return {"purpose": purpose, "manifest_status": manifest["status"],
            "proposal_id": manifest["proposal_id"], "pack": pack_name,
            "jobs_by_split": counts, "partition_warnings": warnings}, None


def admission_gaps(manifest: dict[str, Any], inventory: dict[str, Any]):
    """Statuses still missing before each task may be used in its split."""
    required = manifest["required_admission_before_use"]
    by_path = {p["path"]: p for p in inventory.get("packs", [])}
    report = {"inventory_note": "Live view of admission.json; it changes as evidence is recorded.",
              "packs": {}, "legacy_only_clusters": {}}
    for pack in manifest["packs"]:
        entry = by_path.get(pack["path"])
        rows = {}
        for task_id, row in manifest["pack_tasks"][pack["name"]].items():
            if entry is None:
                status = None
            else:
                task_entry = entry.get("tasks", {}).get(task_id)
                status = None if task_entry is None else {
                    k: v.get("value") is True for k, v in task_entry.get("status", {}).items()}
            missing = (list(required[row["split"]]) if status is None
                       else [s for s in required[row["split"]] if not status.get(s)])
            rows[task_id] = {"split": row["split"], "tracked": status is not None,
                             "missing_before_use": missing}
        report["packs"][pack["name"]] = rows
    for cluster in manifest["clusters"]:
        if cluster["legacy_only"]:
            report["legacy_only_clusters"][cluster["id"]] = {
                "split": cluster["split"],
                "legacy_operator_count": cluster["legacy_operator_count"],
                "missing_before_use": ["canonical explicit-input contract in a versioned pack"]
                + list(required[cluster["split"]]),
            }
    return report, None
