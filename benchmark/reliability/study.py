"""Run the reliability-study worker over a frozen corpus, resumably and in fresh processes.

Each (candidate, revision) pair runs ``worker.py score`` in its own process with a timeout.
Results are appended to ``results/<label>.<device>.jsonl`` and a pair already recorded for
the same commit, source hash and worker hash is never rerun. The independent recomputation
uses ``worker.py independent`` and is stored in ``results/independent.<device>.jsonl``.

Helpers return ``(result, None)`` on success and ``(None, "error message")`` on failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

WORKER = Path(__file__).resolve().with_name("worker.py")


# Resume identity is the worker *mode protocol*, bumped whenever a mode's behaviour changes, so
# an edit to one mode does not invalidate saved results of the other. Records written before the
# protocol field existed are mapped from the exact worker file hash that produced them.
SCORE_PROTOCOL = "score-v1"
INDEPENDENT_PROTOCOL = "independent-v2"
_PROTOCOL_BY_WORKER_SHA = {
    "9ce41821f75b54f2337c4523c678fc7982e97be523ff2c22d324adbc78e8cb7d": {
        "score": "score-v1", "independent": "independent-v1"},
}


def worker_sha256() -> str:
    return hashlib.sha256(WORKER.read_bytes()).hexdigest()


def record_protocol(row: dict, mode: str) -> Optional[str]:
    """The protocol a saved record was produced under (explicit field, or legacy hash mapping)."""
    if row.get("protocol"):
        return row["protocol"]
    return _PROTOCOL_BY_WORKER_SHA.get(row.get("worker_sha256", ""), {}).get(mode)


def results_path(out_dir: Path, label: str, device: str) -> Path:
    return out_dir / "results" / f"{label}.{device}.jsonl"


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a partially written final line from an interrupted run is rerun
    return rows


def _child_env(out_dir: Path, device: str, threads: int, triton_interpret: bool, tmp: Path) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               TRITON_CACHE_DIR=str(out_dir / "cache" / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(out_dir / "cache" / "inductor"))
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if triton_interpret:
        env["TRITON_INTERPRET"] = "1"
    else:
        env.pop("TRITON_INTERPRET", None)
    return env


def run_worker(out_dir: Path, mode: str, cand: dict, task_spec: Path, device: str, timeout: float,
               threads: int, triton_interpret: bool, tree: Optional[str] = None) -> dict:
    """Run one worker process and always return a record (never raises for candidate behaviour)."""
    scratch = out_dir / "tmp" / uuid.uuid4().hex
    (scratch / "tmp").mkdir(parents=True)
    (scratch / "benchmark" / "data_v2").mkdir(parents=True)
    (scratch / "benchmark" / "data_v2" / "benchmark.json").symlink_to(task_spec.resolve())
    result_file = scratch / "result.json"
    cmd = [sys.executable, str(WORKER), mode, "--workdir", str(scratch), "--task", cand["task"],
           "--source", str((out_dir / cand["source_path"]).resolve()), "--device", device,
           "--threads", str(threads), "--result", str(result_file), "--spec-file", str(task_spec.resolve())]
    if tree:
        cmd += ["--tree", tree]
    start = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=scratch, env=_child_env(out_dir, device, threads, triton_interpret, scratch / "tmp"),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        stdout, stderr = proc.communicate()
        timed_out = True
    elapsed = round(time.monotonic() - start, 3)
    record: dict
    if timed_out:
        record = {"outcome": "timeout", "status": "timeout", "reason": f"exceeded {timeout:g}s including process startup"}
    elif result_file.is_file():
        try:
            record = json.loads(result_file.read_text())
        except json.JSONDecodeError as exc:
            record = {"outcome": "process_crash", "status": "error", "reason": f"unreadable worker result: {exc}"}
    elif proc.returncode in (-signal.SIGTERM, -signal.SIGKILL, -signal.SIGINT):
        # Killed from outside (operator interrupt, OOM killer): not a candidate outcome; rerun on resume.
        record = {"outcome": "interrupted", "status": "interrupted",
                  "reason": f"worker terminated by signal {-proc.returncode}"}
    else:
        record = {"outcome": "process_crash", "status": "error",
                  "reason": f"worker exited with code {proc.returncode} without a result"}
    record["wall_seconds"] = elapsed
    record["exit_code"] = proc.returncode
    record["stdout_tail"] = stdout.decode(errors="replace")[-1500:]
    record["stderr_tail"] = stderr.decode(errors="replace")[-1500:]
    shutil.rmtree(scratch, ignore_errors=True)
    return record


def _same_execution(row: dict, triton_interpret: Optional[bool]) -> bool:
    """Whether a saved record ran under the requested Triton interpreter setting (None: any)."""
    return triton_interpret is None or bool(row.get("triton_interpret")) == bool(triton_interpret)


def _pending(done_rows: Iterable[dict], candidates: List[dict], key_extra: dict, mode: str) -> List[dict]:
    """Candidates without a usable record for this commit, protocol and execution setting.

    A record counts only under the same ``triton_interpret`` setting. A recorded timeout counts
    only if its timeout was at least the requested one, so a larger ``--timeout`` retries it.
    """
    want_interp = bool(key_extra.get("triton_interpret"))
    timeout = key_extra.get("timeout_seconds")
    done = set()
    for r in done_rows:
        if r.get("outcome") == "interrupted" or not _same_execution(r, want_interp):
            continue
        if (r.get("outcome") == "timeout" and timeout is not None
                and float(r.get("timeout_seconds") or 0) < float(timeout)):
            continue
        done.add((r.get("candidate_id"), r.get("source_sha256"), r.get("commit"), record_protocol(r, mode)))
    return [c for c in candidates
            if (c["candidate_id"], c["source_sha256"], key_extra.get("commit"), key_extra["protocol"]) not in done]


def run_jobs(out_dir: Path, path: Path, jobs_spec: List[Tuple[dict, dict]], jobs: int, runner) -> int:
    """Execute ``runner(candidate, extra)`` for each job and append records to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(item):
        cand, extra = item
        record = runner(cand, extra)
        record.update({"candidate_id": cand["candidate_id"], "source_sha256": cand["source_sha256"],
                       "task": cand["task"], **extra})
        line = json.dumps(record, sort_keys=True)
        with lock:
            with path.open("a") as handle:
                handle.write(line + "\n")
        return record

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return sum(1 for _ in pool.map(one, jobs_spec))


def score_corpus(out_dir: Path, manifest: dict, revisions: Dict[str, dict], device: str, *, jobs: int = 4,
                 timeout: float = 120.0, threads: int = 1, triton_interpret: bool = False,
                 limit: Optional[int] = None, candidate_ids: Optional[set] = None) -> Tuple[Optional[dict], Optional[str]]:
    """Score every frozen candidate with every revision; returns per-revision run counts."""
    if device not in ("cpu", "cuda"):
        return None, f"unsupported device {device!r}"
    spec = out_dir / manifest["spec_file"]["path"]
    wsha = worker_sha256()
    candidates = [c for c in manifest["candidates"] if candidate_ids is None or c["candidate_id"] in candidate_ids]
    if limit is not None:
        candidates = candidates[:limit]
    counts = {}
    for label, rev in revisions.items():
        path = results_path(out_dir, label, device)
        extra = {"revision": label, "commit": rev["commit"], "device": device, "worker_sha256": wsha,
                 "protocol": SCORE_PROTOCOL,
                 "triton_interpret": bool(triton_interpret), "timeout_seconds": timeout}
        pending = _pending(read_jsonl(path), candidates, extra, "score")

        def runner(cand, extra, tree=rev["tree"]):
            return run_worker(out_dir, "score", cand, spec, device, timeout, threads, triton_interpret, tree=tree)

        counts[label] = {"pending_before": len(pending),
                         "ran": run_jobs(out_dir, path, [(c, dict(extra)) for c in pending], jobs, runner)}
    return counts, None


def run_independent(out_dir: Path, manifest: dict, candidate_ids: set, device: str, *, jobs: int = 4,
                    timeout: float = 120.0, threads: int = 1, triton_interpret: bool = False) -> Tuple[Optional[dict], Optional[str]]:
    """Run the evaluator-independent recomputation for the selected candidates."""
    spec = out_dir / manifest["spec_file"]["path"]
    path = results_path(out_dir, "independent", device)
    extra = {"revision": "independent", "commit": None, "device": device, "worker_sha256": worker_sha256(),
             "protocol": INDEPENDENT_PROTOCOL,
             "triton_interpret": bool(triton_interpret), "timeout_seconds": timeout}
    candidates = [c for c in manifest["candidates"] if c["candidate_id"] in candidate_ids]
    pending = _pending(read_jsonl(path), candidates, extra, "independent")

    def runner(cand, extra):
        return run_worker(out_dir, "independent", cand, spec, device, timeout, threads, triton_interpret)

    return {"pending_before": len(pending),
            "ran": run_jobs(out_dir, path, [(c, dict(extra)) for c in pending], jobs, runner)}, None


def latest_by_candidate(rows: Iterable[dict], commit: Optional[str], source_by_id: Dict[str, str],
                        mode: str = "score", triton_interpret: Optional[bool] = None) -> Dict[str, dict]:
    """Keep the last current-protocol record per candidate whose commit and source hash match.

    ``triton_interpret`` (when not None) keeps only records produced under that interpreter
    setting, so CPU-interpreter and non-interpreter results are never mixed in one report.
    """
    current = SCORE_PROTOCOL if mode == "score" else INDEPENDENT_PROTOCOL
    chosen: Dict[str, dict] = {}
    for row in rows:
        if (row.get("outcome") == "interrupted" or record_protocol(row, mode) != current
                or not _same_execution(row, triton_interpret)):
            continue
        cid = row.get("candidate_id")
        if cid in source_by_id and row.get("source_sha256") == source_by_id[cid] and row.get("commit") == commit:
            chosen[cid] = row
    return chosen
