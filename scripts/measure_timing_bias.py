#!/usr/bin/env python3
"""DIAGNOSTIC ONLY: measure scorer synchronization/instrumentation timing bias.

Subcommands: ``measure``, ``run-twice`` (two independent process invocations
plus a comparison), ``compare``, and ``matched-self`` (self-vs-self check of
the matched_replay_v1 protocol). Outputs are labeled
``diagnostic_bias_measurement`` / ``diagnostic_matched_self_vs_self`` and are
never scored results. Select the device
with CUDA_VISIBLE_DEVICES. See docs/tritongym2-gpu-qualification.md.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.diagnostics.timing_bias import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
