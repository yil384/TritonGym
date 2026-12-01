"""Benchmark reliability study: score one frozen candidate corpus with pinned evaluator revisions.

See ``docs/tritongym2-reliability-study.md``. The study never imports an evaluator revision
into the calling process; each candidate is scored by ``worker.py`` in a fresh subprocess
whose import path points at a tree materialized from a pinned Git commit.
"""
