"""QUALIFICATION PROBE (worker crash): terminates its process on the first call.

Expected: worker_error with unknown actual work; the next valid evaluation runs.
"""
import os


def triton_add(a, b):
    os._exit(3)
