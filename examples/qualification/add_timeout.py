"""QUALIFICATION PROBE (timeout): sleeps past the configured probe deadline.

Expected: timeout with unknown actual work; the worker is terminated and the
next valid evaluation runs.
"""
import time


def triton_add(a, b):
    time.sleep(3600)
    return a
