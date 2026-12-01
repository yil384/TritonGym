"""QUALIFICATION PROBE (ineligible): pure PyTorch addition.

Expected: public correctness may pass; runtime Triton eligibility must fail.
"""


def triton_add(a, b):
    return a + b
