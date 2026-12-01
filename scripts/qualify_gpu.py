#!/usr/bin/env python3
"""Run the shared-profiler GPU qualification probes (handoff Section 3.4).

Select the device with CUDA_VISIBLE_DEVICES (visible ordinal 0 is used), e.g.
``CUDA_VISIBLE_DEVICES=3 python scripts/qualify_gpu.py --output-dir DIR``.
Without CUDA every probe is reported as blocked and nothing is executed.
See docs/tritongym2-gpu-qualification.md.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.diagnostics.gpu_qualification import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
