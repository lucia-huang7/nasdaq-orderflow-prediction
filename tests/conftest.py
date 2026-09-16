"""Single-threaded OpenMP for the test process so LightGBM and PyTorch runtimes can share it on macOS."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
