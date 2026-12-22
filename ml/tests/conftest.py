"""Load PyTorch before scikit-learn: on Windows the other order fails with WinError 1114 (clashing runtimes)."""

import torch  # noqa: F401
