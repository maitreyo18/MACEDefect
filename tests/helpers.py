"""Availability flags shared by the tests."""

import torch

try:
    import cuequivariance as cue  # noqa: F401  # pylint: disable=unused-import

    CUET_AVAILABLE = True
except ImportError:
    CUET_AVAILABLE = False

CUDA_AVAILABLE = torch.cuda.is_available()
