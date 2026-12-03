from unittest.mock import patch

import torch

from pipeline.config import detect_device


def test_cpu_when_cuda_is_unavailable():
    with patch.object(torch.cuda, "is_available", return_value=False):
        assert detect_device() == "cpu"


def test_skip_unusable_cuda_devices():
    probe = torch.ones((2, 2))
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(torch, "ones", side_effect=[RuntimeError(), probe]) as allocate,
    ):
        assert detect_device() == "cuda:1"
        assert [call.kwargs["device"] for call in allocate.call_args_list] == ["cuda:0", "cuda:1"]
        allocate.side_effect = RuntimeError("CUDA kernel unavailable")
        assert detect_device() == "cpu"
