"""Exercise PyTorch autograd and the MMCV CUDA focal-loss and DDP paths."""

import argparse
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import mmcv
import mmdet
import torch
import torchvision
from mmcv.ops import get_compiler_version, get_compiling_cuda_version, sigmoid_focal_loss
from mmcv.parallel import DataContainer, MMDistributedDataParallel, collate
from torch.nn import functional as F


def check_focal_loss():
    labels = torch.tensor([0, 1, 2], device="cuda", dtype=torch.long)
    logits = torch.tensor(
        [[0.2, -0.1], [-1.2, 1.2], [0.4, -0.6]],
        device="cuda",
        requires_grad=True,
    )
    actual = sigmoid_focal_loss(logits, labels, 2.0, 0.25, None, "none")
    actual_gradient, = torch.autograd.grad(actual.sum(), (logits,))

    classes = torch.arange(logits.shape[1], device="cuda")
    targets = (labels[:, None] == classes).to(logits.dtype)
    probability = logits.sigmoid()
    one_minus_pt = (1 - probability) * targets + probability * (1 - targets)
    alpha = 0.25 * targets + 0.75 * (1 - targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    expected = alpha * one_minus_pt.square() * bce
    expected_gradient, = torch.autograd.grad(expected.sum(), (logits,))

    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-6, atol=1e-7)
    print("CUDA MMCV sigmoid focal loss forward/backward PASS")
    print("maximum absolute forward error", (actual - expected).abs().max().item())
    print("maximum absolute gradient error", (actual_gradient - expected_gradient).abs().max().item())


def check_ddp():
    class Model(torch.nn.Linear):
        def train_step(self, x):
            return {"loss": self(x).square().sum()}

    with TemporaryDirectory() as probe_dir:
        torch.distributed.init_process_group(
            "nccl", init_method=(Path(probe_dir) / "store").as_uri(), rank=0, world_size=1
        )
        try:
            module = Model(2, 1, bias=False).cuda()
            with torch.no_grad():
                module.weight.copy_(torch.tensor([[1.0, 2.0]], device="cuda"))
            ddp = MMDistributedDataParallel(module, device_ids=[0], broadcast_buffers=False)
            input_batch = collate(
                [DataContainer(torch.tensor([1.0, 3.0]), stack=True, pad_dims=None)],
                samples_per_gpu=1,
            )
            forward = ddp(input_batch)
            torch.testing.assert_close(forward, torch.tensor([[7.0]], device="cuda"), rtol=0, atol=0)
            forward.square().sum().backward()
            expected_grad = torch.tensor([[14.0, 42.0]], device="cuda")
            torch.testing.assert_close(module.weight.grad, expected_grad, rtol=0, atol=0)
            module.zero_grad(set_to_none=True)
            ddp.train_step(input_batch)["loss"].backward()
            torch.testing.assert_close(module.weight.grad, expected_grad, rtol=0, atol=0)
        finally:
            torch.distributed.destroy_process_group()
    print("MMCV single-rank CUDA DDP forward, train_step and backward PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddp", action="store_true", help="also verify single-rank NCCL")
    args = parser.parse_args()
    print("Python", platform.python_version())
    print("Torch", torch.__version__, "wheel CUDA", torch.version.cuda)
    print("Torchvision", torchvision.__version__)
    print("MMCV", mmcv.__version__, get_compiler_version(), get_compiling_cuda_version())
    print("MMDetection", mmdet.__version__)
    assert torch.cuda.is_available()
    print("Device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    assert "sm_120" in torch.cuda.get_arch_list()
    x = torch.arange(1, 5, device="cuda", dtype=torch.float32, requires_grad=True)
    loss = x.square().sum()
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(30.0, device="cuda"), rtol=0, atol=0)
    torch.testing.assert_close(x.grad, 2 * x.detach(), rtol=0, atol=0)
    print("CUDA PyTorch forward/backward PASS")
    check_focal_loss()
    if args.ddp:
        check_ddp()


if __name__ == "__main__":
    main()
