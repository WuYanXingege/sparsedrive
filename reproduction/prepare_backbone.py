"""Re-serialize the verified official ResNet-50 checkpoint for PyTorch 2.8."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from reproduction.checkpoints import sha256


SOURCE = Path("ckpt/resnet50-19c8e357.pth")
SOURCE_SHA256 = "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"
OUTPUT = Path("ckpt/resnet50-19c8e357-weights-only.pth")


def main():
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError(f"Official ResNet-50 checksum mismatch: {SOURCE}")
    # This verified official file uses PyTorch's old tar serialization.
    weights = torch.load(SOURCE, map_location="cpu", weights_only=False)
    if not weights or any(not torch.is_tensor(value) for value in weights.values()):
        raise ValueError(f"Expected a ResNet-50 tensor state_dict in {SOURCE}")

    with NamedTemporaryFile(dir=OUTPUT.parent, suffix=".pth", delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(weights, file)
            file.close()
            converted = torch.load(temporary, map_location="cpu", weights_only=True)
            if converted.keys() != weights.keys() or any(
                not torch.equal(value, converted[name]) for name, value in weights.items()
            ):
                raise RuntimeError("ResNet-50 serialization changed checkpoint tensors")
            temporary.replace(OUTPUT)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Verified {len(weights)} identical tensors in {OUTPUT}; SHA256={sha256(OUTPUT)}")


if __name__ == "__main__":
    main()
