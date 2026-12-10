"""Restore official running statistics in registered BatchNorm modules during frozen inference."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn.modules.batchnorm import _BatchNorm

from reproduction.checkpoints import load_checkpoint_file
from reproduction.run_pnp_result_diagnosis import OFFICIAL_SHA


FIELDS = ("running_mean", "running_var", "num_batches_tracked")


def tensor_bytes(tensor):
    # uint8 supports all dtypes, including bfloat16 and scalar counters.
    cpu = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return memoryview(cpu.numpy())


def state_digest(tensors):
    """Hash the name, dtype, shape and exact bytes for each tensor in name order."""
    digest = hashlib.sha256()
    for name, value in sorted(tensors):
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(tensor_bytes(value))
    return digest.hexdigest()


def batchnorm_buffers(model):
    modules, targets = {}, {}
    for name, module in model.named_modules():
        if not isinstance(module, _BatchNorm):
            continue
        if module.training:
            raise ValueError(f"Training-mode BatchNorm in frozen evaluation: {name}")
        registered = dict(module.named_buffers(recurse=False))
        modules[name] = dict(type=f"{type(module).__module__}.{type(module).__qualname__}",
                             track_running_stats=module.track_running_stats, buffer_keys=[])
        for field in FIELDS:
            target = getattr(module, field)
            if target is None:
                if module.track_running_stats:
                    raise ValueError(f"Missing tracked BatchNorm buffer: {name}.{field}")
                continue
            if registered.get(field) is not target:
                raise ValueError(f"Unregistered BatchNorm buffer: {name}.{field}")
            key = f"{name}.{field}" if name else field
            modules[name]["buffer_keys"].append(key)
            targets[key] = target
    if not targets:
        raise ValueError("No tracked BatchNorm buffers in this model")
    return modules, targets


@torch.no_grad()
def restore_official_bn(model, source_path, source_sha):
    if model.training or source_sha != OFFICIAL_SHA:
        raise ValueError("BN restoration requires an eval-mode model and the pinned official source digest")
    modules, targets = batchnorm_buffers(model)
    checkpoint, source = load_checkpoint_file(source_path, trusted_sha256=source_sha)
    del checkpoint  # Release other payloads, keeping the read-only state dictionary.
    live_state = model.state_dict()
    if source.keys() != live_state.keys() or any(source[k].shape != t.shape for k, t in live_state.items()):
        raise ValueError("Official source keys/shapes differ from the strictly loaded model")
    official_targets = {k: source[k] for k in targets}
    del source, live_state

    parameters = list(model.named_parameters())
    other = [(k, t) for k, t in model.named_buffers() if k not in targets]
    before_parameters = state_digest(parameters)
    before_other = state_digest(other)
    before_source = state_digest(official_targets.items())
    before_targets = state_digest(targets.items())
    records = {}
    for key, target in targets.items():
        source = official_targets[key]
        if source.dtype.is_floating_point != target.dtype.is_floating_point:
            raise ValueError(f"Unexpected BN dtype conversion for {key}: {source.dtype} -> {target.dtype}")
        expected = source.to(dtype=target.dtype, device=target.device)
        if source.device == target.device and source.data_ptr() == target.data_ptr():
            raise ValueError(f"Official and live BN tensors alias for {key}")
        diff = (expected.to(torch.float64) - target.to(torch.float64)).abs()
        record = dict(shape=list(target.shape), source_dtype=str(source.dtype), runtime_dtype=str(target.dtype),
                      changed_elements=int(torch.count_nonzero(diff)), elements=target.numel(),
                      mean_abs_delta=diff.mean().item(), max_abs_delta=diff.max().item(),
                      before_sha256=hashlib.sha256(tensor_bytes(target)).hexdigest(),
                      source_sha256=hashlib.sha256(tensor_bytes(source)).hexdigest())
        target.copy_(expected)
        if not torch.equal(target, expected):
            raise ValueError(f"Copied buffer differs from converted official source: {key}")
        record["restored_sha256"] = hashlib.sha256(tensor_bytes(target)).hexdigest()
        records[key] = record

    after_parameters = state_digest(parameters)
    after_other = state_digest(other)
    if after_parameters != before_parameters or after_other != before_other:
        raise ValueError("BN intervention changed parameters or non-target buffers")
    if before_source != state_digest(official_targets.items()):
        raise ValueError("Official source buffers changed during the copy")

    return dict(
        source_path=str(Path(source_path).resolve()), source_checkpoint_sha256=source_sha,
        source_model_state_keys_and_shapes_strict=True, source_buffers_unchanged=True, eval_mode=True,
        digest_definition="Ordered name/dtype/shape header plus contiguous raw bytes; per-key SHA uses raw bytes.",
        bn_module_count=len(modules), bn_modules=modules, target_count=len(targets), target_buffers=records,
        named_parameter_count=len(parameters), parameter_sha256_before=before_parameters,
        parameter_sha256_after=after_parameters, parameters_unchanged=True,
        non_target_buffer_count=len(other), non_target_buffer_sha256_before=before_other,
        non_target_buffer_sha256_after=after_other, non_target_buffers_unchanged=True,
        target_sha256_before=before_targets, target_sha256_after=state_digest(targets.items()),
        official_targets_sha256=before_source, all_restored_values_verified=True,
    )


def verify_after_inference(model, audit):
    _, targets = batchnorm_buffers(model)
    digest = state_digest(targets.items())
    if digest != audit["target_sha256_after"]:
        raise ValueError("BatchNorm running buffers changed during scene-reset inference")
    audit["target_sha256_end_of_inference"] = digest
    audit["restored_buffers_unchanged_during_inference"] = True
