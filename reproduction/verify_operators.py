"""Compare production CUDA kernels against independent differentiable references."""

import math

import torch
from torch.nn import functional as F

from projects.mmdet3d_plugin.models.attention import MultiheadFlashAttention
from projects.mmdet3d_plugin.ops import (
    deformable_aggregation_function,
    feature_maps_format,
)


def check_gradients(output, reference, inputs, *, atol, rtol):
    torch.testing.assert_close(output.float(), reference.float(), atol=atol, rtol=rtol)
    cotangent = torch.randn_like(output)
    gradients = torch.autograd.grad(output, inputs, cotangent)
    expected = torch.autograd.grad(reference, inputs, cotangent.float())
    for actual, target in zip(gradients, expected):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), target.float(), atol=atol, rtol=rtol)
    return (output.float() - reference.float()).abs().max().item()


def attention_reference(module, query, key, value, query_pos, key_pos, mask):
    layer = module.attn
    weights = layer.in_proj_weight.float().chunk(3)
    biases = layer.in_proj_bias.float().chunk(3)
    query, key, value = [
        F.linear(x.float(), w, b).unflatten(-1, (layer.num_heads, layer.head_dim)).transpose(1, 2)
        for x, w, b in zip((query + query_pos, key + key_pos, value), weights, biases)
    ]
    samples = []
    for b in range(query.size(0)):
        keys = key[b, :, mask[b], :] if mask is not None else key[b]
        values = value[b, :, mask[b], :] if mask is not None else value[b]
        if not keys.size(1):
            samples.append(query[b] * 0)
            continue
        score = query[b] @ keys.transpose(-2, -1)
        score *= layer.inner_attn.softmax_scale or (1 / math.sqrt(layer.head_dim))
        if layer.causal:
            row = torch.arange(score.size(-2), device=score.device)[:, None]
            col = torch.arange(score.size(-1), device=score.device)
            keep = col <= row + score.size(-1) - score.size(-2)
            score = score.masked_fill(~keep, -torch.inf)
            live = keep.any(-1, keepdim=True)
            prob = score.masked_fill(~live, 0).softmax(-1).masked_fill(~live, 0)
        else:
            prob = score.softmax(-1)
        samples.append(prob @ values)
    output = torch.stack(samples).transpose(1, 2).flatten(-2)
    return F.linear(output, layer.out_proj.weight.float(), layer.out_proj.bias.float())


def check_attention(mode, precision):
    layer = MultiheadFlashAttention(64, 4, attn_drop=0.1, causal=mode == "causal").cuda().eval()
    layer.attn.inner_attn.softmax_scale = 0.19
    # FP32 covers the same kernel without MMCV's inner FP16 cast. The second
    # test runs the production cast as well as autocast on the projections.
    layer.attn.inner_attn.fp16_enabled = precision == "fp16"
    q = torch.randn(2, 5, 64, device="cuda", requires_grad=True)
    q_pos = torch.randn_like(q) * 0.1
    if mode == "self":
        k, v, k_pos = q, q, q_pos
        inputs = (q,)
    else:
        k, v = [torch.randn(2, 4, 64, device="cuda", requires_grad=True) for _ in range(2)]
        k_pos = torch.randn_like(k) * 0.1
        inputs = (q, k, v)
    mask = None
    if mode in ("masked", "causal"):
        mask = torch.tensor([[True, False, True, True], [False, False, False, False]], device="cuda")
    with torch.autocast("cuda", enabled=precision == "fp16", dtype=torch.float16):
        output = layer(q, k, v, query_pos=q_pos, key_pos=k_pos, key_padding_mask=mask)
    reference = q + attention_reference(layer, q, k, v, q_pos, k_pos, mask)
    atol, rtol = (4e-3, 5e-3) if precision == "fp16" else (6e-4, 1e-3)
    error = check_gradients(output, reference, (*inputs, *layer.parameters()), atol=atol, rtol=rtol)
    print(f"SDPA {mode:>6} {precision}: output/gradient pass, max forward absolute error={error:.6g}")


def check_aggregation():
    batch, cameras, channels, anchors, points, groups = 2, 2, 8, 3, 2, 2
    shapes = ([4, 5], [2, 3])
    features = [torch.randn(batch, cameras, channels, h, w, device="cuda", requires_grad=True)
                for h, w in shapes]
    coords = torch.rand(batch, anchors, points, cameras, 2, device="cuda").requires_grad_()
    weights = torch.randn(batch, anchors, points, cameras, len(shapes), groups,
                          device="cuda", requires_grad=True)
    actual = deformable_aggregation_function(*feature_maps_format(features), coords, weights)
    reference = 0
    for level, feature in enumerate(features):
        for camera in range(cameras):
            grid = 2 * coords[:, :, :, camera] - 1
            sampled = F.grid_sample(feature[:, camera], grid, align_corners=False)
            sampled = sampled.permute(0, 2, 3, 1)
            coefficient = weights[:, :, :, camera, level].repeat_interleave(channels // groups, dim=-1)
            reference = reference + (sampled * coefficient).sum(dim=2)
    error = check_gradients(actual, reference, (*features, coords, weights), atol=5e-5, rtol=5e-4)
    print(f"sm_120 deformable aggregation: output/gradient pass, max forward absolute error={error:.6g}")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "This check requires a CUDA device"
    torch.manual_seed(5070)
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.__version__)
    for precision in ("fp32", "fp16"):
        for mode in ("self", "cross", "masked", "causal"):
            check_attention(mode, precision)
    check_aggregation()
    torch.cuda.synchronize()
