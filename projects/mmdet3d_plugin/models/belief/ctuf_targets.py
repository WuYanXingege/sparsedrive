"""Detached local detection effects on a fixed no-feedback assignment."""

from copy import copy

import torch


@torch.no_grad()
def local_refinement(det_head, feature, anchor, time_interval):
    """Evaluate only the shared final refinement and its native anchor encoder."""
    encoder = det_head.anchor_encoder
    layer = det_head.layers[det_head.final_refinement]
    # Keep the teacher read-only even if a future encoder adds BN or dropout.
    modes = [(m, m.training) for root in (encoder, layer) for m in root.modules()]
    try:
        for module, _ in modes:
            module.training = False
        with torch.autocast(device_type=feature.device.type, enabled=False):
            anchor = anchor.float()
            return layer(feature.float(), anchor, encoder(anchor), time_interval=time_interval, return_cls=True)
    finally:
        for module, mode in modes:
            module.training = mode


@torch.no_grad()
def local_refinements(det_head, feature, anchor, candidate_feature, candidate_anchor, time_interval):
    """Use identical shapes in both GEMMs, including when the candidate is exactly unchanged."""
    without = local_refinement(det_head, feature, anchor, time_interval)
    with_feedback = local_refinement(det_head, candidate_feature, candidate_anchor, time_interval)
    return without, with_feedback


@torch.no_grad()
def fixed_targets(det_head, without, data):
    """Match once using unmodified queries. Keep the main sampler's indices and DN state untouched."""
    boxes, scores, _ = without
    boxes = boxes[..., :len(det_head.reg_weights)].float()
    scores = scores.float()
    bs, nq, nc = scores.shape
    device = scores.device
    classes = torch.full((bs, nq), nc, dtype=torch.long, device=device)
    gt_index = torch.full_like(classes, -1)
    target_boxes = torch.zeros_like(boxes)
    weights = torch.zeros_like(boxes)
    valid = boxes.isfinite().all(-1) & scores.isfinite().all(-1)
    # SparseBox3DTarget.sample stores its assignment on self.indices.  Its
    # matching/configuration can be reused through a shallow, private sampler.
    sampler = copy(det_head.sampler)
    for batch in range(bs):
        labels = torch.as_tensor(data[det_head.gt_cls_key][batch], device=device, dtype=torch.long)
        gt = torch.as_tensor(data[det_head.gt_reg_key][batch], device=device, dtype=torch.float32)
        known = (labels >= 0) & (labels < nc)
        has_box = gt[:, :7].isfinite().all(-1) & (gt[:, 3:6] > 0).all(-1)
        gt_ids = (known & has_box).nonzero().flatten()
        query_ids = valid[batch].nonzero().flatten()
        if not query_ids.numel():
            continue
        c, b, w = sampler.sample(scores[batch:batch+1, query_ids], boxes[batch:batch+1, query_ids],
                                 [labels[gt_ids]], [gt[gt_ids]])
        classes[batch, query_ids] = c[0]
        target_boxes[batch, query_ids] = b[0]
        weights[batch, query_ids] = w[0]
        query, target = sampler.indices[0]
        if query is not None:
            gt_index[batch, query_ids[query]] = gt_ids[target]
        # A broken annotation of a supported class makes the unmatched
        # background labels in this frame ambiguous.
        valid[batch] &= (gt_index[batch] >= 0) | ~(known & ~has_box).any()
    positive = gt_index >= 0
    reg_mask = positive & target_boxes.ne(0).any(-1)
    if det_head.cls_threshold_to_reg > 0:
        reg_mask &= scores.amax(-1).sigmoid() > det_head.cls_threshold_to_reg
    return dict(classes=classes, boxes=target_boxes.nan_to_num(nan=0.0),
                weights=weights * boxes.new_tensor(det_head.reg_weights), reg_mask=reg_mask,
                valid=valid, positive=positive, gt_index=gt_index)


def _per_query_loss(det_head, prediction, targets):
    boxes, scores, quality = prediction
    classes = targets['classes']
    cls_loss = det_head.loss_cls(scores.float().flatten(0, 1), classes.flatten(), reduction_override='none')
    losses = cls_loss.sum(-1).reshape_as(classes)
    mask = targets['reg_mask']
    if not mask.any():
        return losses
    bbox = boxes[..., :len(det_head.reg_weights)].float()[mask]
    terms = det_head.loss_reg(
        bbox, targets['boxes'][mask], weight=targets['weights'][mask], cls_target=classes[mask],
        quality=quality.float()[mask] if quality is not None else None, reduction_override='none',
    )
    # Terms from the native head include weighted box L1 and the optional
    # centerness/yawness losses. Class-specific yaw reversal happens there.
    for term in terms.values():
        losses[mask] += term.reshape(bbox.shape[0], -1).sum(-1)
    return losses


@torch.no_grad()
def fixed_utility(det_head, pair, data=None, targets=None):
    """Native per-query loss numerators, including focal loss on unmatched queries."""
    without, with_feedback = pair
    with torch.autocast(device_type=without[0].device.type, enabled=False):
        if targets is None:
            targets = fixed_targets(det_head, without, data)
        loss0 = _per_query_loss(det_head, without, targets)
        loss1 = _per_query_loss(det_head, with_feedback, targets)
        difference = loss0 - loss1
        valid = targets['valid'] & difference.isfinite()
        return dict(utility_target=torch.where(valid, difference, 0.0), valid=valid,
                    positive=targets['positive'], gt_index=targets['gt_index'], loss0=loss0, loss1=loss1)
