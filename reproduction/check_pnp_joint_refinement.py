"""Engineering gates for current/future refinement on the fixed S1 training split."""

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from mmcv import Config
from mmcv.parallel import scatter
from mmcv.runner import build_optimizer, wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.models import build_detector
import torch

from projects.mmdet3d_plugin.ops import feature_maps_format
from reproduction.check_eb_pnp import compare, load_real_frames, tensor_fields
from reproduction.checkpoints import load_checkpoint_file, load_strict_model, sha256


CONFIGS = Path('projects/configs/pnp_joint_refinement')
ENGINEERING = Path('work_dirs/pnp_joint_refinement_v1/engineering')
PREFIX = 'head.joint_refinement.'
COARSE = {'coarse_motion_loss_cls_0', 'coarse_motion_loss_reg_0'}
NORMS = {'joint_current_residual_norm', 'joint_future_residual_norm'}
STATE = 'sparsedrive_single_gpu'


def initialize(cfg, state, original, seed):
    """Mirror trainer construction and weight loading on a common deterministic backend."""
    set_random_seed(seed, deterministic=True)
    model_cfg = deepcopy(cfg.model)
    if original:
        model_cfg.head.type = 'SparseDriveHead'
        model_cfg.head.pop('belief_config')
    model_cfg.use_deformable_func = False
    for head in (model_cfg.head.det_head, model_cfg.head.map_head):
        head.deformable_model.use_deformable_func = False
    model = build_detector(model_cfg, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected = {key for key in model.state_dict() if key.startswith(PREFIX)}
    if set(missing) != expected or unexpected:
        raise ValueError(f'Stage 2 initialization mismatch: {set(missing) ^ expected}, {unexpected}')
    added = [
        (name, value)
        for name, value in model.named_parameters(remove_duplicate=False)
        if name.startswith(PREFIX)
    ]
    if len({id(value) for _, value in added}) != len(added):
        raise ValueError('Joint parameter has multiple registered paths')
    if len(model.state_dict()) != len(state) + len(missing):
        raise ValueError('Missing checkpoint tensors')

    optimizer = build_optimizer(model, cfg.optimizer)
    ids = Counter(id(p) for group in optimizer.param_groups for p in group['params'])
    if any(ids[id(p)] != 1 for _, p in added):
        raise ValueError('Duplicate or missing joint parameter in the optimizer')
    del optimizer
    digest = hashlib.sha256()
    for key, value in sorted(added):
        digest.update(key.encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    info = dict(
        native_tensors_loaded=len(state),
        missing_new=sorted(missing),
        unexpected=unexpected,
        added_parameter_shapes={k: list(v.shape) for k, v in added},
        added_trainable=sum(v.numel() for _, v in added if v.requires_grad),
        added_initial_sha256=digest.hexdigest(),
        added_optimizer_membership_verified=True,
        torch_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
    )
    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
    return model.cuda(), info


@torch.no_grad()
def routing(module, tokens):
    """Replace real encoded futures, holding current fixed for the same trained interface."""
    c, f = tokens
    assert c.shape[-2:] == (1, 128) and f.shape[-2:] == (12, 128)
    mask = module.attention_mask
    assert mask.shape == (13, 13) and mask.dtype == torch.bool
    assert not mask[1:, :].any() and not mask[0, 0] and mask[0, 1:].unique().numel() == 1
    blocked = bool(mask[0, 1])
    # Each object gets another real object's future tokens and keeps its own current.
    altered = f.roll(shifts=1, dims=1)
    assert not torch.equal(altered, f)
    current0, _ = module.refine_tokens(c.float(), f.float())
    current1, _ = module.refine_tokens(c.float(), altered.float())
    projection = module.current_output_projection
    if torch.count_nonzero(projection.weight) or torch.count_nonzero(projection.bias):
        raise ValueError('Expected zero production projection before the diagnostic')
    # All full-model comparisons have finished. Activate the same known nonzero
    # projection in both local probes; zero output would hide both graph topologies.
    projection.weight.copy_(
        torch.eye(*projection.weight.shape, device=c.device, dtype=projection.weight.dtype)
    )
    delta = (projection(current1) - projection(current0)).abs()
    changed = int(delta.gt(0).sum().item())
    assert torch.isfinite(delta).all() and (changed == 0 if blocked else changed > 0)
    return dict(
        masked_pairs=int(mask.sum().item()),
        blocked=blocked,
        token_shape=list(f.shape),
        future_replacement='roll real future token sets along object dimension by one',
        nonzero_probe_projection='rectangular identity after full-model comparisons',
        detection_residual_max_abs_change=delta.max().item(),
        changed_elements=changed,
    )


@torch.no_grad()
def exercise(cfg, state, batches, *, original=False, train=False, seed=0):
    model, initialization = initialize(cfg, state, original, seed)
    model.train(train)
    head = model.head
    det = head.det_head
    bank = det.instance_bank
    motion = head.motion_plan_head
    queue = motion.instance_queue
    joint = getattr(head, 'joint_refinement', None)
    snapshots, traces, aux = [], [], []
    events, current_out, local_tokens = [], [], []

    def count_method(stack, target, name, label, method=None):
        method = getattr(target, name) if method is None else method

        @wraps(method)
        def observed(*args, **kwargs):
            events.append(label)
            return method(*args, **kwargs)

        stack.enter_context(patch.object(target, name, new=observed))

    with ExitStack() as stack:
        for label, mod in (
            ('backbone', model.img_backbone),
            ('detector', det),
            ('final_det_refinement', det.layers[det.final_refinement]),
            ('motion_planning', motion),
        ):
            handle = mod.register_forward_pre_hook(lambda _, args, tag=label: events.append(tag))
            stack.callback(handle.remove)
        for name in ('get', 'update', 'cache', 'get_instance_id'):
            count_method(stack, bank, name, f'instance_bank.{name}')
        for name in ('get', 'prepare_motion', 'cache_motion', 'cache_planning'):
            count_method(stack, queue, name, f'instance_queue.{name}')
        # The reference detection/map sampler uses unpacked levels, whereas the
        # native queue always expects packed levels. Adapt its input for every arm.
        original_planning = queue.prepare_planning

        def prepare_planning(levels, mask, batch_size):
            return original_planning(feature_maps_format(levels), mask, batch_size)

        count_method(
            stack, queue, 'prepare_planning', 'instance_queue.prepare_planning', prepare_planning
        )
        def inspect_outputs(_, args, outputs):
            if train and joint is not None:
                coarse = outputs[2]['coarse']
                cls, reg = coarse['classification'][0], coarse['prediction'][0]
                assert cls.shape == (1, bank.num_anchor, 6)
                assert reg.shape == (1, bank.num_anchor, 6, 12, 2)
                assert reg.shape == outputs[2]['prediction'][-1].shape
            current_out.append(tensor_fields(outputs))

        stack.callback(head.register_forward_hook(inspect_outputs).remove)
        if joint is not None and not train:
            original_refine = joint.refine_tokens

            def capture(c, f):
                if not local_tokens:
                    local_tokens.extend([c[:, :16].detach().clone(), f[:, :16].detach().clone()])
                return original_refine(c, f)

            stack.enter_context(patch.object(joint, 'refine_tokens', new=capture))

        for batch in batches:
            events.clear()
            scattered = scatter(deepcopy(batch), [torch.cuda.current_device()])[0]
            output = model(**scattered)
            snapshot = current_out.pop()
            if train:
                if joint is not None:
                    if not (COARSE | NORMS).issubset(output):
                        raise ValueError(
                            f'Missing joint diagnostics: {(COARSE | NORMS) - output.keys()}'
                        )
                    aux.append({k: float(output[k].detach().item()) for k in sorted(COARSE | NORMS)})
                    assert all(math.isfinite(v) for v in aux[-1].values())
                    assert all(aux[-1][k] == 0 for k in NORMS)
                snapshot.update(
                    {
                        f'loss.{k}': v.detach().cpu()
                        for k, v in output.items()
                        if k not in COARSE | NORMS
                    }
                )
            else:
                snapshot['decoded.instance_ids'] = output[0]['img_bbox']['instance_ids'].detach().cpu()
            snapshots.append(snapshot)
            counts = Counter(events)
            for name in (
                'backbone',
                'detector',
                'final_det_refinement',
                'motion_planning',
                'instance_bank.get',
                'instance_bank.cache',
                'instance_bank.get_instance_id',
                'instance_queue.get',
                'instance_queue.prepare_motion',
                'instance_queue.prepare_planning',
                'instance_queue.cache_motion',
                'instance_queue.cache_planning',
            ):
                if counts[name] != 1:
                    raise AssertionError(f'{name} called {counts[name]} times')
            traces.append(
                dict(
                    events=list(events),
                    bank_history_valid=None if bank.mask is None else bool(bank.mask.item()),
                    ego_period=queue.ego_period.item(),
                    max_agent_period=queue.period.max().item(),
                )
            )
    assert traces[0]['ego_period'] == 1 and traces[1]['ego_period'] == 2
    assert traces[-1]['bank_history_valid'] is False and traces[-1]['ego_period'] == 1
    assert traces[-1]['max_agent_period'] == 1
    flow = routing(joint, local_tokens) if local_tokens else None
    return snapshots, traces, initialization, aux, flow


def real_frames(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    native = Config.fromfile('projects/configs/eb_pnp_v2/a_long.py')
    cfgs = {name: Config.fromfile(str(CONFIGS / f'{name}_long.py')) for name in ('a', 'uni', 'bi')}
    assert all(
        cfg.load_from == native.load_from and cfg.data.train.ann_file == native.data.train.ann_file
        for cfg in cfgs.values()
    )
    digest = native.single_gpu_stage2.stage2_sha256
    checkpoint, state = load_checkpoint_file(native.load_from, digest)
    del checkpoint
    batches, sequence = load_real_frames(native, 2, args.seed)
    report = dict(
        backend='grid_sample',
        device=torch.cuda.get_device_name(),
        samples=sequence,
        init_checkpoint=native.load_from,
        init_sha256=digest,
        seed=args.seed,
        results={},
    )
    initial = {}
    for train in (False, True):
        phase = 'train' if train else 'inference'
        truth, trace, init, _, _ = exercise(
            native, state, batches, original=True, train=train, seed=args.seed
        )
        report['results'][phase] = {'reference_temporal_trace': trace}
        for name, cfg in cfgs.items():
            out, calls, audit, aux, flow = exercise(cfg, state, batches, train=train, seed=args.seed)
            cond = compare(truth, out, rtol=0, atol=0)
            record = dict(comparison=cond, temporal_trace_matches=(trace == calls), coarse=aux)
            if flow:
                record['future_to_current_probe'] = flow
                assert flow['blocked'] == (name == 'uni')
            report['results'][phase][name] = record
            print(f'{phase} {name}: {cond}', flush=True)
            if not cond['passed'] or calls != trace:
                raise ValueError(f'{phase} {name} differs from original native path: {record}')
            if audit['torch_rng_sha256'] != init['torch_rng_sha256']:
                raise ValueError(f'{name}: module initialization changes the subsequent random stream')
            initial[name] = audit
    assert initial['uni'] == initial['bi'] and initial['uni']['added_trainable'] > 0
    assert initial['a']['added_trainable'] == 0
    report['initialization'] = {'J_uni_and_J_bi_identical': initial['uni'], 'A': initial['a']}
    report['passed'] = True
    return report


def smoke(args):
    cfgpath = CONFIGS / 'bi_smoke.py'
    cfg = Config.fromfile(str(cfgpath))
    model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    digest = sha256(args.checkpoint)
    checkpoint = load_strict_model(model, args.checkpoint, digest)
    meta = checkpoint['meta']
    state = meta[STATE]
    assert [
        state[k]
        for k in (
            'micro_iters',
            'successful_updates',
            'optimizer_attempts',
            'seen_samples',
            'cumulative_iters',
        )
    ] == [192, 4, 4, 192, 48]
    assert all(k in state['rng'] for k in ('python', 'numpy', 'torch', 'cuda'))
    assert 'sampler_skip' in state and meta['fp16']['loss_scaler']
    optimizer = build_optimizer(model, cfg.optimizer)
    optimizer.load_state_dict(checkpoint['optimizer'])
    new = {k: p for k, p in model.named_parameters() if k.startswith(PREFIX) and p.requires_grad}
    assert new and all(p in optimizer.state for p in new.values())
    report = json.loads(args.checkpoint.with_name('parameter_audit.json').read_text())
    changes = report['max_parameter_change']
    grads = report['sampled_max_abs_scaled_gradient']
    assert set(changes) == set(new) and set(grads).issubset(new)
    assert sum(p.numel() for p in new.values()) == report['new_trainable_parameters']
    groups = {}
    for name, p in new.items():
        group = name[len(PREFIX) :].split('.')[0]
        peak = grads.get(name, 0.0)
        update = changes[name]
        assert math.isfinite(peak) and math.isfinite(update)
        obs = groups.setdefault(group, dict(tensors=0, max_scaled_grad=0, max_update=0))
        obs['tensors'] += 1
        obs['max_scaled_grad'] = max(obs['max_scaled_grad'], peak)
        obs['max_update'] = max(obs['max_update'], update)
    assert all(g['max_scaled_grad'] > 0 and g['max_update'] > 0 for g in groups.values()), groups
    assert {'current_output_projection', 'future_output_projection', 'joint_block'}.issubset(groups)
    windows = sorted(args.checkpoint.parent.glob('*.log.json'))[-1]
    rows = [json.loads(line) for line in windows.read_text().splitlines()]
    train = [row for row in rows if row.get('mode') == 'train']
    assert train and max(row['iter'] for row in train) == 192
    required = COARSE | NORMS | {'loss'}
    for row in train:
        assert required.issubset(row)
        assert all(math.isfinite(v) for k, v in row.items() if 'loss' in k or k in required)
    assert all(any(row[k] > 0 for row in train) for k in COARSE | NORMS)
    return dict(
        passed=True,
        checkpoint=str(args.checkpoint),
        sha256=digest,
        config=str(cfgpath),
        config_sha256=sha256(cfgpath),
        model_strictly_reloaded=True,
        adamw_reloaded=True,
        amp_scale_and_rng_present=True,
        sampler_skip=state['sampler_skip'],
        microsteps=192,
        successful_updates=4,
        amp_skips=0,
        summary_by_joint_module=groups,
        parameter_audit_sha256=sha256(args.checkpoint.with_name('parameter_audit.json')),
        log=str(windows),
        log_sha256=sha256(windows),
        logged_windows=len(train),
        last_logged_losses={k: train[-1][k] for k in sorted(required)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('frames', 'smoke', 'combine'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint', type=Path, default=ENGINEERING / 'bi_smoke/iter_192.pth')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.mode == 'combine':
        out = args.out or Path('docs/research/pnp_joint_refinement_v1/engineering_report.json')
        result = {
            name: json.loads((ENGINEERING / f'{name}.json').read_text()) for name in ('frames', 'smoke')
        }
        result['passed'] = all(v['passed'] for v in result.values())
    else:
        out = args.out or ENGINEERING / f'{args.mode}.json'
        result = real_frames(args) if args.mode == 'frames' else smoke(args)
    assert result['passed']
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{args.mode}: passed, report {out}', flush=True)


if __name__ == '__main__':
    main()
