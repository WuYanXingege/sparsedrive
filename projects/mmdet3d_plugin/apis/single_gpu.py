import math
import json
import random
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mmcv.runner import CheckpointHook, GradientCumulativeFp16OptimizerHook, HOOKS, Hook
from mmcv.runner.hooks.lr_updater import CosineAnnealingLrUpdaterHook


STATE_KEY = "sparsedrive_single_gpu"


@HOOKS.register_module()
class StudySampleTraceHook(Hook):
    """Record delivered samples rather than prefetch or sampler estimates."""

    def before_run(self, runner):
        self.path = Path(runner.work_dir) / 'sample_trace.jsonl'
        self.timestamps = None

    def before_train_iter(self, runner):
        head = runner.model.module.head
        head.study_microstep = runner.iter
        head.study_successful_updates = runner.meta[STATE_KEY]['successful_updates']

    def after_train_iter(self, runner):
        if self.timestamps is None:
            dataset = runner.data_loader._dataloader.dataset
            self.timestamps = {row['timestamp']: (row['token'], row['scene_token']) for row in dataset.data_infos}
        metas = runner.model.module.head.det_head.instance_bank.metas
        sample, scene = self.timestamps[round(metas['timestamp'].item() * 1e6)]
        record = dict(microstep=runner.iter + 1, sample_token=sample, scene_token=scene)
        condition = getattr(runner.model.module.head, 'study_intervention', None)
        if condition is not None:
            record['read_view'] = condition
        with self.path.open('a') as source:
            source.write(json.dumps(record, separators=(',', ':')) + '\n')


@HOOKS.register_module()
class EBParameterAuditHook(Hook):
    def __init__(self, parameter_prefix='head.belief_'):
        self.parameter_prefix = parameter_prefix

    def before_run(self, runner):
        model = runner.model.module
        optimizer_ids = {id(param) for group in runner.optimizer.param_groups for param in group['params']}
        self.parameters = {
            name: value for name, value in model.named_parameters()
            if name.startswith(self.parameter_prefix) and value.requires_grad
        }
        self.initial = {name: param.detach().cpu().clone() for name, param in self.parameters.items()}
        self.sample_grad = False
        self.max_abs_gradient = {}
        self.handles = []
        for name, param in self.parameters.items():
            if id(param) not in optimizer_ids:
                raise RuntimeError(f'Parameter missing from optimizer: {name}')
            self.handles.append(param.register_hook(self.record_gradient(name)))

    def record_gradient(self, name):
        def observe(grad):
            if self.sample_grad:
                peak = grad.detach().abs().amax().item()
                if math.isfinite(peak):
                    self.max_abs_gradient[name] = max(self.max_abs_gradient.get(name, 0), peak)
        return observe

    def before_train_iter(self, runner):
        cumulative = runner.meta[STATE_KEY]['cumulative_iters']
        self.sample_grad = runner.iter % cumulative in (0, cumulative - 1)

    def after_run(self, runner):
        for handle in self.handles:
            handle.remove()
        updated = {
            name: (param.detach().cpu() - self.initial[name]).abs().max().item()
            for name, param in self.parameters.items()
        }
        summary = dict(
            new_trainable_parameters=sum(p.numel() for p in self.parameters.values()),
            total_trainable_parameters=sum(p.numel() for p in runner.model.parameters() if p.requires_grad),
            max_parameter_change=updated,
            sampled_max_abs_scaled_gradient=self.max_abs_gradient,
            successful_updates=runner.meta[STATE_KEY]['successful_updates'],
            micro_iters=runner.meta[STATE_KEY]['micro_iters'],
        )
        (Path(runner.work_dir) / 'parameter_audit.json').write_text(json.dumps(summary, indent=2) + '\n')


@HOOKS.register_module()
class SingleGpuAmpHook(GradientCumulativeFp16OptimizerHook):
    """Keep MMCV's FP16 regions and record actual AdamW steps."""

    def before_run(self, runner):
        super().before_run(runner)
        runner.optimizer.zero_grad(set_to_none=True)
        self.state = runner.meta[STATE_KEY]
        self.step_handle = runner.optimizer.register_step_post_hook(
            self._record_optimizer_step
        )

    def _record_optimizer_step(self, optimizer, args, kwargs):
        self.state["successful_updates"] += 1

    def after_train_iter(self, runner):
        successful_before = self.state["successful_updates"]
        super().after_train_iter(runner)
        self.state["micro_iters"] += 1
        self.state["seen_samples"] += runner.outputs["num_samples"]
        end_of_window = self.every_n_iters(
            runner, self.cumulative_iters
        ) or self.is_last_iter(runner)
        if not end_of_window:
            return

        self.state["optimizer_attempts"] += 1
        skipped = self.state["successful_updates"] == successful_before
        runner.logger.info(
            "AMP micro_iter=%d optimizer_attempt=%d successful_updates=%d "
            "seen_samples=%d lr=%s amp_scale=%g skipped=%d",
            self.state["micro_iters"],
            self.state["optimizer_attempts"],
            self.state["successful_updates"],
            self.state["seen_samples"],
            sorted(set(runner.current_lr())),
            self.loss_scaler.get_scale(),
            skipped,
        )

    def after_run(self, runner):
        self.step_handle.remove()


@HOOKS.register_module()
class UpdateCosineAnnealingLrUpdaterHook(CosineAnnealingLrUpdaterHook):
    """Use the official cosine and warmup curves on the optimizer clock."""

    def before_run(self, runner):
        super().before_run(runner)
        self.last_update = None

    def before_train_iter(self, runner):
        state = runner.meta[STATE_KEY]
        update = state["successful_updates"]
        if self.last_update == update:
            return
        progress = SimpleNamespace(
            optimizer=runner.optimizer,
            iter=update,
            max_iters=math.ceil(runner.max_iters / state["cumulative_iters"]),
        )
        super().before_train_iter(progress)
        self.last_update = update


def capture_rng_state():
    numpy_state = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        torch=torch.random.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_rng_state(state):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.random.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


@HOOKS.register_module()
class SingleGpuCheckpointHook(CheckpointHook):
    def _save_checkpoint(self, runner):
        started = time.monotonic()
        state = runner.meta[STATE_KEY]
        state["rng"] = capture_rng_state()
        try:
            super()._save_checkpoint(runner)
        finally:
            state.pop("rng")
        runner.logger.info(
            "Checkpoint I/O micro_iter=%d elapsed_s=%.3f",
            runner.iter + 1, time.monotonic() - started,
        )


@HOOKS.register_module()
class SingleGpuTrainingAuditHook(Hook):
    """Probe a real motion regression target and the live temporal masks."""

    def before_run(self, runner):
        self.head = runner.model.module.head
        det_head = self.head.det_head
        norm_index = len(det_head.operation_order) - 1 - det_head.operation_order[::-1].index("norm")
        self.probe_parameter = det_head.layers[norm_index].weight
        self.probe_name = f"head.det_head.layers.{norm_index}.weight"
        self.feature = self.loss = None
        self.probed = False
        self.timeline = None
        self.last_timestamp = None
        self.last_sample = None
        self.last_motion = None
        self.continuous = self.interrupted = self.cross_scene = 0
        self.handles = [
            self.head.register_forward_hook(self._capture_current_feature),
            self.head.motion_plan_head.motion_loss_reg.register_forward_hook(
                self._capture_motion_loss, with_kwargs=True
            ),
        ]

    def _capture_current_feature(self, module, args, output):
        self.feature = output[0]["instance_feature"]

    def _capture_motion_loss(self, module, args, kwargs, output):
        if kwargs["weight"].any().item():
            self.loss = output if self.loss is None else self.loss + output

    def after_train_iter(self, runner):
        if self.loss is not None and not self.probed:
            gradients = torch.autograd.grad(
                self.loss, (self.feature, self.probe_parameter), retain_graph=True
            )
            norms = []
            for gradient in gradients:
                if not torch.isfinite(gradient).all():
                    raise RuntimeError("Nonfinite motion-only gradient")
                norms.append(torch.linalg.vector_norm(gradient.float()).item())
            if not all(norm > 0 for norm in norms):
                raise RuntimeError(f"Zero motion-only gradient on a weighted target: {norms}")
            runner.logger.info(
                "Motion gradient audit: micro_iter=%d loss=%g det_feature_norm=%g "
                "parameter=%s param_grad_norm=%g",
                runner.iter + 1, self.loss.item(), norms[0], self.probe_name, norms[1],
            )
            self.probed = True
            for handle in self.handles:
                handle.remove()
        self.feature = self.loss = None

        det = self.head.det_head.instance_bank
        scene_time = det.metas["timestamp"].item()
        queue = self.head.motion_plan_head.instance_queue
        if self.timeline is None:
            dataset = runner.data_loader._dataloader.dataset
            self.timeline = {}
            scene = None
            for index, info in enumerate(dataset.data_infos):
                if scene is None or not info["sweeps"]:
                    scene = info["token"]
                self.timeline[info["timestamp"]] = (
                    index, dataset.flag[index], info.get("scene_token", scene)
                )
        sample = self.timeline[round(scene_time * 1e6)]
        if self.last_timestamp is not None:
            interval = scene_time - self.last_timestamp
            valid_history = abs(interval) <= det.max_time_interval
            if det.mask.item() != valid_history:
                raise RuntimeError("Detection history mask disagrees with the configured time gate")
            last_index, last_group, last_scene = self.last_sample
            index, group, scene = sample
            if group == last_group and interval > 0 and index != last_index + 1:
                raise RuntimeError("The temporal sampler skipped a frame within a sequence group")
            if scene != last_scene:
                self.cross_scene += 1
            if valid_history:
                self.continuous += 1
            else:
                self.interrupted += 1
                if queue.ego_period.item() != 1:
                    raise RuntimeError("Ego history period was not reset after a time discontinuity")
                runner.logger.info(
                    "Temporal audit: micro_iter=%d timestamp_gap_s=%g ego_period=1",
                    runner.iter + 1, interval,
                )
            previous_ids, previous_confidence, previous_period = self.last_motion
            match = queue.prev_instance_id[..., None] == previous_ids[:, None]
            match &= previous_confidence[:, None] > queue.tracking_threshold
            aligned_period = (match * previous_period[:, None]).sum(dim=2) + 1
            if not torch.equal(queue.period, aligned_period.clamp(max=queue.queue_length)):
                raise RuntimeError("Motion history period disagrees with the cached instance IDs")
        self.last_timestamp = scene_time
        self.last_sample = sample
        self.last_motion = queue.prev_instance_id, queue.prev_confidence, queue.period
        if det.cached_feature.requires_grad or any(
            feature.requires_grad for feature in queue.instance_feature_queue
        ):
            raise RuntimeError("Temporal feature cache retained a computation graph")

    def after_run(self, runner):
        for handle in self.handles:
            handle.remove()
        runner.logger.info(
            "Temporal audit: continued_intervals=%d discontinuities=%d cross_scene=%d "
            "motion_gradient_probed=%s",
            self.continuous, self.interrupted, self.cross_scene, self.probed,
        )
        if not (self.probed and self.continuous and self.interrupted and self.cross_scene):
            raise RuntimeError("The smoke run did not cover the motion and temporal probes")


@HOOKS.register_module()
class SingleGpuTrainingBenchmarkHook(Hook):
    """Time the live training loop after AMP and optimizer warmup."""

    def __init__(self, warmup):
        self.warmup = warmup

    def before_run(self, runner):
        self.data_wait = 0.0
        self.gpu_used = 0
        self.start = None

    def before_train_iter(self, runner):
        if self.start is not None:
            self.data_wait += time.monotonic() - self.last_end

    def after_train_iter(self, runner):
        micro_iter = runner.iter + 1
        if micro_iter == self.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.start = self.last_end = time.monotonic()
            return
        if self.start is None:
            return

        free, total = torch.cuda.mem_get_info()
        self.gpu_used = max(total - free, self.gpu_used)
        self.last_end = time.monotonic()
        if not self.is_last_iter(runner):
            return

        torch.cuda.synchronize()
        elapsed = time.monotonic() - self.start
        samples = micro_iter - self.warmup
        runner.logger.info(
            "Benchmark warmup=%d samples=%d elapsed_s=%.3f samples_per_s=%.3f "
            "dataloader_wait_s=%.3f peak_allocated_mib=%.2f peak_reserved_mib=%.2f "
            "gpu_used_mib_sampled=%.2f trainer_peak_rss_mib=%.2f",
            self.warmup, samples, elapsed, samples / elapsed, self.data_wait,
            torch.cuda.max_memory_allocated() / 2**20,
            torch.cuda.max_memory_reserved() / 2**20,
            self.gpu_used / 2**20,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )


def prepare_single_gpu_training(runner, cfg, loader):
    """Load verified Stage 1 weights or resume this single-GPU protocol."""
    from reproduction.checkpoints import load_checkpoint_file

    sampler = loader.batch_sampler
    cumulative_iters = cfg.optimizer_config.cumulative_iters
    state = dict(
        micro_iters=0,
        seen_samples=0,
        optimizer_attempts=0,
        successful_updates=0,
        cumulative_iters=cumulative_iters,
        max_iters=runner.max_iters,
        sampler_skip=0,
        seed=sampler.seed,
    )
    runner.meta[STATE_KEY] = state
    checkpoint_path = cfg.resume_from or cfg.load_from
    if not checkpoint_path:
        raise ValueError("The single-GPU Stage 2 run requires a checkpoint")

    initialization = cfg.single_gpu_stage2.get("initialization", "stage1")
    if initialization not in ("stage1", "stage2"):
        raise ValueError(f"Unsupported initialization {initialization}")
    trusted_sha256 = None if cfg.resume_from else cfg.single_gpu_stage2.get(f"{initialization}_sha256")
    checkpoint, state_dict = load_checkpoint_file(checkpoint_path, trusted_sha256)
    model = runner.model.module

    if not cfg.resume_from:
        model_keys = set(model.state_dict())
        new_prefixes = tuple(cfg.single_gpu_stage2.get("new_state_prefixes", ("head.belief_",)))
        if initialization == "stage1":
            new_prefixes += ("head.motion_plan_head.",)
        expected_missing = {key for key in model_keys if key.startswith(new_prefixes)}
        missing = model_keys - state_dict.keys()
        unexpected = state_dict.keys() - model_keys
        if missing != expected_missing or unexpected:
            raise RuntimeError(
                f"{initialization} key mismatch: other missing={sorted(missing - expected_missing)}, "
                f"unexpectedly initialized keys={sorted(expected_missing - missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        model.load_state_dict(state_dict, strict=False)
        if "new_state_prefixes" in cfg.single_gpu_stage2:
            counts = {}
            for key in state_dict:
                parts = key.split(".")
                name = ".".join(parts[:2]) if parts[0] == "head" else parts[0]
                counts[name] = counts.get(name, 0) + 1
            evidence = dict(checkpoint=str(checkpoint_path), sha256=trusted_sha256,
                            loaded_native_tensors=counts, allowed_missing=sorted(missing),
                            unexpected=sorted(unexpected))
            (Path(runner.work_dir) / "initialization.json").write_text(
                json.dumps(evidence, indent=2) + "\n")
        runner.logger.info(
            "Loaded %s checkpoint %s with %d matched tensors. Initialized %d new tensors: %s",
            initialization, checkpoint_path, len(state_dict), len(missing), sorted(missing),
        )
        return

    metadata = checkpoint["meta"]
    saved = metadata[STATE_KEY]
    for name in ("cumulative_iters", "max_iters", "seed"):
        if saved[name] != state[name]:
            raise ValueError(
                f"Resume changes {name} from {saved[name]} to {state[name]}"
            )
    completed = saved["micro_iters"]
    if completed != runner.max_iters and completed % cumulative_iters:
        raise ValueError(f"Checkpoint cuts an accumulation window at {completed}")
    model.load_state_dict(state_dict, strict=True)
    runner.optimizer.load_state_dict(checkpoint["optimizer"])
    runner.meta["fp16"] = metadata["fp16"]
    runner.meta[STATE_KEY] = saved
    # MMCV 1.x writes its iteration index before it increments after the hooks.
    runner._iter = completed
    runner._inner_iter = completed
    # The runner's JSON logger receives live metadata before training.
    restore_rng_state(saved.pop("rng"))
    if completed < runner.max_iters:
        skipped = sampler.seek_to_next_group(completed + saved["sampler_skip"])
        saved["sampler_skip"] += skipped
        runner.logger.info(
            "Resumed from %s at micro_iter=%d, successful_updates=%d. "
            "Started a fresh sequence group with empty model caches; "
            "skipped %d remaining frames (%d skipped across resumes). "
            "Worker and prefetch state are recreated.",
            checkpoint_path, completed, saved["successful_updates"], skipped,
            saved["sampler_skip"],
        )
