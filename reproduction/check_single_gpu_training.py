"""Check the actual MMCV AMP hook, LR clock, and sampler on isolated inputs."""

import importlib.util
import json
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import IterBasedRunner


REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "projects/mmdet3d_plugin"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_configs():
    configs = REPO / "projects/configs"
    official = Config.fromfile(configs / "sparsedrive_small_stage2.py")
    single = Config.fromfile(configs / "sparsedrive_small_stage2_single.py")
    mini = Config.fromfile(configs / "sparsedrive_small_stage2_single_mini.py")
    for name in ("single_smoke", "single_mini_smoke"):
        smoke = Config.fromfile(configs / f"sparsedrive_small_stage2_{name}.py")
        assert smoke.data.samples_per_gpu == smoke.optimizer_config.cumulative_iters == 1
        assert smoke.runner.max_iters == 50
        assert smoke.custom_hooks[0].type == "SingleGpuTrainingAuditHook"
    assert single.model.img_backbone.pretrained == "ckpt/resnet50-19c8e357-weights-only.pth"
    single.model.img_backbone.pretrained = official.model.img_backbone.pretrained
    assert official.model == single.model
    assert official.optimizer == single.optimizer
    assert official.data.train == single.data.train
    assert official.runner.max_iters == 5860
    assert single.runner.max_iters == 281280
    assert single.lr_config.warmup_iters * single.accumulation == 24000
    for split in ("train", "val", "test"):
        assert mini.data[split].version == "v1.0-mini"
        assert mini.data[split].data_root == "data/nuscenes-mini/"
        assert mini.data[split].ann_file.startswith("data/infos/mini/")
    for split in ("val", "test"):
        assert mini.data[split].eval_config.version == "v1.0-mini"
        assert mini.data[split].eval_config.data_root == "data/nuscenes-mini/"
        assert mini.data[split].eval_config.ann_file == mini.data[split].ann_file
    print("PASS configs: official model, training pipeline and AdamW preserved")


class SampleGroups:
    flag = np.asarray([0, 0, 1, 1, 1, 2, 2, 2, 2])
    keep_consistent_seq_aug = True

    def get_augmentation(self):
        return None

    def __len__(self):
        return len(self.flag)


def check_sampler():
    module = load_file(
        "group_sampler_check", PLUGIN / "datasets/samplers/group_in_batch_sampler.py"
    )
    dataset = SampleGroups()
    sample_rng = module.GroupInBatchSampler(dataset, seed=5)
    iterator = iter(sample_rng)
    reference = [next(iterator)[0]["idx"] for _ in range(20)]
    for completed in (0, 1, 2, 3, 7, 11):
        restarted = module.GroupInBatchSampler(dataset, seed=5)
        skipped = restarted.seek_to_next_group(completed)
        expected = reference[completed + skipped]
        assert next(iter(restarted))[0]["idx"] == expected
        assert expected == 0 or dataset.flag[expected] != dataset.flag[expected - 1]
    print("PASS sampler: resumed stream preserves group order and starts at a group boundary")
    return module


def check_amp(samplers, work_dir):
    hooks = load_file("single_gpu_amp_check", PLUGIN / "apis/single_gpu.py")
    parameter = torch.nn.Parameter(torch.tensor(1.0, device="cuda"))
    model = MMDataParallel(torch.nn.ParameterList([parameter]))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    logger = logging.getLogger("single-gpu-amp-check")
    state = dict(
        micro_iters=0, seen_samples=0, optimizer_attempts=0,
        successful_updates=0, cumulative_iters=2, max_iters=5, seed=5,
        sampler_skip=0,
    )
    runner = IterBasedRunner(
        model=model, optimizer=optimizer, meta={hooks.STATE_KEY: state},
        logger=logger, work_dir=work_dir, max_iters=5,
    )
    amp = hooks.SingleGpuAmpHook(
        cumulative_iters=2, loss_scale=dict(init_scale=32.0),
        grad_clip=dict(max_norm=3.0, norm_type=2), distributed=False,
    )
    schedule = hooks.UpdateCosineAnnealingLrUpdaterHook(
        by_epoch=False, warmup="linear", warmup_iters=2, warmup_ratio=0.5,
        min_lr_ratio=0.1,
    )
    schedule.before_run(runner)
    amp.before_run(runner)
    save = hooks.SingleGpuCheckpointHook(by_epoch=False, interval=2, create_symlink=False)
    save.before_run(runner)
    values, lrs = [], []
    for index, target in enumerate((1.0, 3.0, float("inf"), 3.0, 5.0)):
        runner._iter = index
        schedule.before_train_iter(runner)
        lrs.extend(runner.current_lr())
        runner.outputs = dict(loss=target * parameter, num_samples=1)
        amp.after_train_iter(runner)
        values.append(float(parameter.detach()))
        if index == 1:
            save.after_train_iter(runner)
            json.dumps(runner.meta)
    amp.after_run(runner)
    torch.testing.assert_close(
        torch.tensor(values),
        torch.tensor([1.0, 0.9, 0.9, 0.9, 0.9 - (0.9 * 2.0 + 3.0) * lrs[-1]]),
    )
    assert lrs[0] == lrs[1] == 0.05
    assert lrs[2] == lrs[3] == lrs[4]
    assert math.isclose(lrs[4], (0.01 + 0.09 * 0.75) * 0.75)
    assert state["optimizer_attempts"] == 3
    assert state["successful_updates"] == 2
    assert state["micro_iters"] == state["seen_samples"] == 5
    assert runner.meta["fp16"]["loss_scaler"]["scale"] == 16.0
    before_rng = hooks.capture_rng_state()
    expected = torch.rand(8, device="cuda")
    hooks.restore_rng_state(before_rng)
    torch.testing.assert_close(torch.rand(8, device="cuda"), expected)
    print("PASS CUDA AMP: accumulation, tail, clipping, overflow, LR clock and RNG")

    fresh_parameter = torch.nn.Parameter(torch.tensor(5.0, device="cuda"))
    fresh_model = MMDataParallel(torch.nn.ParameterList([fresh_parameter]))
    fresh_optimizer = torch.optim.SGD(fresh_model.parameters(), lr=0.1, momentum=0.9)
    fresh_runner = IterBasedRunner(
        model=fresh_model, optimizer=fresh_optimizer, meta={},
        logger=logger, work_dir=work_dir, max_iters=5,
    )
    saved_cfg = SimpleNamespace(
        resume_from=str(Path(work_dir) / "iter_2.pth"),
        optimizer_config=SimpleNamespace(cumulative_iters=2),
    )
    loader = SimpleNamespace(batch_sampler=samplers.GroupInBatchSampler(SampleGroups(), seed=5))
    hooks.prepare_single_gpu_training(fresh_runner, saved_cfg, loader)
    assert fresh_runner.iter == 2
    assert fresh_runner.meta[hooks.STATE_KEY]["successful_updates"] == 1
    assert fresh_runner.meta["fp16"]["loss_scaler"]["scale"] == 32.0
    json.dumps(fresh_runner.meta)
    schedule.before_run(fresh_runner)
    schedule.before_train_iter(fresh_runner)
    assert fresh_runner.current_lr() == [lrs[2]]
    torch.testing.assert_close(fresh_parameter.detach().cpu(), torch.tensor(0.9))
    momentum = fresh_optimizer.state[fresh_parameter]["momentum_buffer"]
    torch.testing.assert_close(momentum.cpu(), torch.tensor(2.0))
    print("PASS checkpoint: restored weights, optimizer, scaler, counters and group cursor")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}")
    check_configs()
    samplers = check_sampler()
    with TemporaryDirectory(prefix="sparsedrive-single-gpu-test-") as work_dir:
        check_amp(samplers, work_dir)
