"""Replay the first S1 boundary with A0, using one model and an in-memory history snapshot."""
import copy
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.datasets import build_dataset, build_dataloader
from mmdet.models import build_detector

import projects.mmdet3d_plugin
from reproduction.checkpoints import load_strict_model, sha256
from reproduction.pnp_state_scene import SceneReset


def state_hash(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode() + b'\0')
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3])


def shape_check(output, encoded_box_dims):
    if len(output) != 1:
        raise ValueError("Expected a single real-frame result")
    values = output[0]["img_bbox"]
    shapes = {}
    for name, value in values.items():
        if isinstance(value, (list, np.ndarray)):
            value = torch.as_tensor(np.asarray(value))
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid decoded output {name}")
        shapes[name] = list(value.shape)
    n = shapes["scores_3d"][0]
    if (n <= 0 or shapes["boxes_3d"] != [n, encoded_box_dims - 1] or shapes["labels_3d"] != [n]
            or shapes["trajs_3d"] != [n, 6, 12, 2] or shapes["trajs_score"] != [n, 6]
            or shapes["final_planning"] != [6, 2] or shapes["planning"] != [3, 6, 6, 2]
            or shapes["vectors"] != [shapes["scores"][0], 20, 2]):
        raise ValueError(f"Unexpected prediction shapes: {shapes}")
    return shapes


def previous_sample(module):
    return module.metas["img_metas"][0]["token"] if module.metas is not None else None


def inspect_frame(model, batch, expected_history_token):
    record = {}
    with ExitStack() as stack:
        for name in ("det_head", "map_head"):
            head = getattr(model.module.head, name)
            bank = head.instance_bank
            record[name] = {"cached_token_before_get": previous_sample(bank), "attention_uses_cached_kv": []}

            def get(*args, original=bank.get, entry=record[name], **kwargs):
                result = original(*args, **kwargs)
                entry["cached_kv_returned"] = result[2] is not None and result[3] is not None
                return result

            def graph(index, *args, decoder=head, original=head.graph_model, entry=record[name], **kwargs):
                if decoder.operation_order[index] == "temp_gnn":
                    entry["attention_uses_cached_kv"].append(args[1] is not None and args[2] is not None)
                return original(index, *args, **kwargs)

            stack.enter_context(patch.object(bank, "get", get))
            stack.enter_context(patch.object(head, "graph_model", graph))

        queue = model.module.head.motion_plan_head.instance_queue
        def queue_get(*args, original=queue.get, **kwargs):
            record["motion_planning"] = {"cached_token_at_get": previous_sample(queue),
                                          "history_entries_at_get": len(queue.anchor_queue)}
            return original(*args, **kwargs)
        stack.enter_context(patch.object(queue, "get", queue_get))
        output = model(return_loss=False, rescale=True, **batch)
        record["finite_output_shapes"] = shape_check(output, model.module.head.det_head.instance_bank.anchor.shape[-1])

    expect = expected_history_token is not None
    for name in ("det_head", "map_head"):
        entry = record[name]
        uses = entry["attention_uses_cached_kv"]
        if (entry["cached_token_before_get"] != expected_history_token
                or entry["cached_kv_returned"] != expect or not uses or any(v != expect for v in uses)):
            raise ValueError(f"Unexpected temporal attention history: {name} {entry}")
    queue = record["motion_planning"]
    if queue["cached_token_at_get"] != expected_history_token or bool(queue["history_entries_at_get"]) != expect:
        raise ValueError(f"Unexpected motion history: {queue}")
    return record


@torch.no_grad()
def main():
    manifest = json.loads(Path("docs/research/pnp_result_diagnosis_v1/experiment_manifest.json").read_text())
    output_dir = Path("work_dirs/pnp_state_protocol_v1/probe")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "boundary_probe.json"
    if destination.exists():
        raise FileExistsError(f"Probe already completed: {destination}")
    config = manifest["official"]["inference_config"]
    if sha256(config["path"]) != config["sha256"]:
        raise ValueError("Official legacy config digest mismatch")
    cfg = Config.fromfile(config["path"])
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.work_dir = str(output_dir.resolve())
    cfg.data.test.pop("samples_per_gpu", None)
    cfg.data.test.test_mode = True
    if cfg.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True
    set_random_seed(0, deterministic=True)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    checkpoint = manifest["native_result_sources"]["A_official_0update"]["checkpoint"]
    release = load_strict_model(model, checkpoint["path"], checkpoint["sha256"])
    model.CLASSES = release.get("meta", {}).get("CLASSES", dataset.CLASSES)
    del release
    model = MMDataParallel(model.cuda().eval(), device_ids=[0])
    boundary = SceneReset(model.module, dataset)
    expected = [row["token"] for row in dataset.data_infos]
    if hashlib.sha256("\n".join(expected).encode()).hexdigest() != manifest["data"]["sample_sequence_sha256"]:
        raise ValueError("S1 order differs from the frozen stream")
    history_tokens = []
    probe = {}
    for index, batch in enumerate(loader):
        token, scene = boundary.identify(batch)
        if token != expected[index]:
            raise ValueError("Nonsequential probe input")
        if not history_tokens or scene == boundary.scene_for[history_tokens[0]]:
            model(return_loss=False, rescale=True, **batch)
            history_tokens.append(token)
        elif not probe:
            objects = list(boundary.components.values()) + [(obj, ("dn_metas",)) for obj in boundary.samplers.values()]
            snapshot = copy.deepcopy([{field: getattr(obj, field) for field in fields} for obj, fields in objects])
            state = rng_state()
            initial_hash = state_hash(model.module)
            legacy = inspect_frame(model, batch, history_tokens[-1])
            for (obj, _), fields in zip(objects, snapshot):
                for field, value in fields.items():
                    setattr(obj, field, value)
            restore_rng(state)
            if state_hash(model.module) != initial_hash:
                raise ValueError("Legacy branch changed model persistent state")
            # Prefix history is common to both policies in this first scene.
            boundary.previous_scene = boundary.scene_for[history_tokens[-1]]
            boundary.tokens = list(history_tokens)
            boundary.prepare(batch)
            if state_hash(model.module) != initial_hash:
                raise ValueError("Boundary reset changed a persistent model tensor")
            isolated = inspect_frame(model, batch, None)
            probe.update(first_scene=boundary.scene_for[history_tokens[0]], first_scene_frame_count=len(history_tokens),
                         first_scene_tokens=history_tokens, boundary_sample_token=token, boundary_scene_token=scene,
                         legacy=legacy, scene_reset=isolated, reset_event=boundary.events[-1],
                         initial_persistent_state_sha256=initial_hash, after_reset_persistent_state_sha256=initial_hash,
                         snapshot="Deep-copied runtime attributes of the two banks, motion/planning queue and DN caches; same frozen model and batch.",
                         rng_restored=["Python", "NumPy", "torch CPU", "torch CUDA"], checkpoint=checkpoint)
        else:
            if scene != probe["boundary_scene_token"]:
                raise ValueError("Expected second frame of the same new scene")
            boundary.prepare(batch)
            probe["next_within_scene"] = inspect_frame(model, batch, probe["boundary_sample_token"])
            probe["next_sample_token"] = token
            final_hash = state_hash(model.module)
            if final_hash != probe["initial_persistent_state_sha256"]:
                raise ValueError("Probe forwards changed persistent model state")
            probe["final_persistent_state_sha256"] = final_hash
            probe["full_s1_inferences"] = 0
            destination.write_text(json.dumps(probe, indent=2) + "\n")
            print(f"Verified {len(history_tokens)} prefix frames, both boundary paths and next frame: {destination}")
            return
    raise RuntimeError("First boundary plus successor not found")


if __name__ == "__main__":
    main()
