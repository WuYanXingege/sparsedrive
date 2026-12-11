"""Check raw and converted scene-complete nuScenes trainval subset data."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle

import numpy as np
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils import splits

from build_nuscenes_keyframe_subset import CHANNELS, read_rows
from eval_nuscenes_keyframe_subset import HOLDOUT_SCOPE, sha256, verify_split


def nearest(rows, timestamps, timestamp):
    index = bisect_left(timestamps, timestamp)
    if index == len(rows) or (index and timestamp - timestamps[index - 1] < timestamps[index] - timestamp):
        index -= 1
    return rows[index]


def audit(args):
    selection = json.loads(args.manifest.read_text())
    val_only = selection["scope"] == HOLDOUT_SCOPE
    if val_only and (selection["splits"]["train"]["scenes"] or selection["splits"]["train"]["sample_count"]):
        raise ValueError("A recording holdout must have an empty training split")
    metadata = args.dataset / selection["version"]
    samples = {row["token"]: row for row in read_rows(metadata / "sample.json")}
    scene_names = {scene["token"]: scene["name"] for scene in read_rows(metadata / "scene.json")}
    expected_scenes = {scene["token"]: scene["name"] for part in selection["splits"].values()
                       for scene in part["scenes"]}
    assert scene_names == expected_scenes
    expected_samples = {token: scene["token"] for part in selection["splits"].values()
                        for scene in part["scenes"] for token in scene["sample_tokens"]}
    assert {token: item["scene_token"] for token, item in samples.items()} == expected_samples
    for token, item in samples.items():
        for direction, inverse in (("prev", "next"), ("next", "prev")):
            if item[direction]:
                other = samples[item[direction]]
                assert other["scene_token"] == item["scene_token"] and other[inverse] == token

    sensor_paths = defaultdict(dict)
    payload_bytes = Counter()
    for row in read_rows(metadata / "sample_data.json"):
        filename = Path(row["filename"])
        if not row["is_key_frame"] or filename.parts[1] not in CHANNELS:
            continue
        assert filename.parts[0] == "samples" and row["sample_token"] in samples
        channel = filename.parts[1]
        assert channel not in sensor_paths[row["sample_token"]]
        sensor_paths[row["sample_token"]][channel] = args.dataset / filename
        path = args.dataset / filename
        size = path.stat().st_size
        assert size > 0, f"Empty keyframe: {path}"
        if channel == "LIDAR_TOP":
            assert size % (5 * 4) == 0, f"Malformed LiDAR keyframe: {path}"
        else:
            with path.open("rb") as image:
                assert image.read(2) == b"\xff\xd8", f"Malformed JPEG keyframe: {path}"
        payload_bytes[channel] += size
    assert sensor_paths.keys() == samples.keys()
    assert all(paths.keys() == CHANNELS for paths in sensor_paths.values())

    can = NuScenesCanBus(str(args.dataset))
    messages = {}
    for scene in scene_names.values():
        pose = can.get_messages(scene, "pose")
        steer = can.get_messages(scene, "steeranglefeedback")
        assert pose and steer
        pose_times = [row["utime"] for row in pose]
        steer_times = [row["utime"] for row in steer]
        assert sorted(pose_times) == pose_times and sorted(steer_times) == steer_times
        messages[scene] = (pose, pose_times, steer, steer_times)

    verify_split(args.dataset, args.infos / "nuscenes_infos_val.pkl", selection)
    result = {"scope": selection["scope"], "version": selection["version"],
              "keyframes": len(samples), "keyframe_sensor_files": len(samples) * len(CHANNELS),
              "keyframe_bytes_by_channel": dict(payload_bytes), "keyframe_bytes": sum(payload_bytes.values()),
              "can_scenes": len(messages), "splits": {}}
    for split, names in (("train", splits.train), ("val", splits.val)):
        part = selection["splits"][split]
        assert all(scene["name"] in names for scene in part["scenes"])
        expected_tokens = {token for scene in part["scenes"] for token in scene["sample_tokens"]}
        info_path = args.infos / f"nuscenes_infos_{split}.pkl"
        with info_path.open("rb") as source:
            # This is the local output of SparseDrive's original converter.
            converted = pickle.load(source)
        assert converted["metadata"]["version"] == selection["version"]
        assert len(converted["infos"]) == part["sample_count"] == len(expected_tokens)
        assert {info["token"] for info in converted["infos"]} == expected_tokens
        if split == "train" and val_only:
            result["splits"][split] = {"sample_count": 0, "infos_sha256": sha256(info_path)}
            continue
        counts = Counter()
        for item in converted["infos"]:
            sample = samples[item["token"]]
            assert item["scene_token"] == sample["scene_token"] and item["timestamp"] == sample["timestamp"]
            assert bool(item["sweeps"]) == bool(sample["prev"]) and len(item["sweeps"]) <= 10
            paths = sensor_paths[item["token"]]
            assert Path(item["lidar_path"]).resolve() == paths["LIDAR_TOP"].resolve()
            assert item["cams"].keys() == CHANNELS - {"LIDAR_TOP"}
            for camera, values in item["cams"].items():
                assert Path(values["data_path"]).resolve() == paths[camera].resolve()
            scene = scene_names[item["scene_token"]]
            pose_rows, pose_times, steer_rows, steer_times = messages[scene]
            pose = nearest(pose_rows, pose_times, sample["timestamp"])
            steer = nearest(steer_rows, steer_times, sample["timestamp"])
            expected = np.asarray(pose["accel"] + pose["rotation_rate"] + pose["vel"] + [steer["value"]], dtype=np.float32)
            np.testing.assert_array_equal(item["ego_status"], expected)
            assert np.isfinite(item["ego_status"]).all()
            assert item["gt_ego_fut_trajs"].shape == (6, 2)
            assert item["gt_agent_fut_trajs"].shape[1:] == (12, 2)
            counts["frames_with_objects"] += bool(len(item["gt_boxes"]))
            counts["frames_with_agent_future"] += bool(np.any(item["gt_agent_fut_masks"]))
            counts["frames_with_ego_future"] += bool(np.any(item["gt_ego_fut_masks"]))
            counts["frames_with_map_vectors"] += any(len(vectors) for vectors in item["map_annos"].values())
            counts["frames_with_nonzero_ego_status"] += bool(np.any(item["ego_status"]))
            counts["frames_with_verified_CAN_values"] += 1
        assert all(counts.values()), f"Missing joint supervision in {split}"
        result["splits"][split] = {"sample_count": len(expected_tokens), "infos_sha256": sha256(info_path), **counts}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encoded = json.dumps(audit(args), indent=2) + "\n"
    args.output.write_text(encoded)
    print(encoded, end="", flush=True)


if __name__ == "__main__":
    main()
