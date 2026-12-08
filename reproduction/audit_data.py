"""Check raw metadata, official splits and sensors before conversion."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils import splits


CAMERAS = {
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
}
MAPS = ("boston-seaport", "singapore-hollandvillage", "singapore-onenorth", "singapore-queenstown")


def table(directory, name):
    return json.loads((directory / f"{name}.json").read_text())


def audit(root, version, can_root):
    metadata = root / version
    scenes = table(metadata, "scene")
    scene_names = {row["token"]: row["name"] for row in scenes}
    sample_scenes = {row["token"]: scene_names[row["scene_token"]] for row in table(metadata, "sample")}
    required_splits = (splits.train, splits.val) if version == "v1.0-trainval" else (splits.mini_train, splits.mini_val)
    scene_counts = Counter(sample_scenes.values())
    missing = defaultdict(set)
    for name in sorted(set().union(*required_splits)):
        if name not in scene_counts:
            missing["scenes"].add(name)
    for scene in scenes:
        name = scene["name"]
        if scene_counts[name] != scene["nbr_samples"]:
            missing["scene_sample_count"].add(f"{name}: {scene_counts[name]} of {scene['nbr_samples']}")
    for loc in MAPS:
        path = root / "maps" / "expansion" / f"{loc}.json"
        if not path.is_file():
            missing["map_expansion"].add(str(path))
    for row in table(metadata, "map"):
        if not (root / row["filename"]).is_file():
            missing["map_raster"].add(row["filename"])

    can_blacklisted = []
    if (can_root / "can_bus").is_dir():
        can_api = NuScenesCanBus(dataroot=str(can_root))
        for name in sorted(scene_counts):
            if int(name.split("-")[-1]) in can_api.can_blacklist:
                can_blacklisted.append(name)
                continue
            for message in ("pose", "steeranglefeedback"):
                path = can_root / "can_bus" / f"{name}_{message}.json"
                if not path.is_file():
                    missing["can_bus"].add(str(path))
    else:
        missing["can_bus"].add(str(can_root / "can_bus"))

    channel = {row["token"]: row["channel"] for row in table(metadata, "sensor")}
    calibrated = {
        row["token"]: channel[row["sensor_token"]] for row in table(metadata, "calibrated_sensor")
    }
    lidar = {}
    lidar_keyframes = []
    seen = defaultdict(set)
    checked = defaultdict(set)
    for row in table(metadata, "sample_data"):
        sensor = calibrated[row["calibrated_sensor_token"]]
        if sensor == "LIDAR_TOP":
            lidar[row["token"]] = row
            if row["is_key_frame"]:
                lidar_keyframes.append(row)
        if row["is_key_frame"] and sensor in CAMERAS | {"LIDAR_TOP"}:
            seen[row["sample_token"]].add(sensor)
            checked[sensor].add(row["filename"])
    for row in lidar_keyframes:
        previous = row["prev"]
        for _ in range(10):
            if not previous:
                break
            row = lidar[previous]
            checked["lidar_sweeps"].add(row["filename"])
            previous = row["prev"]
    for sample_id in sample_scenes:
        for sensor in (CAMERAS | {"LIDAR_TOP"}) - seen[sample_id]:
            missing["sensor_metadata"].add(f"{sample_id}/{sensor}")
    for sensor, paths in checked.items():
        for path in paths:
            if not (root / path).is_file():
                missing[sensor].add(path)

    return {
        "root": str(root), "can_root": str(can_root), "version": version,
        "splits": {
            split: {"required_scenes": len(names), "scenes": sum(name in scene_counts for name in names),
                    "samples": sum(scene_counts[name] for name in names)}
            for split, names in zip(("train", "val"), required_splits)
        },
        "sensor_files_checked": {sensor: len(paths) for sensor, paths in sorted(checked.items())},
        "can_devkit_blacklist": can_blacklisted,
        "missing": {group: sorted(paths) for group, paths in sorted(missing.items())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("version", choices=("v1.0-mini", "v1.0-trainval"))
    parser.add_argument("--can-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.root, args.version, args.can_root or args.root)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        report = {"root": str(args.root), "version": args.version, "error": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({**report, "missing": {k: len(v) for k, v in report.get("missing", {}).items()}}, indent=2))
    raise SystemExit(bool(report.get("missing") or report.get("error")))
