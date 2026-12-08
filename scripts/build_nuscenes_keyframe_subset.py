"""Plan complete official scenes from local nuScenes keyframe archive inventories."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils import splits


CHANNELS = {
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK",
    "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "LIDAR_TOP",
}
GLOBAL_TABLES = ("attribute", "calibrated_sensor", "category", "instance",
                 "log", "map", "sensor", "visibility")


def read_rows(path):
    """Stream a top-level JSON array one record at a time."""
    decoder = json.JSONDecoder()
    with path.open() as source:
        buffer = ""
        offset = 0

        def next_symbol():
            nonlocal buffer, offset
            while True:
                while offset < len(buffer) and buffer[offset].isspace():
                    offset += 1
                if offset < len(buffer):
                    return buffer[offset]
                buffer = source.read(1024**2)
                offset = 0
                if not buffer:
                    raise ValueError(f"Unexpected end of JSON array: {path}")

        if next_symbol() != "[":
            raise ValueError(f"Expected a JSON array: {path}")
        offset += 1
        while next_symbol() != "]":
            while True:
                try:
                    row, offset = decoder.raw_decode(buffer, offset)
                    break
                except json.JSONDecodeError:
                    more = source.read(1024**2)
                    if not more:
                        raise
                    buffer = buffer[offset:] + more
                    offset = 0
            yield row
            separator = next_symbol()
            if separator == "]":
                return
            if separator != ",":
                raise ValueError(f"Invalid array separator: {path}")
            offset += 1


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_inventories(inventories):
    files = {}
    for listing in inventories:
        for line in listing.read_text().splitlines():
            member = Path(line.removeprefix("./"))
            if (len(member.parts) != 3 or member.parts[0] != "samples"
                    or member.parts[1] not in CHANNELS or member.name in (".", "..")):
                continue
            files.setdefault(member.as_posix(), (listing.name, line))
    return files


def choose_scenes(scenes, samples, indexes, seed, limit, gap_us):
    """Order by seeded strata, retaining the timestamp ordering required by the baseline."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for scene in sorted(scenes, key=lambda item: item["name"]):
        description = scene["description"].lower()
        location = indexes[scene["log_token"]]["location"]
        key = (location, "night" in description, "rain" in description)
        group = samples[scene["token"]]
        first, last = group[0]["timestamp"], group[-1]["timestamp"]
        strata[key].append((scene, first, last))
    for group in strata.values():
        rng.shuffle(group)

    selected = []
    intervals = []
    rejected = []
    strata_keys = sorted(strata)
    rng.shuffle(strata_keys)
    while any(strata.values()) and (limit is None or len(selected) < limit):
        for key in strata_keys:
            if not strata[key]:
                continue
            scene, first, last = strata[key].pop()
            if not all(last + gap_us < start or first > stop + gap_us for start, stop in intervals):
                rejected.append(scene["name"])
                continue
            selected.append(scene)
            intervals.append((first, last))
            if limit is not None and len(selected) == limit:
                break
    return sorted(selected, key=lambda item: item["name"]), sorted(rejected)


def build(args):
    metadata = args.metadata
    output = args.dataset
    manifests = args.manifests
    if output.exists() or manifests.exists():
        raise FileExistsError("Choose fresh dataset and manifest directories")

    def table(name):
        return read_rows(metadata / f"{name}.json")

    files = load_inventories(args.inventories)
    can_index = json.loads(args.can_index.read_text())["scenes"]
    can_scenes = {name for name, counts in can_index.items()
                  if {"pose", "steeranglefeedback"} <= counts.keys()}
    blacklist = NuScenesCanBus(str(args.map_root)).can_blacklist
    exclude = set(splits.mini_train) | set(splits.mini_val) | set(args.exclude_scene)
    split_names = {scene: split for split, names in (("train", splits.train), ("val", splits.val))
                   for scene in names}
    logs = {row["token"]: row for row in table("log")}
    scene_rows = list(table("scene"))
    candidates = {row["token"]: row for row in scene_rows
                  if row["name"] in split_names and row["name"] in can_scenes
                  and row["name"] not in exclude and int(row["name"][-4:]) not in blacklist}
    samples = defaultdict(list)
    unique_samples = set()
    for row in table("sample"):
        if row["scene_token"] in candidates:
            samples[row["scene_token"]].append(row)
            unique_samples.add(row["token"])
    for group in samples.values():
        group.sort(key=lambda item: item["timestamp"])

    coverage = defaultdict(dict)
    for row in table("sample_data"):
        if not row["is_key_frame"] or row["sample_token"] not in unique_samples or row["filename"] not in files:
            continue
        channel = row["filename"].split("/")[1]
        coverage[row["sample_token"]][channel] = row["filename"]
    complete = defaultdict(list)
    for token, scene in candidates.items():
        group = samples[token]
        if len(group) == scene["nbr_samples"] and all(coverage[item["token"]].keys() == CHANNELS for item in group):
            complete[split_names[scene["name"]]].append(scene)

    chosen = {}
    rejected = {}
    for split, limit in (("train", args.max_train_scenes), ("val", args.max_val_scenes)):
        chosen[split], rejected[split] = choose_scenes(
            complete[split], samples, logs, args.seed, limit, args.gap_seconds * 1000000)
        if not chosen[split]:
            raise ValueError(f"No complete eligible {split} scenes")
    selected_scenes = chosen["train"] + chosen["val"]
    selected_samples = [row for scene in selected_scenes for row in samples[scene["token"]]]
    tokens = {row["token"] for row in selected_samples}
    assert len(tokens) == len(selected_samples)
    sensor_paths = {path for token in tokens for path in coverage[token].values()}
    assert len(sensor_paths) == len(selected_samples) * len(CHANNELS)

    selected_sensor_rows = [row for row in table("sample_data") if row["sample_token"] in tokens]
    sensor_tokens = {row["token"] for row in selected_sensor_rows}
    for row in selected_sensor_rows:
        if row["prev"] and row["prev"] not in sensor_tokens:
            raise ValueError(f"History leaves selected scenes: {row['filename']}")
    pose_tokens = {row["ego_pose_token"] for row in selected_sensor_rows}
    poses = [row for row in table("ego_pose") if row["token"] in pose_tokens]
    assert pose_tokens == {row["token"] for row in poses}
    boxes = [row for row in table("sample_annotation") if row["sample_token"] in tokens]
    box_tokens = {row["token"] for row in boxes}
    for row in boxes:
        assert all(not row[link] or row[link] in box_tokens for link in ("prev", "next"))

    target_metadata = output / "v1.0-trainval"
    target_metadata.mkdir(parents=True)
    manifests.mkdir(parents=True)
    for name in GLOBAL_TABLES:
        # Converter uses the original instance row indices as integer IDs.
        shutil.copyfile(metadata / f"{name}.json", target_metadata / f"{name}.json")
    for name, rows in (("scene", selected_scenes), ("sample", selected_samples),
                       ("sample_data", selected_sensor_rows), ("ego_pose", poses),
                       ("sample_annotation", boxes)):
        write_json(target_metadata / f"{name}.json", rows)
    (output / "maps").mkdir()
    for row in table("map"):
        filename = Path(row["filename"])
        if filename.parts[0] != "maps" or len(filename.parts) != 2:
            raise ValueError(f"Unexpected map path {filename}")
        member = metadata.parent / filename
        shutil.copyfile(member if member.is_file() else args.map_root / filename, output / filename)
    (output / "maps/expansion").symlink_to((args.map_root / "maps/expansion").resolve(strict=True), target_is_directory=True)
    license_file = metadata.parent / "LICENSE"
    if license_file.is_file():
        shutil.copyfile(license_file, output / "LICENSE")

    grouped_paths = defaultdict(list)
    for sensor in sorted(sensor_paths):
        listing, original = files[sensor]
        grouped_paths[listing].append(original)
    for listing, paths in grouped_paths.items():
        (manifests / f"{listing}.members").write_text("\n".join(paths) + "\n")
    (manifests / "scenes.txt").write_text("\n".join(row["name"] for row in selected_scenes) + "\n")
    manifest = {
        "scope": "DEVELOPMENT_SUBSET_RESULTS",
        "version": "v1.0-trainval",
        "seed": args.seed,
        "minimum_scene_gap_seconds": args.gap_seconds,
        "excluded_scenes": sorted(exclude),
        "eligible_complete_scenes": {split: len(complete[split]) for split in chosen},
        "rejected_overlapping_or_adjacent_scenes": rejected,
        "keyframe_sensor_files": dict(Counter(path.split("/")[1] for path in sensor_paths)),
        "archive_inventories_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.inventories},
        "splits": {split: {
            "scene_count": len(scenes),
            "sample_count": sum(len(samples[row["token"]]) for row in scenes),
            "scenes": [{"name": row["name"], "token": row["token"], "description": row["description"],
                        "location": logs[row["log_token"]]["location"],
                        "sample_tokens": [item["token"] for item in samples[row["token"]]]}
                       for row in scenes],
        } for split, scenes in chosen.items()},
    }
    write_json(manifests / "dataset_manifest.json", manifest)
    for split, data in manifest["splits"].items():
        print(f"{split}: {data['scene_count']} scenes, {data['sample_count']} keyframes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Expanded v1.0-trainval JSON directory")
    parser.add_argument("--inventories", type=Path, required=True, nargs="+", help="Existing `tar -tzf` inventories")
    parser.add_argument("--dataset", type=Path, required=True, help="Fresh subset dataset directory")
    parser.add_argument("--manifests", type=Path, required=True, help="Fresh selection manifest directory")
    parser.add_argument("--map-root", type=Path, required=True)
    parser.add_argument("--can-index", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gap-seconds", type=float, default=4)
    parser.add_argument("--exclude-scene", action="append", default=[])
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--max-val-scenes", type=int)
    args = parser.parse_args()
    if args.gap_seconds < 0 or any(n is not None and n < 1 for n in (args.max_train_scenes, args.max_val_scenes)):
        parser.error("Scene gap must be nonnegative and provided scene limits must be positive")
    build(args)


if __name__ == "__main__":
    main()
