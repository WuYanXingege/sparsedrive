"""Select the first complete validation scene for a forward-only check."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infos", type=Path)
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.infos.open("rb") as file:
        packed = pickle.load(file)
    counts = Counter(row['scene_token'] for row in packed['infos'])
    scenes = {row['token']: row for row in json.loads(args.scene_json.read_text())}
    for row in sorted(packed['infos'], key=lambda info: info['timestamp']):
        token = row['scene_token']
        scene = scenes[token]
        if counts[token] == scene['nbr_samples']:
            break
    else:
        raise SystemExit("No complete validation scene in the generated infos")
    subset = {**packed, 'infos': [info for info in packed['infos'] if info['scene_token'] == token]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump(subset, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Scene {scene['name']} ({token}): {counts[token]} samples for inference only")
