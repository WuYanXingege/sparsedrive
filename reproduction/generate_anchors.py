"""Run the pinned official K-means scripts on audited trainval train infos."""

import argparse
import json
from pathlib import Path
import pickle
import random
import runpy

import numpy as np
from nuscenes.utils import splits

from reproduction.checkpoints import ANCHORS, sha256


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    infos_path = Path("data/infos/nuscenes_infos_train.pkl")
    metadata_dir = Path("data/nuscenes/v1.0-trainval")
    scenes = {scene['token']: scene['name'] for scene in json.loads((metadata_dir / 'scene.json').read_text())}
    samples = {sample['token'] for sample in json.loads((metadata_dir / 'sample.json').read_text())
               if scenes[sample['scene_token']] in splits.train}
    with infos_path.open('rb') as file:
        packed = pickle.load(file)
    observed = {row['token'] for row in packed['infos']}
    if packed['metadata']['version'] != 'v1.0-trainval' or observed != samples or len(observed) != len(packed['infos']):
        raise SystemExit('Anchor generation requires exactly the official trainval train split')
    for anchor_type in ('det', 'map', 'motion', 'plan'):
        random.seed(args.seed)
        np.random.seed(args.seed)
        runpy.run_path(f'tools/kmeans/kmeans_{anchor_type}.py', run_name='__main__')
    output = Path('data/kmeans')
    result = {}
    for _, name, _ in ANCHORS:
        path = output / name
        data = np.load(path, allow_pickle=False)
        if not np.isfinite(data).all():
            raise ValueError(f'Nonfinite values in {path}')
        result[name] = {'shape': list(data.shape), 'sha256': sha256(path)}
    (output / 'manifest.json').write_text(json.dumps({
        'seed_per_script': args.seed, 'train_info_sha256': sha256(infos_path),
        'train_samples': len(observed), 'arrays': result,
    }, indent=2) + '\n')
