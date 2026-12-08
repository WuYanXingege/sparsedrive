"""Scene-cluster paired statistics used by the V2 diagnostic reports."""

from collections import defaultdict
import csv
import json

import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as source:
        writer = csv.DictWriter(source, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def scene_interval(observations, *, draws=2000, seed=0):
    """Bootstrap a paired target-weighted mean by drawing scenes as clusters."""
    groups = defaultdict(list)
    for scene, value in observations:
        groups[scene].append(value)
    if not groups:
        return dict(mean=None, ci95_low=None, ci95_high=None, scenes=0, targets=0)
    by_scene = [groups[scene] for scene in sorted(groups)]
    totals = np.array([sum(group) for group in by_scene])
    counts = np.array([len(group) for group in by_scene])
    result = dict(mean=float(totals.sum() / counts.sum()), ci95_low=None, ci95_high=None,
                  scenes=len(groups), targets=int(counts.sum()))
    if len(groups) > 1:
        sampled = np.random.default_rng(seed).integers(len(groups), size=(draws, len(groups)))
        estimate = totals[sampled].sum(-1) / counts[sampled].sum(-1)
        result['ci95_low'], result['ci95_high'] = map(float, np.quantile(estimate, [0.025, 0.975]))
    return result
