"""Recalculate C0 coverage and recording-cluster intervals using public counts."""
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / 'tables' / (name + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def check():
    report = json.loads((ROOT / 'tables/result.json').read_text())
    main = report['main']
    records = sorted((x for x in rows('per_log') if x['group'] == 'main'),
                     key=lambda x: x['log'])
    assert len(records) == len({x['log'] for x in records}) == 40
    counts = np.array([[int(x[k] or 0) for k in ('n', 'O_hits', 'R_hits', 'G_hits')]
                       for x in records])
    assert (counts[:, 0] > 0).sum() == main['logs']
    np.testing.assert_array_equal(counts.sum(0), [main[k] for k in
                                  ('n', 'O_hits', 'R_hits', 'G_hits')])
    cells = [x for x in rows('hit7x7') if x['group'] == 'main']
    assert sorted(int(x['a']) for x in cells) == list(range(7))
    mass = upper = random_hits = 0
    for x in cells:
        a = int(x['a'])
        for b in range(7):
            m = int(x['b' + str(b)])
            mass += m
            upper += m * (a > 0 and b > 0)
            random_hits += m * (1 - comb(6-a, b) / comb(6, b))
    assert (mass, upper) == (main['n'], main['O_hits'])
    np.testing.assert_allclose(100 * random_hits / mass, main['U'])
    draws = np.random.default_rng(20261217).multinomial(40, [1/40]*40, size=5000)
    weights = np.vstack([np.ones((1, 40), int), 1 - np.eye(40, dtype=int), draws])
    n, o, r, g = (weights @ counts).T
    gaps = np.full((2, len(n)), np.nan)
    np.divide(100 * np.stack([o-r, o-g]), n, out=gaps, where=n > 0)
    delta = gaps.min(axis=0)
    ci = report['ci']
    assert np.isfinite(delta[41:]).sum() == ci['valid']
    assert np.isfinite(delta[1:41]).sum() == ci['loo_valid']
    bounds = np.nanquantile(gaps[:, 41:], [.0125, .9875], axis=1)
    np.testing.assert_allclose(bounds.T, [ci['OR'], ci['OG']], atol=1e-10)
    np.testing.assert_allclose(bounds.min(axis=1), ci['joint'], atol=1e-10)
    np.testing.assert_allclose(delta[0], main['gap'], atol=1e-10)
    deletions = rows('delete')
    assert [x['omit'] for x in deletions] == [x['log'] for x in records]
    np.testing.assert_allclose(delta[1:41], [float(x['upper']) for x in deletions])
    assert main['logs'] >= 20 and main['ids'] >= 100 and ci['valid'] >= 4750
    assert ci['loo_valid'] == 40 and min(delta[:41]) > 1 and bounds[0].min() > 1
    assert min((counts[:, 1] > counts[:, j]).sum() for j in [2, 3]) >= 10
    assert report['status'] == 'HEADROOM_ONLY'
    print(f"PASS {report['status']}  gap={delta[0]:.6f} pp  interval={bounds.min(axis=1)}")


if __name__ == '__main__':
    check()
