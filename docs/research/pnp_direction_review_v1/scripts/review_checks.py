"""Read-only supporting calculations for the PnP direction review.

No model imports, fitting, simulation of new data or network requests.
Default inputs are reported summaries. The --archive and --per-log options
are independent. Output goes to stdout. Requires NumPy and Python >=3.9.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PIN = "acd78a57898bd015c994b99d23c92de6d2450dc0"
DIGEST = {
    "strict.csv": "ec65e89e22dad07e5ac18fee9a761ac9b49c7714870f4dec2fdb6dfbdf1b1882",
    "per_log.csv": "01d2018b37063398a8f76b12e261f165c1978f9bf516fff33ea1297154f00e6f",
    "folds_D.csv": "cdd0bd00c22026f34ed65c45dcea3ea31e22c86daa4a662db935e4d7483c94b7",
}


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def weights(L):
    rng = np.random.default_rng(20261217)
    return np.vstack([np.ones(L), rng.multinomial(L, [1 / L] * L, size=5000), 1 - np.eye(L)])


def div(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def package(x):
    x = np.asarray(x, float)
    require(x.ndim == 1 and len(x) > 5001, "expect point, bootstrap, deletions")
    b, loo = x[1:5001], x[5001:]
    b, loo = b[np.isfinite(b)], loo[np.isfinite(loo)]
    return {"point": float(x[0]) if np.isfinite(x[0]) else None,
            "bootstrap_valid": len(b), "bootstrap_total": 5000,
            "percentile95": np.percentile(b, [2.5, 97.5]).tolist() if len(b) else None,
            "loo_valid": len(loo), "loo_range": [float(min(loo)), float(max(loo))] if len(loo) else None}


def historical(root):
    for fn, sha in DIGEST.items():
        require(hashlib.sha256((root / fn).read_bytes()).hexdigest() == sha, fn + " differs from pin")
    logs = sorted(r["log_token"] for r in read(root / "folds_D.csv"))
    require(len(logs) == len(set(logs)) == 40, "40 distinct logs")
    records = [r for r in read(root / "per_log.csv") if r["cls"] == "car"]
    strict = [r for r in read(root / "strict.csv") if r["cls"] == "car" and r["model"] == "A0"]

    def counts(group, model="A0"):
        rows = sorted((r for r in records if r["group"] == group and r["model"] == model),
                      key=lambda r: r["log"])
        require([r["log"] for r in rows] == logs, "log alignment")
        return np.array([[int(r["n"]), float(r["miss"])] for r in rows]).T

    n, miss = counts("fast")
    n2, m2 = counts("eligible")  # stats.py defines eligible as fast & q>=2
    n1, m1 = n - n2, miss - m2
    require(np.all((0 <= m1) & (m1 <= n1)) and (n.sum(), miss.sum()) == (1193, 743), "subset")
    for slots, a, b in [([0, 1], n1, m1), ([2, 3], n2, m2)]:
        target = [r for r in strict if r["group"] in {"fast_q" + str(i) for i in slots}]
        require(len(target) == 2 and sum(int(r["n"]) for r in target) == a.sum()
                and sum(int(r["miss"]) for r in target) == b.sum(), "strict mismatch")
    w = weights(len(logs))
    gap = 100 * (div(w @ m1, w @ n1) - div(w @ m2, w @ n2))
    both = ((n1 > 0) & (n2 > 0))
    within = div(m1[both], n1[both]) - div(m2[both], n2[both])
    ng, gm = counts("fast", "GM")
    nf, fm = counts("fast", "FM")
    require(np.array_equal(ng, n) and np.array_equal(nf, n), "baseline n mismatch")
    old = package(div(w @ (gm - fm), w @ n))
    np.testing.assert_allclose(old["percentile95"], [-.008553408064151904, .008665579551305353],
                               rtol=0, atol=1e-10)

    def section(a, b):
        return dict(n=int(a.sum()), miss=int(b.sum()), MR=float(b.sum() / a.sum()),
                    nonempty_logs=int((a > 0).sum()), share_of_all_misses=float(b.sum() / miss.sum()))

    return dict(pin=PIN, cohort="Dynamic Motion V1 A0, historic D only, not Scene Coverage V1",
                slots_01=section(n1, m1), slots_23=section(n2, m2),
                gap_pp_observation_weighted=package(gap), logs_with_both_groups=int(both.sum()),
                median_within_log_gap_pp=float(np.median(within) * 100),
                previous_GM_minus_FM_ratio_check=old,
                caution="Queue length does not identify occlusion or an effect of missing history.")


def scenes_from_report():
    # All values in this function are user-reported aggregates, not paired raw records.
    data = dict(B=(33, 43), C=(40, 64), D=(19, 28), F=(24, 37))
    desc = {a: dict(recovered=r, lost=l, MR=(743 + l - r) / 1193, flip_count=r+l,
                    recovery_fraction_of_flips=r/(r+l)) for a, (r, l) in data.items()}
    mix = {}
    for tag, q in [("risk", .05473/.10595), ("flips", 61/104), ("recovered", 24/40), ("lost", 37/64)]:
        mix[tag] = dict(q=q, expected_recovery=40*q, expected_loss=64*q, expected_risk_m=q*.10595,
                        expected_MR=(743 + 24*q)/1193, benefit_F_pp=100*(24*q-13)/1193)
    return dict(source="user report only, rounded; ex post illustration; no confidence intervals",
                arms=desc, mix=mix)


FIELDS = ["n", "miss_a0", "recover_c", "lost_c", "recover_f", "lost_f", "sum_risk_c", "sum_risk_f"]


def paired(rows, keys):
    """Each input row contains sums, never averages, over one complete recording."""
    rows = sorted(rows, key=lambda r: r["log_token"])
    require(sorted(keys) == [r["log_token"] for r in rows] and len(set(keys)) == len(keys), "logs")
    arr = np.array([[float(r[k]) for k in FIELDS] for r in rows])
    require(np.isfinite(arr).all() and (arr >= 0).all(), "invalid value")
    require((np.floor(arr[:, :6]) == arr[:, :6]).all(), "counts must be integers")
    n, m, rc, lc, rf, lf, sc, sf = arr.T
    require(np.all((m <= n) & (rc <= m) & (rf <= m) & (lc <= n-m) & (lf <= n-m)), "transitions")
    require((arr[n == 0] == 0).all(), "nonzero totals for empty log")
    n, m, rc, lc, rf, lf, sc, sf = (weights(len(keys)) @ arr).T
    out = {}
    for key, numer, denom in [("risk", sf, sc), ("flips", rf+lf, rc+lc),
                              ("recovered", rf, rc), ("lost", lf, lc)]:
        q = div(numer, denom)
        q[(q < 0) | (q > 1) | (n == 0)] = np.nan
        # Positive means ArmF has lower MR than the expected random reference.
        diff = 100 * div(q * (lc-rc) - (lf-rf), n)
        out[key] = dict(q=package(q), benefit_F_pp=package(diff))
    return dict(source="provided per-log counts, descriptive only", total_counts=dict(zip(FIELDS, arr.sum(0).tolist())),
                matched_reference=out, risk_reduction_m=package(div(sc-sf, n)),
                raw_C_minus_F_pp=package(100 * div(lc-rc-lf+rf, n)))


def test():
    toy = [
        ["a", 10, 6, 2, 4, 2, 2, 2, 1],
        ["b", 10, 4, 2, 2, 0, 1, 2, 1],
        ["c", 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    rows = [dict(zip(["log_token"]+FIELDS, a)) for a in toy]
    out = paired(rows, ["a", "b", "c"])
    assert out["matched_reference"]["risk"]["benefit_F_pp"]["point"] == 0
    assert out["matched_reference"]["risk"]["q"]["point"] == .5
    assert out["matched_reference"]["risk"]["q"]["bootstrap_valid"] < 5000
    rows[0]["sum_risk_f"] = 10
    require(paired(rows, ["a", "b", "c"])["matched_reference"]["risk"]["q"]["point"] is None,
            "q must not be clipped")
    rows[0]["lost_c"] = 200
    try:
        paired(rows, ["a", "b", "c"])
    except ValueError:
        return "PASS synthetic only"
    raise AssertionError("bad transition accepted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="pinned pnp_dynamic_motion_v1 document directory")
    p.add_argument("--per-log", type=Path, help="newly assembled D0 log-level sums, exact schema in README")
    p.add_argument("--self-test", action="store_true")
    opts = p.parse_args()
    result = {"reported_summary_only": scenes_from_report()}
    if opts.self_test:
        result["self_test"] = test()
    if opts.archive:
        result["historical"] = historical(opts.archive)
    if opts.per_log:
        if not opts.archive:
            p.error("--per-log needs the pinned --archive for the independent log list")
        keys = [r["log_token"] for r in read(opts.archive/"folds_D.csv")]
        result["paired_scene_d0"] = paired(read(opts.per_log), keys)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
