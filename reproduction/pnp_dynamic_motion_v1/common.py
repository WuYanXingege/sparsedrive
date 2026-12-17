from reproduction.facs import *
from .register import D, S

W = Path("/home/ee615/pnp_dynamic_motion_v1")
P = sha(D / "protocol.md") + sha(D / "config.json") + sha(D / "folds_D.csv")
arms = read(D / "config.json")["arms"]
M = D.parent / "pnp_expanded_training_v1/dataset_manifest.json"
data = read(M)
seq = {s["token"]: s["sample_tokens"] for s in data["splits"]["train"]["scenes"]}
fold = {
    x["log_token"]: int(x["fold"]) for x in csv.DictReader((D / "folds_D.csv").open())
}
scenes = [s for s in read(S) if s["role"] == "train"]
logs = sorted(fold)


def atomic(p, x):
    tmp = p.with_suffix(".part")
    save(tmp, x)
    tmp.replace(p)


def tab(k, rows):
    p = D / (k + ".csv")
    tmp = p.with_suffix(".part")
    with tmp.open("w") as f:
        w = csv.DictWriter(
            f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def audit():
    old = D.parent / "pnp_full_validation_v1/dataset_manifest.json"
    seen = set()
    ss = set()
    ls = defaultdict(set)
    stats = {}
    for role in ("train", "cal", "val"):
        val = role == "val"
        root = (
            Path("/home/ee615/pnp_full_validation_v1/nuscenes")
            if val
            else Path(data["dataset_root"])
        ) / "v1.0-trainval"
        sm = {x["token"]: x for x in read(root / "sample.json")}
        sc = {x["token"]: x for x in read(root / "scene.json")}
        order = {
            x["token"]: x["sample_tokens"]
            for x in read(old if val else M)["splits"]["val" if val else "train"][
                "scenes"
            ]
        }
        n = m = 0
        for s in read(S):
            if s["role"] != role:
                continue
            z = s["token"]
            a = sc[z]
            assert z not in ss and a["log_token"] == s["log"]
            ss.add(z)
            ls[role].add(s["log"])
            m += 1
            t = a["first_sample_token"]
            prev = ""
            ts = 0
            for u in order[z]:
                x = sm[t]
                assert (
                    t == u
                    and t not in seen
                    and x["prev"] == prev
                    and x["timestamp"] > ts
                    and x["scene_token"] == z
                )
                seen.add(t)
                n += 1
                prev, t, ts = t, x["next"], x["timestamp"]
            assert (
                not t
                and prev == a["last_sample_token"]
                and len(order[z]) == s["frames"]
            )
        stats[role] = [len(ls[role]), m, n]
    assert (
        list(stats.values()) == [[40, 89, 3594], [9, 11, 440], [18, 150, 6019]]
        and len(set.union(*ls.values())) == 67
    )
    atomic(D / "data_audit.json", stats)
    a = D.parent / "pnp_full_validation_v1"
    so = next((W / "lib").glob("*.so"))
    files = [
        M,
        S,
        D / "protocol.md",
        D / "folds_D.csv",
        D / "config.json",
        Path(data["train_infos"]),
        a / "resolved_config.py",
        a / "frozen_models.json",
        Path("ckpt/sparsedrive_stage2.pth"),
        so,
    ]
    info = {str(p): [p.stat().st_size, sha(p)] for p in files}
    assert (
        info[str(so)]
        == read(D.parent / "pnp_memory_write_audit_v1/manifest.json")["files"][
            "lib/" + so.name
        ]
    )
    assert info[str(files[-2])] == [
        1033678905,
        read(a / "frozen_models.json")["A0"]["sha256"],
    ]
    atomic(
        D / "input_manifest.json",
        dict(prereg="8f29b637ce603c46dfb6e34a097dd898671b0b59", files=info),
    )


def bounds(y, g):
    e = np.abs(g[:, None] - y)
    r = np.arange(1, 13)[:, None] / 6
    impossible = (np.linalg.norm(np.maximum(e - 2 - r, 0), axis=-1) > 2.0001).any(2)
    e = g[:, None] - y
    bad = (
        np.maximum(-2, (e - 2 - r).max(2)) > np.minimum(2, (e + 2 + r).min(2)) + 0.0001
    ).any(-1)
    return (bad | impossible).all(1)


def weights(n):
    return np.vstack(
        [
            np.ones(n),
            np.random.default_rng(20261217).multinomial(n, [1 / n] * n, size=5000),
            1 - np.eye(n),
        ]
    )


def historical():
    from reproduction.omsia_stats import W as src, D as old, errors, load
    from reproduction.omsia_analysis import strata

    manifest = read(old / "experiment_manifest.json")

    def walk(x):
        if isinstance(x, dict):
            if "path" in x:
                yield x
            for v in x.values():
                yield from walk(v)
        if isinstance(x, list):
            for v in x:
                yield from walk(v)

    files = {i["path"]: i for i in walk(manifest)}
    for f in ["cohort.npz", "A0.npy", "R0.npy", "R1.npy"]:
        p = src / f
        a = files[str(p)]
        assert p.stat().st_size == a["bytes"] and sha(p) == a["sha256"]
    a = dict(np.load(src / "cohort.npz"))
    assert np.array_equal(a["full"], a["mask"].all(1))
    Y = {k: load(a, k) for k in ("A0", "R0", "R1")}
    E = {k: errors(v, a)[0] for k, v in Y.items()}
    z = E["A0"]
    bad = bounds(Y["A0"], a["gt"])
    groups = strata(a)
    count = 0
    for r in csv.DictReader((old / "complex_scene_results.csv").open()):
        k = r["model"]
        h = r["group"]
        if (
            k not in Y
            or h not in ["all", "slow", "fast", "turn", "queue_3", "id4"]
            or not int(r["n"])
        ):
            continue
        m = a["full"] & (a["cls"] == r["cls"]) & groups[h]
        e = E[k][m]
        assert (
            len(e) == int(r["n"])
            and e[:, 2].sum() == round(float(r["MR"]) * len(e))
            and abs(e[:, 1].mean() - float(r["minFDE"])) < 1e-6
        )
        count += 1
    print("verified", count)
    assert count == 33
    pred = np.linalg.norm(a["detv"], axis=1) >= 5
    out = []
    detail = []
    L, ix = np.unique(a["log"], return_inverse=True)
    w = weights(len(L))
    fast = groups["fast"]
    inter = fast & groups["queue_3"] & groups["id4"] & (a["position"] < 1)
    cases = {h: groups[h] for h in ["all", "slow", "fast", "turn", "queue_3", "id4"]}
    cases.update(
        intersection=inter, deploy=pred, both=fast & pred, localized=a["position"] < 1
    )
    for j in range(6):
        cases["bin" + str(j)] = np.digitize(z[:, 1], [1, 1.5, 2, 2.5, 4]) == j
    for c in C:
        for h, v in cases.items():
            m = a["full"] & (a["cls"] == c) & v
            if not m.any():
                continue
            n = np.bincount(ix[m], minlength=len(L))
            base = z[m, 2].astype(bool)
            for k, e in E.items():
                miss = e[m, 2].astype(bool)
                assert not (bad[m] & ~miss).any()
                d = np.bincount(ix[m], weights=z[m, 2] - e[m, 2], minlength=len(L))
                with np.errstate(invalid="ignore"):
                    q = w @ d / (w @ n)
                detail.extend(
                    dict(cls=c, group=h, model=k, log=l, n=u, net=x)
                    for l, u, x in zip(L, n, d)
                )
                out.append(
                    dict(
                        cls=c,
                        group=h,
                        model=k,
                        n=m.sum(),
                        logs=(n > 0).sum(),
                        max_share=n.max() / m.sum(),
                        miss=miss.sum(),
                        minFDE=e[m, 1].mean(),
                        end=(z[m, 1] > 2).sum(),
                        boundary=(z[m, 1] == 2).sum(),
                        path_only=(base & (z[m, 1] <= 2)).sum(),
                        loose=(z[m, 1] > 2 + 4 * np.sqrt(2)).sum(),
                        excluded=bad[m].sum(),
                        recover=(base & ~miss).sum(),
                        lose=(~base & miss).sum(),
                        keep=(~base & ~miss).sum(),
                        fail=(base & miss).sum(),
                        gain=q[0],
                        lo=np.nanpercentile(q[1:5001], 2.5),
                        hi=np.nanpercentile(q[1:5001], 97.5),
                    )
                )
    tab("historical_audit", out)
    tab("historical_logs", detail)
