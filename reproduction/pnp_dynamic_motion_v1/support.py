from .common import *


def part(s):
    return W / (s["scene"] + ".pkl")


def metrics(y, g):
    d = np.linalg.norm(y - g[:, None], axis=-1)
    return dict(
        ade=d.mean(2).min(1),
        fde=d[:, :, -1].min(1),
        miss=d.max(2).min(1) > 2,
        best=d[:, :, -1].argmin(1),
    )


def support():
    rows = []
    proof = {}
    n = 0
    stats = Counter()
    root = Path(data["dataset_root"]) / "v1.0-trainval"
    inst = read(root / "instance.json")
    ids = {x["token"]: i for i, x in enumerate(inst)}
    ann = {
        (a["sample_token"], ids[a["instance_token"]])
        for a in read(root / "sample_annotation.json")
    }
    for s in scenes:
        p = part(s)
        pr = read(p.with_suffix(".json"))
        assert pr["P"] == P and pr["sha"] == sha(p)
        proof[s["scene"]] = pr
        block = get(p)
        assert [a["t"] for a in block] == seq[s["token"]]
        for a in block:
            b = a["b"]
            v = a["ev"]
            tr = a["train"]
            X = a["X"]
            assert X.shape == (300 + len(tr["g"]), 3011)
            assert all((a["t"], i) in ann for i in v["id"])
            ix = np.flatnonzero(v["mask"].all(1))
            j = v["j"][ix]
            l = b["labels_3d"][j]
            ok = np.isin(l, [0, 8])
            j = j[ok]
            ix = ix[ok]
            stats.update(
                train=len(tr["g"]),
                outside=int((~np.isin(a["raw"][300:], a["raw"][:300])).sum()),
                empty=int(not tr["mask"].any()),
                no_target=int(not len(tr["g"])),
                full=int(len(j)),
            )
            for u, k in zip(ix, j):
                rows.append(
                    dict(
                        log=s["log"],
                        scene=s["scene"],
                        fold=fold[s["log"]],
                        t=a["t"],
                        i=n,
                        j=k,
                        g=v["g"][u],
                        raw=a["raw"][k],
                        id=v["id"][u],
                        cls=b["labels_3d"][k],
                        speed=v["speed"][u],
                        predspeed=np.linalg.norm(b["boxes_3d"][k, 7:9]),
                        turn=v["turn"][u],
                        gt=v["gt"][u],
                        y=b["trajs_3d"][k],
                        q=(X[k, -3:] > 0).sum(),
                    )
                )
            n += 1
    assert n == 3594 and len(set(tuple(p["state"]) for p in proof.values())) == 1
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    a.update(metrics(a["y"], a["gt"]))
    a["bad"] = bounds(a["y"], a["gt"])
    mask = (a["cls"] == 0) & (a["speed"] >= 5)
    out = []
    for name, m in (
        [("primary", mask)]
        + [("fold" + str(i), mask & (a["fold"] == i)) for i in range(5)]
        + [("q" + str(i), mask & (a["q"] == i)) for i in range(4)]
        + [(l, mask & (a["log"] == l)) for l in logs]
    ):
        c = Counter(a["log"][m])
        u = a["fde"][m]
        out.append(
            dict(
                group=name,
                n=m.sum(),
                ids=len(set(a["id"][m])),
                scenes=len(set(a["scene"][m])),
                logs=len(c),
                max_share=max(c.values()) / m.sum() if c else None,
                miss=a["miss"][m].sum(),
                MR=a["miss"][m].mean() if c else None,
                end=(u > 2).sum(),
                boundary=(u == 2).sum(),
                path_only=(a["miss"][m] & (u <= 2)).sum(),
                loose=(u > 2 + 4 * np.sqrt(2)).sum(),
                excluded=a["bad"][m].sum(),
            )
        )
    tab("support", out)
    r = out[0]
    print(r, stats)
    tab(
        "power_sensitivity",
        [
            dict(
                assumed_flips=f,
                one_point=r["n"] * 0.01,
                naive_half_width=1.96 * np.sqrt(f / r["n"]),
            )
            for f in [0.01, 0.05, 0.1]
        ],
    )
    put(W / "cohort.pkl", a)
    atomic(
        D / "export.json",
        dict(
            scenes=proof,
            counts=dict(stats),
            cohort=sha(W / "cohort.pkl"),
            passed=bool(r["ids"] >= 100 and r["logs"] >= 15 and r["max_share"] <= 0.25),
        ),
    )
