from .support import *
from .predict import streams, ops, sink


def subsets(a):
    v = a["speed"]
    q = a["q"]
    fast = v >= 5
    g = dict(
        all=np.ones(len(v), bool),
        slow=v < 1,
        mid=(v >= 1) & (v < 5),
        fast=fast,
        moving=v >= 1,
        unknown=np.isnan(v),
        turn=a["turn"],
        pred=a["predspeed"] >= 5,
        both=(a["predspeed"] >= 5) & fast,
        eligible=fast & (q >= 2),
    )
    for i in range(4):
        g[f"q{i}"] = q == i
        g[f"fast_q{i}"] = fast & (q == i)
    for i in range(6):
        m = np.digitize(a["fde"], [1, 1.5, 2, 2.5, 4]) == i
        g[f"bin{i}"] = m
        g[f"fast_bin{i}"] = fast & m
    return g


def matrix(a):
    y = {k: np.empty_like(a["y"]) for k in streams}
    diff = {k: np.zeros(len(a["i"])) for k in ops}
    n = 0
    groups = defaultdict(list)
    for j, i in enumerate(a["i"]):
        groups[i].append(j)
    for sc in scenes:
        for row in get(sink(0, sc)):
            u = np.asarray(groups[n], int)
            n += 1
            j = np.searchsorted(row["keep"], a["j"][u])
            assert (a["t"][u] == row["t"]).all() and (row["keep"][j] == a["j"][u]).all()
            for k in y:
                y[k][u] = row["y"][k][j]
            for k in ops:
                diff[k][u] = row["diff"][k][j]
    assert n == 3594 and np.array_equal(a["y"], y["A0"])
    return y, diff


def four(x, y):
    return dict(
        recover=(x & ~y).sum(),
        lost=(~x & y).sum(),
        keep=(~x & ~y).sum(),
        fail=(x & y).sum(),
    )


def ratio(x, y):
    return np.divide(x, y, out=np.full(np.shape(x), np.nan), where=y > 0)


def ci(x):
    v = x[1:5001]
    v = v[np.isfinite(v)]
    return dict(
        point=x[0],
        valid=len(v),
        lo=np.percentile(v, 2.5) if len(v) else None,
        hi=np.percentile(v, 97.5) if len(v) else None,
    )


def stats():
    assert np.isnan(ratio(np.array([1]), np.array([0]))[0])
    w0 = np.array([[2, 0], [1, 1]])
    assert np.allclose(ratio(w0 @ [1, 0], w0 @ [2, 3]), [0.5, 0.2])
    native = read(D / "native.json")
    assert set(native) == set(streams)
    a = get(W / "cohort.pkl")
    y, diff = matrix(a)
    errors = {k: metrics(t, a["gt"]) for k, t in y.items()}
    assert not (a["bad"] & ~errors["R"]["miss"]).any()
    labels = np.array(logs)
    ix = np.searchsorted(labels, a["log"])
    w = weights(len(logs))
    groups = subsets(a)
    summ = []
    inter = []
    per = []
    cirows = []
    loo = []
    raw = []
    folds = []
    defs = {
        "B": ("GM", "FM"),
        "T": ("I1", "FM"),
        "M": ("I2", "FM"),
        "Free-FM": ("R-Free", "FM"),
        "FS-FM": ("FS", "FM"),
        "R-FreeGain": ("R", "R-Free"),
        "GM-GS": ("GM", "GS"),
        "FS-GS": ("FS", "GS"),
        "R-FM": ("R", "FM"),
        "A0-FM": ("A0", "FM"),
        "I3-FM": ("I3", "FM"),
    }

    def add(group, c, name, metric, v):
        key = dict(group=group, cls=c, contrast=name, metric=metric)
        r = ci(v)
        tail = v[5001:]
        hi = np.nanargmax(np.abs(tail - v[0]))
        cirows.append(
            dict(
                **key,
                **r,
                min_delete=np.nanmin(tail),
                max_delete=np.nanmax(tail),
                influential=logs[hi],
            )
        )
        loo.extend(dict(**key, log=l, value=q) for l, q in zip(logs, tail))
        return r

    def combine(r):
        r["I1"] = (r["I1a"] + r["I1b"]) / 2
        r["I2"] = np.mean([r["I2" + str(j)] for j in range(1, 6)], 0)

    gates = {}
    for b, c in zip([0, 8], C):
        for name, sel in groups.items():
            m = sel & (a["cls"] == b)
            n = m.sum()
            l = len(set(ix[m]))
            ids = len(set(a["id"][m]))
            if not n:
                summ.append(dict(cls=c, group=name, n=0, MR="NA"))
                continue
            mr = {}
            den = np.bincount(ix[m], minlength=40)
            for k, e in errors.items():
                ref = (
                    "FM"
                    if k in ops
                    else {
                        "R-Free": "R",
                        "GS": "R-Free",
                        "GM": "GS",
                        "FS": "GS",
                        "FM": "GM",
                    }.get(k, "A0")
                )
                miss = e["miss"][m]
                delta = np.linalg.norm(y[k][m] - y[ref][m], axis=-1)
                ct = four(a["miss"][m], miss)
                assert sum(ct.values()) == n
                summ.append(
                    dict(
                        cls=c,
                        group=name,
                        n=n,
                        ids=ids,
                        logs=l,
                        model=k,
                        miss=miss.sum(),
                        MR=miss.mean(),
                        minADE=e["ade"][m].mean(),
                        minFDE=e["fde"][m].mean(),
                        ref=ref,
                        **ct,
                        **{
                            "paired_" + q: v
                            for q, v in four(errors[ref]["miss"][m], miss).items()
                        },
                        **{
                            f"displacement_{j}": val
                            for j, val in enumerate(delta.mean((0, 2)))
                        },
                        excluded=a["bad"][m].sum(),
                        excluded_pass=(a["bad"][m] & ~miss).sum(),
                        endpoint=(e["fde"][m] > 2).sum(),
                        path_only=(miss & (e["fde"][m] <= 2)).sum(),
                    )
                )
                if k in ops and name in ("all", "fast", "eligible"):
                    inter.append(
                        dict(
                            cls=c,
                            group=name,
                            model=k,
                            n=n,
                            ids=ids,
                            logs=l,
                            changed=(delta.max((1, 2)) > 0).mean(),
                            summary=diff[k][m].mean(),
                            shift=delta.mean(),
                            switch=(e["best"][m] != errors["FM"]["best"][m]).sum(),
                            **four(errors["FM"]["miss"][m], miss),
                            MR=miss.mean(),
                            EPA=native[k]["scores"][c + "_EPA"],
                        )
                    )
                if name not in ("all", "fast", "slow", "eligible", "q0"):
                    continue
                num = np.bincount(ix[m], weights=miss, minlength=40)
                mr[k] = ratio(w @ num, w @ den)
                per.extend(
                    dict(cls=c, group=name, model=k, log=log, n=n0, miss=v)
                    for log, n0, v in zip(logs, den, num)
                )
                for i in range(5):
                    mask = a["fold"][m] == i
                    folds.append(
                        dict(
                            cls=c,
                            group=name,
                            model=k,
                            fold=i,
                            n=mask.sum(),
                            miss=miss[mask].sum(),
                            MR=miss[mask].mean() if mask.any() else "NA",
                        )
                    )
            if not mr or l < 2:
                continue
            combine(mr)
            if b == 0 and name == "eligible":
                gates["eligible_logs"] = l
            for k, (x, z) in defs.items():
                r = add(name, c, k, "MR", mr[x] - mr[z])
                if b == 0 and name in ("fast", "eligible"):
                    gates[name + "_" + k] = r
            add(name, c, "J", "MR", mr["GM"] - mr["FM"] - (mr["GS"] - mr["FS"]))
            for k in streams:
                add(name, c, k, "level", mr[k])
    epa = {}
    for k in streams:
        epa[k] = {}
        for c in C:
            z = native[k]["logs"][c]
            H, F, N = [np.array([z[l][u] for l in logs]) for u in ("hit", "fp", "gt")]
            epa[k][c] = ratio(w @ (H - 0.5 * F), w @ N)
        epa[k]["macro"] = (epa[k]["car"] + epa[k]["pedestrian"]) / 2
        raw.append(
            dict(
                model=k,
                **native[k]["scores"],
                macro=epa[k]["macro"][0],
                **{
                    c + "_" + q: t
                    for c in C
                    for q, t in zip(("H", "FP", "GT"), native[k]["counts"][c])
                },
                **{
                    c + "_out": sum(x["output"] for x in native[k]["logs"][c].values())
                    for c in C
                },
            )
        )
    for c in (*C, "macro"):
        v = {k: epa[k][c] for k in streams}
        combine(v)
        for k in ("GM", "R-Free", "FS", "A0", "I1", "I2", "I3"):
            gates["EPA_" + c + "_" + k] = add(
                "all", c, "FM-" + k, "EPA", v["FM"] - v[k]
            )
    for key, rows in [
        ("strict", summ),
        ("interventions", inter),
        ("native_metrics", raw),
        ("paired_ci", cirows),
        ("leave_one_log_out", loo),
        ("per_log", per),
        ("folds_metrics", folds),
    ]:
        tab(key, rows)
    B = gates["fast_B"]
    flags = dict(
        K0=True,
        K1=bool(B["point"] >= 0.01 and B["lo"] > 0),
        K2=all(gates["fast_" + k]["point"] > 0 for k in ("Free-FM", "FS-FM")),
        K3=gates["eligible_logs"] >= 5
        and all(
            gates[g + "_" + k]["point"] > 0
            for k in ("T", "M")
            for g in ("eligible", "fast")
        ),
        K4=all(
            gates["EPA_" + c + "_" + k]["point"] >= -0.001
            for c in ("pedestrian", "macro")
            for k in ("GM", "R-Free")
        ),
    )
    if gates["eligible_logs"] < 5 or B["valid"] < 4750:
        decision = "INSUFFICIENT_DYNAMIC_SUPPORT"
    elif not flags["K4"]:
        decision = "SYSTEM_GUARD_FAILED"
    elif B["hi"] < 0.01:
        decision = "HISTORY_INCREMENT_BELOW_TARGET"
    elif not flags["K1"]:
        decision = "DYNAMIC_EFFECT_INCONCLUSIVE"
    elif not all(flags.values()):
        decision = "MODE_SPECIFIC_MECHANISM_NOT_ESTABLISHED"
    else:
        decision = "TRIGGER_D3"
    atomic(D / "decision.json", dict(decision=decision, flags=flags, gates=gates))
    print(decision, flags, B)
