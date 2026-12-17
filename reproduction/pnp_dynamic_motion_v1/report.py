from .heads import task
from .stats import *
import shutil, re


def rows(k):
    return list(csv.DictReader((D / (k + ".csv")).open()))


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    a = get(W / "cohort.pkl")
    y, d = matrix(a)
    e = {k: metrics(v, a["gt"]) for k, v in y.items()}
    g = subsets(a)
    car = a["cls"] == 0
    main = car & g["fast"]
    plt.rcParams.update(
        {
            "figure.dpi": 145,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def finish(k):
        plt.tight_layout()
        plt.savefig(D / (k + ".png"))
        plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, c in zip(axes, [car, ~car]):
        for u, h in zip(ax, ["slow", "fast"]):
            for k in ["A0", "R", "GM", "FM"]:
                v = np.sort(e[k]["fde"][c & g[h]])
                if len(v):
                    u.step(v, np.arange(1, len(v) + 1) / len(v), label=k)
            u.set_title(
                ("Car" if c is car else "Pedestrian")
                + " | "
                + h
                + " | n="
                + str(len(v))
            )
            u.set(xlabel="minFDE (m)", ylabel="CDF", xscale="symlog")
            u.legend()
    finish("distributions")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    models = ["A0"] + arms
    for ax, c, h in zip(axes, ["car", "car", "pedestrian"], ["fast", "slow", "all"]):
        for i, k in enumerate(models):
            r = next(
                x
                for x in rows("paired_ci")
                if x["group"] == h
                and x["metric"] == "level"
                and x["cls"] == c
                and x["contrast"] == k
            )
            ax.plot([float(r["lo"]), float(r["hi"])], [i, i], c="#7293aa")
            ax.scatter(float(r["point"]), i, c="#a64c2d")
        ax.set_yticks(range(7), models)
        ax.invert_yaxis()
        ax.set_title(c + " | " + h)
        ax.set_xlabel("MR and log bootstrap 95% CI")
    finish("levels")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, k in zip(axes.flat, ["R", "R-Free", "GM", "FM"]):
        x = np.arange(6)
        z = [
            four(a["miss"][m], e[k]["miss"][m])
            for m in [main & g[f"bin{j}"] for j in x]
        ]
        ax.bar(x, [r["recover"] for r in z], label="recovered", color="#147f78")
        ax.bar(x, [-r["lost"] for r in z], label="lost", color="#b74334")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x, ["0–1", "1–1.5", "1.5–2", "2–2.5", "2.5–4", "4+"])
        ax.set_title(k + " vs A0 | fast car by A0 minFDE (m)")
        ax.legend()
    finish("bins")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for i, ax in enumerate(axes):
        for j, h in enumerate(["fast", "eligible"]):
            m = car & g[h]
            values = []
            for k in ops:
                values.append(
                    (
                        np.linalg.norm(y[k][m] - y["FM"][m], axis=-1).max((1, 2)) > 0
                    ).mean()
                    if i == 0
                    else 100 * (e[k]["miss"][m].mean() - e["FM"]["miss"][m].mean())
                )
            ax.bar(
                np.arange(8) + j * 0.38, values, 0.38, label=h + " n=" + str(m.sum())
            )
        ax.set_xticks(np.arange(8) + 0.19, ops, rotation=35)
        ax.legend()
        ax.axhline(0, c="k", lw=0.5)
        ax.set_title(["Changed trajectory fraction", "MR increase vs FM (pp)"][i])
    finish("effects")
    fig, axes = plt.subplots(4, 3, figsize=(12, 13))
    cases = {}
    base = e["GM"]["miss"]
    alt = e["FM"]["miss"]
    for ax, (key, sel) in zip(
        axes,
        [
            ("recovery", base & ~alt),
            ("loss", ~base & alt),
            ("geometry tie", ~base & ~alt & a["miss"]),
            ("short history", a["q"] < 2),
        ],
    ):
        candidates = np.flatnonzero(main & sel)
        if not len(candidates):
            ax[0].set_title(key + " | unavailable")
            continue
        i = min(
            candidates,
            key=lambda i: hashlib.sha256(
                f"{a['t'][i]}|{a['id'][i]}".encode()
            ).hexdigest(),
        )
        sc = next(s for s in scenes if s["scene"] == a["scene"][i])
        r = next(row for row in get(part(sc)) if row["t"] == a["t"][i])
        x = r["X"][a["j"][i]]
        u = x[:2]
        hist = x[-39:-6].reshape(3, 11)[x[-3:] > 0, :2]
        poly = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * np.exp(x[[4, 3]]) * 0.5
        yaw = np.arctan2(x[6], x[7])
        co, si = np.cos(yaw), np.sin(yaw)
        poly = poly @ np.array([[co, si], [-si, co]])
        cases[key] = dict(
            scene=sc["scene"],
            selected_hash=hashlib.sha256(
                f"{a['t'][i]}|{a['id'][i]}".encode()
            ).hexdigest(),
        )
        for b, k in zip(ax, ["A0", "GM", "FM"]):
            for j, v in enumerate(y[k][i]):
                b.plot(
                    *(v - u).T,
                    c="#45799e",
                    alpha=0.6,
                    label="six modes" if not j else None,
                )
            b.plot(*(a["gt"][i] - u).T, "o-", ms=2, lw=1.3, c="#ce5b31", label="GT")
            b.plot(
                *(np.vstack([hist, u]) - u).T, "s--", ms=3, c="#1c806d", label="history"
            )
            b.add_patch(Polygon(poly, fill=False))
            b.set_title(f"{key} | {k} | MR={int(e[k]['miss'][i])} | q={len(hist)}")
            b.set_aspect("equal", adjustable="datalim")
            b.legend(fontsize=6)
            b.set_xlabel("LiDAR x (m)")
    finish("cases")
    atomic(D / "case_selection.json", cases)


def archive(verify=False):
    decision = read(D / "decision.json")
    train = rows("train_manifest")
    assert len(train) == 30 and decision["decision"] != "TRIGGER_D3"
    for i in range(5):
        part0 = [r for r in train if int(r["fold"]) == i]
        assert (
            len(set(r["schedule"] for r in part0))
            == len(set(r["base"] for r in part0))
            == 1
        )
        assert len(set(r["init"] for r in part0)) == 2
        for r in part0:
            assert (
                int(r["updates"]) == 420
                and int(r["frames_used"]) == 20160
                and sha(task(0, i, r["arm"])) == r["sha"]
            )
    proof = read(D / "oof0.json")
    assert all(v["hashes"]["FM"] == v["hashes"]["I0"] for v in proof.values())
    assert len(read(D / "native.json")) == 15
    if verify:
        assert all(
            sha(part(s)) == read(D / "export.json")["scenes"][s["scene"]]["sha"]
            and sha(sink(0, s)) == proof[s["scene"]]["sha"]
            for s in scenes
        )
        print("verified")
        return
    plots()
    samples = [json.loads(l) for l in (W / "resources.jsonl").read_text().splitlines()]
    ex = read(D / "export.json")["scenes"]
    usage = dict(
        sample_interval=10,
        device_MiB=max(int(r["gpu"].split(",")[0]) for r in samples),
        RSS=max(r["rss"] for r in samples),
        **{k + "_min": min(x[k] for x in samples) for k in ["home", "work", "ram"]},
        work_end=shutil.disk_usage(".").free,
        home_end=shutil.disk_usage(W).free,
        directory_bytes=sum(p.stat().st_size for p in W.rglob("*") if p.is_file()),
    )
    for k in ("allocated", "reserved"):
        usage[k] = max(
            int(v[k]) for rows0 in [train, ex.values(), proof.values()] for v in rows0
        )
    usage["elapsed"] = {
        p.name: re.findall(r"Elapsed .*?time .*?: (.*)", p.read_text(errors="ignore"))
        for p in W.glob("*.log")
    }
    atomic(D / "resource_summary.json", usage)
    atomic(
        D / "parity.json",
        dict(
            initial_state=next(iter(ex.values()))["state"],
            A0_checks=79,
            failed_check_frames=1,
            export_frames=sum(v["frames"] for v in ex.values()),
            identical_FM_I0=89,
            I0_max_error=0,
            I0_flips=0,
            native_integer_checks=30,
            seed0_heads=len(train),
            other_seeds="NOT_TRIGGERED",
            C="NOT_TRIGGERED",
            planning="PLANNING_NOT_EVALUATED",
        ),
    )
