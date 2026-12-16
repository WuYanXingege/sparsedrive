from reproduction.memory_write import *
from reproduction.facs_match import C, match, counts, cover, native, test
from collections import defaultdict
import csv


def table(k, rows):
    with (D / (role + k + ".csv")).open("w") as f:
        w = csv.DictWriter(
            f, list(dict.fromkeys(x for r in rows for x in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def load(sc, k="main"):
    p = W / (k + sc["scene"] + ".pkl")
    sig, data, record = get(p)
    assert sig == P and len(data) == sc["frames"]
    return data


def seal():
    test()
    sample = defaultdict(list)
    cand = defaultdict(list)
    strength = []
    elig = []
    proof = {}
    for sc in scenes(role):
        z = load(sc)
        proof[sc["scene"]] = sha(W / ("main" + sc["scene"] + ".pkl"))
        ct = Counter()
        m = defaultdict(Counter)
        for h, (a, o) in enumerate(z):
            t = a["t"]
            w = a["weak"]
            cc = cls(a["c"])
            hist = a["valid"]
            assert hist == (h > 0)
            slot = set(a["idx"])
            top = set(a["top"])
            recompute = lambda x: sorted(
                j
                for j in top & slot
                if hist and j < 600 and cls(x["c"][j]) < 2 and x["s"][j] < 0.2
            )
            assert w == recompute(a) == recompute(dict(a, gt=None, future=None))
            ct.update(
                frames=1,
                first=int(not h),
                last=int(h == len(z) - 1),
                new=300 if hist else 900,
                inherited=600 if hist else 0,
                recached=sum(j < 600 for j in slot) if hist else 0,
                weak=len(w),
                unused_last=len(w) if h == len(z) - 1 else 0,
            )
            if h == len(z) - 1:
                continue
            if w:
                assert "N" in z[h + 1][1]
            for b in range(2):
                ids = [i for i in w if cc[i] == b]
                if ids:
                    key, j = min((H((sc["log"], sc["token"], t, i)), i) for i in ids)
                    cand[sc["log"], b].append((key, t, j))
                for arm, (J, U, x) in a.get("stats", {}).items():
                    ix = [l for l, j in enumerate(J) if cc[j] == b]
                    if not ix:
                        continue
                    r = m[b, arm]
                    y = x[ix]
                    cnt = sum(U[l] != J[l] for l in ix) if U else 0
                    r.update(
                        n=len(ix),
                        frames=1,
                        moved=cnt,
                        moved_frames=int(cnt > 0),
                        changed=(y[:, 2] > 0).sum(),
                        norm_before=y[:, 0].sum(),
                        norm_after=y[:, 1].sum(),
                        diff=y[:, 2].sum(),
                        cos=y[:, 3].sum(),
                        ln=y[:, 4].sum(),
                    )
        elig.append(dict(scene=sc["scene"], log=sc["log"], **ct))
        for (b, k), r in m.items():
            strength.append(
                dict(scene=sc["scene"], log=sc["log"], cls=C[b], arm=k, **r)
            )
    for records in cand.values():
        for _, t, i in sorted(records)[:32]:
            sample[t].append(i)
    write(W / (role + "sample.pkl"), dict(sample))
    table("write_eligibility", elig)
    table("intervention_strength", strength)
    save(
        D / (role + "seal.json"),
        dict(
            inputs=proof,
            single=sha(W / (role + "sample.pkl")),
            count=sum(map(len, sample.values())),
        ),
    )
    print(len(proof), len(sample))


def context():
    from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global
    from reproduction.facs import W as old

    p = old / "train_labels/gt.pkl"
    assert (
        sha(p)
        == read(D.parent / "facs_pnp_v1_1/experiment_manifest.json")["artifacts"][
            "train_labels/gt.pkl"
        ]["sha256"]
    )
    gt, ec, _ = get(p)
    m = read(D.parent / "pnp_expanded_training_v1/dataset_manifest.json")
    ann = read(Path(m["dataset_root"]) / "v1.0-trainval/sample_annotation.json")
    ids = {a["token"]: a["instance_token"] for a in ann}
    info = {i["token"]: get_T_global(i) for i in get(Path(m["train_infos"]))["infos"]}
    return gt, ec, info, ids


def transform(x, T):
    return x[:, :3] @ T[:3, :3].T + T[:3, 3]


def metric(o, b, G, T, radius, limit=500):
    g = np.array([v.translation for v in G]).reshape(-1, 3)
    pred = transform(o["boxes_3d"], T)
    ok = (cls(o["labels_3d"]) == b) & (
        np.linalg.norm(pred[:, :2] - ego[:2], axis=1) < radius
    )
    sel = np.flatnonzero(ok)[:limit]
    d = np.linalg.norm(pred[sel, None, :2] - g[None, :, :2], axis=-1)
    neighbors = {
        j: np.argsort(d[l], kind="stable")[: (d[l] < 2).sum()].tolist()
        for l, j in enumerate(sel)
    }
    end = np.full((len(pred), len(g)), np.inf)
    path = end.copy()
    ade = end.copy()
    valid = np.array([len(v.traj) for v in G], int)
    for j, ns in neighbors.items():
        for i in ns:
            if valid[i]:
                dist = np.linalg.norm(
                    o["trajs_3d"][j, :, : valid[i]] - G[i].traj, axis=-1
                )
                end[j, i] = dist[:, -1].min()
                ade[j, i] = dist.mean(1).min()
                path[j, i] = dist.max(1).min()
    m = match(neighbors, end, o["scores_3d"])
    v = Counter(
        gt=len(g),
        tp=len(m[0]),
        hit=len(m[1]),
        fp=m[2],
        duplicate=m[3],
        other=m[2] - m[3],
        output=len(sel),
        full=(valid == 12).sum(),
        path=cover((path[sel] <= 2) & (valid == 12)),
    )
    return v, m, neighbors, end, ade, path


def compare(o, base, b, G, T, rad, mask, limit=False, ref=None):
    ref = ref or metric(base, b, G, T, rad)
    alt = metric(o, b, G, T, rad)
    if limit:
        n = min(ref[0]["output"], alt[0]["output"])
        ref = metric(base, b, G, T, rad, n)
        alt = metric(o, b, G, T, rad, n)
    v, m, ns, end, ade, path = alt
    v.update(
        new=len(m[1].keys() - ref[1][1].keys()),
        lost=len(ref[1][1].keys() - m[1].keys()),
    )
    for name, sel in mask.items():
        v[name + "_gt"] = sum(sel)
        v[name + "_H"] = sum(sel[g] for g in m[1])
    for i in m[0].keys() & ref[1][0].keys():
        l, j = ref[1][0][i], m[0][i]
        if len(G[i].traj):
            v.update(
                common=1,
                dFDE=end[j, i] - ref[3][l, i],
                dADE=ade[j, i] - ref[4][l, i],
                dMR=int(path[j, i] > 2) - int(ref[5][l, i] > 2),
            )
    if limit:
        v.update(equal_dH=v["hit"] - ref[0]["hit"], equal_dFP=v["fp"] - ref[0]["fp"])
    return v, ref, alt


def native_score():
    from projects.mmdet3d_plugin.datasets.evaluation.motion import motion_utils as mu
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes import NuScenes
    from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes

    gt, ec, info, ids = context()
    cfg, ds, _ = dataset("train")
    n = NuScenes(version=ds.version, dataroot=ds.data_root, verbose=False)
    subset = {a["t"] for sc in scenes(role) for a, o in load(sc)}
    ds.data_infos = [i for i in ds.data_infos if i["token"] in subset]
    ground = EvalBoxes()
    for t in gt.sample_tokens:
        if t in subset:
            ground.add_boxes(t, gt[t])
    old = mu.MotionMetricData.__init__

    def observe(self, *args, **kwargs):
        fr = sys._getframe(1)
        if fr.f_code is mu.accumulate.__code__:
            x = fr.f_locals
            records[x["class_name"]] = [
                int(x[k]) for k in ("traj_matched", "N_fp", "npos")
            ]
        return old(self, *args, **kwargs)

    mu.MotionMetricData.__init__ = observe
    path = D / (role + "native.json")
    done = read(path) if path.exists() else {}
    for arm in read(D / "config.json")["arms"]:
        if arm in done:
            continue
        buf = {}
        records = {}
        sig = hashlib.sha256()
        for sc in scenes(role):
            for a, outs in load(sc):
                o = outs.get(arm, outs["A"])
                for k in (*DET, "trajs_3d"):
                    sig.update(o[k].tobytes())
                buf[a["t"]] = dict(
                    img_bbox={k: torch.from_numpy(o[k]) for k in (*DET, "trajs_3d")}
                )
        alias = next((k for k, r in done.items() if r["sha"] == sig.hexdigest()), None)
        if alias:
            records = done[alias]["counts"]
            scores = done[alias]["scores"]
        else:
            raw = ds.format_motion_results(
                [buf[z["token"]] for z in ds.data_infos], thresh=0.2
            )
            pr = mu.load_prediction(raw, ec.max_boxes_per_sample, mu.MotionBox)[0]
            pr = filter_eval_boxes(n, add_center_dist(n, pr), ec.class_range)
            scores = native(ground, pr, ec)
            del raw, pr
        done[arm] = dict(
            sha=sig.hexdigest(), counts=records, scores=scores, alias=alias
        )
        save(path, done)
        print(arm, records)
    mu.MotionMetricData.__init__ = old


role = "train"

from scipy.optimize import linear_sum_assignment

ARMS = read(D / "config.json")["arms"]


def support(a, b, G, T, rad):
    x = transform(a["a"], T)
    g = np.array([v.translation for v in G]).reshape(-1, 3)
    dist = np.linalg.norm(x[:, None, :2] - g[None, :, :2], axis=-1)
    ok = (cls(a["c"]) == b) & (np.linalg.norm(x[:, :2] - ego[:2], axis=1) < rad)
    edges = (dist < 2) & ok[:, None]
    rows, cols = linear_sum_assignment(np.where(edges, dist, 10000))
    return (
        [set(np.flatnonzero(v)) for v in edges.T],
        {i: j for j, i in zip(rows, cols) if edges[j, i]},
        edges.sum(1),
        dist,
    )


def analyze():
    global ego
    gt, ec, info, ids = context()
    m = read(D.parent / "pnp_expanded_training_v1/dataset_manifest.json")
    poses = {
        v["token"]: np.array(v["ego2global_translation"])
        for v in get(Path(m["train_infos"]))["infos"]
    }
    anns = read(Path(m["dataset_root"]) / "v1.0-trainval/sample_annotation.json")
    ann = {v["token"]: v["prev"] for v in anns}
    present = {(v["sample_token"], v["instance_token"]) for v in anns}
    del anns
    tot = defaultdict(Counter)
    funnel = defaultdict(list)
    sing = []
    curve = defaultdict(list)
    forward = Counter()
    examples = {}
    samples = get(W / (role + "sample.pkl"))
    for sc in scenes(role):
        log = sc["log"]
        z = load(sc)
        single = load(sc, "single")
        print(sc["scene"], flush=True)
        for b, c in enumerate(C):
            hist = []
            rad = ec.class_range[c]
            for h, (a, out) in enumerate(z):
                t = a["t"]
                ego = poses[t]
                T = info[t]
                base = out["A"]
                G = [g for g in gt[t] if g.detection_name == c]
                u = [ids[g.uid] for g in G]
                assert len(set(u)) == len(u)
                edges, pair, deg, dist = support(a, b, G, T, rad)
                ref = metric(base, b, G, T, rad)
                center, hit = ref[1][:2]
                legal = set(base["query"][list(ref[2])])
                p = z[h - 1][0] if h else None
                w = set(p["weak"]) if h else set()
                perm = bool(w and p["stats"]["S0"][0] != p["stats"]["S0"][1])
                prev = hist[-1] if h else {}
                old = hist[-2] if h >= 2 else {}
                cur = {
                    key: (edges[i], pair.get(i), i in center, deg)
                    for i, key in enumerate(u)
                }
                strict = []
                short = []
                for i, key in enumerate(u):

                    def mark(name):
                        funnel[c, name].append((key, sc["scene"], log))

                    mark("GT")
                    e, j, _, d = prev.get(key, (set(), None, None, None))
                    weak = e & w
                    cont = {
                        l
                        for l in weak
                        if key in old and z[h - 2][0]["idx"][l] in old[key][0]
                    }
                    strict.append(bool(cont))
                    short.append(h < 4)
                    if not len(G[i].traj):
                        continue
                    mark("future")
                    if i in center:
                        continue
                    mark("gap")
                    if h:
                        mark("adjacent")
                    if h >= 4:
                        mark("four")
                    if not ann[G[i].uid]:
                        mark("first_annotation")
                    if any(key in y and y[key][2] for y in hist[-4:]):
                        mark("lost")
                    elif any((q["t"], key) in present for q, _ in z[max(0, h - 4) : h]):
                        mark("history_no_center")
                    if e:
                        mark("near")
                    if h and any(l in e and p["s"][l] < 0.2 for l in p["top"]):
                        mark("low_top")
                    if weak:
                        mark("M")
                        if j in weak:
                            mark("assigned")
                        if len(e) == 1 and d[next(iter(e))] == 1:
                            mark("unique")
                        if cont:
                            mark("continuous")
                            if j in cont and z[h - 2][0]["idx"][j] == old[key][1]:
                                mark("continuous_pair")
                                if (
                                    len(e) == len(old[key][0]) == 1
                                    and d[j] == old[key][3][old[key][1]] == 1
                                ):
                                    mark("continuous_unique")
                        if edges[i]:
                            mark("next_near")
                        if any(p["idx"][k] in weak for k in edges[i] if k < 600):
                            mark("same_slot")
                        if i in hit:
                            mark("next_hit")
                    mark(
                        "bucket_"
                        + (
                            "start"
                            if not h
                            else (
                                "absent"
                                if key not in prev
                                else (
                                    "no_edge"
                                    if not e
                                    else (
                                        "outside_W"
                                        if not weak
                                        else "broken" if not cont else "continuous"
                                    )
                                )
                            )
                        )
                    )
                inv = {
                    v[1]: k
                    for k, v in prev.items()
                    if k is not None and v[1] is not None
                }
                slot = {j: k for k, j in enumerate(p["idx"])} if h else {}
                if w:
                    for j in w:
                        if cls(p["c"][j]) != b:
                            continue
                        key = inv.get(j)
                        k = slot[j]
                        forward[c, "all"] += 1
                        status = (
                            "background_or_competing"
                            if key is None
                            else (
                                "present"
                                if key in cur
                                else "filtered" if (t, key) in present else "absent"
                            )
                        )
                        forward[c, status] += 1
                        if key in cur:
                            forward[
                                c,
                                (
                                    "same"
                                    if cur[key][1] == k
                                    else (
                                        "switch"
                                        if k in pair.values()
                                        else (
                                            "changed_slot"
                                            if cur[key][1] != None
                                            else "unassigned"
                                        )
                                    )
                                ),
                            ] += 1
                            i = u.index(key)
                            forward[
                                c,
                                (
                                    "wrong_class"
                                    if cls(a["c"][k]) != b
                                    else "too_far" if dist[k, i] >= 2 else "supported"
                                ),
                            ] += 1
                        r = j
                        tag = "full4"
                        for l in range(h - 2, h - 6, -1):
                            if l < 0:
                                tag = "short"
                                break
                            if r >= 600:
                                tag = "unknown"
                                break
                            r = z[l][0]["idx"][r]
                            if r in hist[l][None]:
                                tag = "prior_output"
                                break
                        forward[c, "chain_" + tag] += 1
                    for seed in range(3):
                        J, U, _ = p["stats"]["S" + str(seed)]
                        for j, l in zip(J, U):
                            if j != l and cls(p["c"][j]) == b:
                                forward[c, "swaps"] += 1
                                if any(
                                    j in v[0] and l in v[0]
                                    for key, v in prev.items()
                                    if key != None
                                ):
                                    forward[c, "possible_same"] += 1
                xyz = (
                    np.array([g.translation for g in G]).reshape(-1, 3) - T[:3, 3]
                ) @ T[:3, :3]
                group = (
                    (
                        np.linalg.norm(xyz[:, None, :2] - xyz[None, :, :2], axis=-1) < 2
                    ).sum(1)
                    > 1
                    if b
                    else np.array([g.ego_dist >= 30 for g in G], bool)
                )
                mask = dict(
                    strict=strict, short=short, far_dense=group, near_sparse=~group
                )
                cache = {}
                for arm in ARMS:
                    o = out.get(arm, base)
                    if id(o) not in cache:
                        v, _, alt = compare(o, base, b, G, T, rad, mask, ref=ref)
                        eq = (
                            compare(o, base, b, G, T, rad, {}, True)[0]
                            if v["output"] != ref[0]["output"]
                            else None
                        )
                        for q in ("hit", "fp"):
                            v["equal_" + q] = (
                                eq["equal_dH" if q == "hit" else "equal_dFP"]
                                if eq
                                else v[q] - ref[0][q]
                            )
                        v.update(
                            frames=1,
                            changed_frames=int(
                                any(not np.array_equal(base[k], o[k]) for k in base)
                            ),
                        )
                        cache[id(o)] = v, alt
                    v, alt = cache[id(o)]
                    for mode, yes in [
                        ("all", True),
                        ("action", bool(w)),
                        ("perm", perm),
                    ]:
                        if yes:
                            tot[mode, arm, c, log].update(v)
                    if arm in (
                        "A",
                        "E",
                        "G",
                        "H",
                        "High",
                        "Matched",
                        "S0",
                        "S1",
                        "S2",
                        "Rnd0",
                        "Rnd1",
                        "Rnd2",
                        "Norm0",
                        "Norm1",
                        "Norm2",
                    ):
                        cm, hm = alt[1][:2]
                        curve[arm, c].extend(
                            (o["scores_3d"][j], j in hm.values(), j not in cm.values())
                            for j in alt[2]
                        )
                for j in samples.get(p["t"], []) if h else []:
                    if cls(p["c"][j]) != b:
                        continue
                    for kind in "EH":
                        o = single[h][1][kind + str(j)]
                        alt = metric(o, b, G, T, rad)
                        k = slot[j]
                        key = inv.get(j)
                        r = dict(
                            log=log,
                            scene=sc["scene"],
                            sample=t,
                            row=j,
                            k=k,
                            arm=kind,
                            cls=c,
                            far=p["dist"][j] >= 30,
                            trigger=j in p["trigger"],
                            stable=False,
                            status="unassigned" if key is None else "missing",
                            **{
                                "d" + x: alt[0][x] - ref[0][x]
                                for x in (
                                    "hit",
                                    "tp",
                                    "fp",
                                    "duplicate",
                                    "other",
                                    "path",
                                )
                            },
                        )
                        sing.append(r)
                        if key not in cur:
                            continue
                        i = u.index(key)
                        r["ambiguous"] = len(prev[key][0]) > 1 or prev[key][3][j] > 1
                        inspect_row(r, base, o, ref, alt, G, i, xyz, k)
                        for typ, yes in [
                            ("success", r["gain"] == 1),
                            ("failure", r["gain"] == -1),
                            ("ambiguous", r["ambiguous"]),
                            (
                                "null",
                                not r["gain"] and not r["center"] and not r["dhit"],
                            ),
                        ]:
                            rank = H((log, t, j, kind))
                            if yes and (typ not in examples or rank < examples[typ][0]):
                                examples[typ] = (
                                    rank,
                                    r,
                                    p["a"][j, :2],
                                    xyz[i, :2],
                                    base,
                                    o,
                                    ref[1][0].get(i),
                                    alt[1][0].get(i),
                                    p["time"],
                                    a["time"],
                                    a["a"][k, :2],
                                )
                cur[None] = legal
                hist.append(cur)
    write(W / "analysis.pkl", (tot, funnel, sing, curve, forward, examples))


def inspect_row(r, A, B, a, b, G, i, x, k):
    ca, ha = a[1][:2]
    cb, hb = b[1][:2]
    l = ca.get(i)
    j = cb.get(i)
    r.update(
        center=int(j != None) - int(l != None),
        gain=int(i in hb) - int(i in ha),
        others_plus=len(hb.keys() - ha.keys() - {i}),
        others_minus=len(ha.keys() - hb.keys() - {i}),
        endpoint_fail=int(j != None and i not in hb),
        competition=sum(i in v for v in b[2].values())
        - sum(i in v for v in a[2].values()),
    )
    for name, row in [("source", k), ("fixed", A["query"][l] if l != None else None)]:

        def locate(o, m):
            return next(
                (q for q in m[2] if o["query"][q] == row and i in m[2][q]), None
            )

        q, z = locate(A, a), locate(B, b)
        if q != None and z != None and len(G[i].traj):
            r[name] = a[3][q, i] - b[3][z, i]
    if l == None or j == None:
        r["status"] = (
            "recovered" if j != None else "lost" if l != None else "both_missing"
        )
        return
    if not len(G[i].traj):
        r["status"] = "no_future"
        return
    y = A["boxes_3d"][l]
    z = B["boxes_3d"][j]
    delta = y[:2] - z[:2]
    same = A["query"][l] == B["query"][j]
    cat = A["labels_3d"][l] == B["labels_3d"][j]
    ds = abs(A["scores_3d"][l] - B["scores_3d"][j])
    err = lambda box: np.linalg.norm(box[:2] - x[i, :2])
    pos = B["trajs_3d"][j]
    n = len(G[i].traj)
    r.update(
        status="common",
        stable=same and cat and np.linalg.norm(delta) <= 0.1 and ds <= 0.02,
        same=same,
        category=cat,
        score=ds,
        motion=np.linalg.norm(delta),
        velocity=np.linalg.norm(y[7:] - z[7:]),
        yaw=abs(np.angle(np.exp(1j * (y[6] - z[6])))),
        det=err(y) - err(z),
        fde=a[3][l, i] - b[3][j, i],
        ade=a[4][l, i] - b[4][j, i],
        mr=int(a[5][l, i] > 2) - int(b[5][j, i] > 2),
        origin=a[3][l, i]
        - np.linalg.norm(pos[:, n - 1] + delta - G[i].traj[-1], axis=-1).min(),
        modes=np.linalg.norm(pos - A["trajs_3d"][l], axis=-1).mean(),
    )


def report():
    tot, funnel, sing, curve, forward, examples = get(W / "analysis.pkl")
    logs = sorted({s["log"] for s in scenes(role)})
    n = len(logs)
    weights = np.vstack(
        [
            np.ones(n),
            np.eye(n),
            1 - np.eye(n),
            np.array(
                [
                    np.bincount(x, minlength=n)
                    for x in np.random.default_rng(20261215).integers(n, size=(5000, n))
                ]
            ),
        ]
    )

    def interval(v):
        x = v[-5000:]
        ok = np.isfinite(x)
        return dict(
            point=v[0],
            lo=np.nanpercentile(x, 2.5),
            hi=np.nanpercentile(x, 97.5),
            invalid=int((~ok).sum()),
        )

    table(
        "lineage_funnel",
        [
            dict(
                cls=c,
                stage=k,
                n=len(x),
                instances=len(set(i[0] for i in x)),
                scenes=len(set(i[1] for i in x)),
                logs=len(set(i[2] for i in x)),
            )
            for (c, k), x in funnel.items()
        ],
    )
    table("forward", [dict(cls=c, stage=k, n=v) for (c, k), v in forward.items()])
    table(
        "log_counts",
        [dict(scope=s, arm=a, cls=c, log=l, **v) for (s, a, c, l), v in tot.items()],
    )
    native_results = read(D / (role + "native.json"))
    parity = {}
    rows = []
    ci = []
    loo = []
    ctrl = []
    ratios = lambda x, y: np.divide(x, y, out=np.full_like(x, np.nan), where=y > 0)
    for scope in ("all", "action", "perm"):
        metrics = {}
        for arm in ARMS:
            for c in C:
                vv = [tot[scope, arm, c, l] for l in logs]
                keys = sorted(set().union(*vv))
                agg = dict(
                    zip(
                        keys, (weights @ np.array([[v[k] for k in keys] for v in vv])).T
                    )
                )
                if scope == "all":
                    actual = [int(agg[k][0]) for k in ("hit", "fp", "gt")]
                    parity[arm + "_" + c] = dict(
                        independent=actual,
                        native=native_results[arm]["counts"][c],
                        ok=actual == native_results[arm]["counts"][c],
                    )
                for f, u, v in [
                    ("H", "hit", "gt"),
                    ("FP", "fp", "gt"),
                    ("coverage", "path", "full"),
                    ("ADE", "dADE", "common"),
                    ("FDE", "dFDE", "common"),
                    ("MR", "dMR", "common"),
                ]:
                    metrics[arm, c, f] = ratios(agg[u], agg[v])
                metrics[arm, c, "FP"] *= -0.5
                metrics[arm, c, "EPA"] = metrics[arm, c, "H"] + metrics[arm, c, "FP"]
                metrics[arm, c, "equal"] = ratios(
                    agg["equal_hit"] - 0.5 * agg["equal_fp"], agg["gt"]
                )
                rows.append(
                    dict(
                        scope=scope,
                        arm=arm,
                        cls=c,
                        **{k: v[0] for k, v in agg.items()},
                        EPA=metrics[arm, c, "EPA"][0],
                        coverage=metrics[arm, c, "coverage"][0],
                    )
                )
            for r in rows[-2:]:
                r["macro"] = np.mean([x["EPA"] for x in rows[-2:]])
        for x, y in [
            ("E", "A"),
            ("H", "A"),
            ("G", "A"),
            ("G", "E"),
            ("G", "Rnd"),
            ("E", "S"),
            ("E", "Norm"),
            ("High", "Matched"),
            ("High", "A"),
            ("S", "A"),
            ("Rnd", "A"),
        ]:
            for f in ("EPA", "H", "FP", "coverage", "FDE", "ADE", "MR", "equal"):
                if f == "equal" and y != "A":
                    continue

                def value(k, c):
                    return (
                        metrics[k, c, f]
                        if k in ARMS
                        else np.mean([metrics[k + str(i), c, f] for i in range(3)], 0)
                    )

                d = {c: value(x, c) - value(y, c) for c in C}
                d["macro"] = np.mean(list(d.values()), 0)
                for c, z in d.items():
                    key = dict(scope=scope, pair=x + "-" + y, cls=c, metric=f)
                    ci.append(dict(**key, **interval(z)))
                    if f == "EPA":
                        loo.extend(
                            dict(**key, log=l, alone=z[i + 1], without=z[n + i + 1])
                            for i, l in enumerate(logs)
                        )
    save(D / "parity.json", parity)
    table("single_step_metrics", rows)
    table("paired_ci", ci)
    table("leave_one_log_out", loo)
    for (arm, c), values in curve.items():
        scores, hits, fps = np.array(sorted(values, reverse=True)).T
        ix = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        target = parity["A_" + c]["independent"][1]
        j = ix[np.argmin(abs(fps.cumsum()[ix] - target))]
        ctrl.append(
            dict(
                arm=arm,
                cls=c,
                score=scores[j],
                fp=fps[: j + 1].sum(),
                H=hits[: j + 1].sum(),
                gap=fps[: j + 1].sum() - target,
                epa=(hits[: j + 1].sum() - 0.5 * fps[: j + 1].sum())
                / parity["A_" + c]["independent"][2],
            )
        )
    table("controls", ctrl)
    summary = []
    dis = []
    trigger = []
    for arm in "EH":
        q = [r for r in sing if r["arm"] == arm]
        for c in (*C, "all"):
            p = [r for r in q if c == "all" or r["cls"] == c]
            dis.append(
                dict(
                    arm=arm,
                    cls=c,
                    n=len(p),
                    **Counter(r["status"] for r in p),
                    **Counter(
                        "det%d_pred%d" % (np.sign(r["det"]), np.sign(r["fde"]))
                        for r in p
                        if "fde" in r
                    ),
                    **{
                        k: sum(r.get(k, 0) for r in p)
                        for k in (
                            "dhit",
                            "dtp",
                            "dfp",
                            "dduplicate",
                            "dother",
                            "dpath",
                            "others_plus",
                            "others_minus",
                            "endpoint_fail",
                        )
                    },
                    **Counter("local_%d" % r["gain"] for r in p if "gain" in r),
                )
            )
            for zone in ("all", "near", "far"):
                z = [r for r in p if zone == "all" or r["far"] == (zone == "far")]
                dif = {}
                for tag in ("free", "stable", "on", "off"):
                    v = [
                        r
                        for r in z
                        if "fde" in r
                        and (
                            tag == "free"
                            or r["stable"]
                            and (tag == "stable" or r["trigger"] == (tag == "on"))
                        )
                    ]
                    result = dict(
                        arm=arm,
                        cls=c,
                        zone=zone,
                        subset=tag,
                        n=len(v),
                        logs=len(set(i["log"] for i in v)),
                    )
                    for k in (
                        "fde",
                        "origin",
                        "ade",
                        "mr",
                        "velocity",
                        "yaw",
                        "competition",
                        "score",
                        "motion",
                        "modes",
                        "same",
                        "category",
                        "fixed",
                        "source",
                    ):
                        vals = [
                            i[k]
                            for i in (
                                z if tag == "free" and k in ("fixed", "source") else v
                            )
                            if k in i
                        ]
                        if vals:
                            result[k] = np.mean(vals)
                            result[k + "_n"] = len(vals)
                    for k in ("fde", "origin"):
                        for sign in (1, -1):
                            a = [i for i in v if sign * i[k] >= 0.1]
                            label = k + ("_better" if sign > 0 else "_worse")
                            result[label] = len(a)
                            result[label + "_logs"] = len(set(i["log"] for i in a))
                            result[label + "_sum"] = sum(abs(i[k]) for i in a)
                        dif[tag, k] = ratios(
                            weights
                            @ np.array(
                                [sum(i[k] for i in v if i["log"] == l) for l in logs]
                            ),
                            weights
                            @ np.array([sum(i["log"] == l for i in v) for l in logs]),
                        )
                    summary.append(result)
                for k in ("fde", "origin"):
                    for label, x in [
                        ("on-off", dif["on", k] - dif["off", k]),
                        ("on", dif["on", k]),
                        ("off", dif["off", k]),
                    ]:
                        trigger.append(
                            dict(
                                arm=arm,
                                cls=c,
                                zone=zone,
                                metric=k,
                                contrast=label,
                                **interval(x),
                            )
                        )
    table("single_row_effects", summary)
    table("forecast_detection_disagreement", dis)
    table("trigger", trigger)
    print("parity errors", [(k, x) for k, x in parity.items() if not x["ok"]])


def assets():
    import re

    res = [json.loads(x) for x in (W / "resources.jsonl").read_text().splitlines()]
    meta = dict(
        weight=read(MODELS)["A0"],
        protocol=P,
        config=sha(CFG),
        base=read(D / "config.json")["base"],
        preregistration="c18dcad0c115005cb72816a05dd2303013cd858b",
        training=0,
        root=str(W),
        files={},
        split=sha(D.parent / "facs_pnp_v1_1/split_manifest.json"),
        T2=sha(D.parent / "pnp_expanded_training_v1/dataset_manifest.json"),
    )
    rc = dict(
        sample_seconds=10,
        gpu_used_MiB=max(int(x["gpu"].split(",")[0]) for x in res),
        rss=max(x["rss"] for x in res),
        **{k + "_min": min(x[k] for x in res) for k in ["ram", "home", "work"]},
    )
    for stage in ("check", "main", "single"):
        num = Counter()
        peak = Counter()
        elig = Counter()
        for path in sorted(W.glob(stage + "scene*.pkl")):
            sig, z, r = get(path)
            assert sig == P
            num.update(r["calls"])
            num.update(seconds=r["seconds"], scenes=1)
            meta["state"] = r["before"]
            for k in ("allocated", "reserved"):
                peak[k] = max(peak[k], r[k])
            for h, (a, out) in enumerate(z):
                num.update(
                    branch_requests=len(out) - 1,
                    identity_copies=len(ARMS) - len(out) if stage != "single" else 0,
                )
                if a["valid"]:
                    inherited = set(a["idx"]) & set(range(600))
                    top = set(a["top"])
                    num.update(
                        not_top=len(inherited - top),
                        other_class=sum(
                            int(cls(a["c"][j]) == 2) for j in inherited & top
                        ),
                        high=sum(
                            int(cls(a["c"][j]) < 2 and a["s"][j] >= 0.2)
                            for j in inherited & top
                        ),
                    )
                if h + 1 == len(z):
                    continue
        rc[stage] = dict(
            **num, **peak, reused=num["branch_requests"] + num["images"] - num["head"]
        )
    for p in W.rglob("*"):
        if (
            p.name not in ("assets.log", "resources.jsonl")
            and p.is_file()
            and p.suffix in (".pkl", ".so", ".log", ".jsonl")
        ):
            meta["files"][str(p.relative_to(W))] = [p.stat().st_size, sha(p)]
            if p.suffix == ".log":
                rc[p.name] = re.findall(
                    r"Elapsed .*?time .*?: (.*)", p.read_text(errors="ignore")
                )
    rc["end_bytes"] = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    rc["work_free"] = shutil.disk_usage(".").free
    rc["home_free"] = shutil.disk_usage(W).free
    save(D / "resource_summary.json", rc)
    save(D / "manifest.json", meta)


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "figure.dpi": 145,
        }
    )
    tot, funnel, sing, curve, forward, examples = get(W / "analysis.pkl")

    def finish(name):
        plt.tight_layout()
        plt.savefig(D / (name + ".png"))
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, c in zip(axes, C):
        steps = [
            "gap",
            "adjacent",
            "near",
            "low_top",
            "M",
            "continuous",
            "continuous_pair",
            "continuous_unique",
        ]
        bars = ax.barh(steps, [len(funnel[c, k]) for k in steps], color="#167677")
        ax.invert_yaxis()
        ax.bar_label(bars, padding=3)
        ax.margins(x=0.23)
        ax.set_title(c + " | GT observations")
    finish("funnel")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, c in zip(axes, C):
        keys = ["A", "H", "E", "S", "G"]

        def score(k):
            q = [
                v
                for (s, a, g, l), v in tot.items()
                if s == "all" and g == c and (a == k or k == "S" and a.startswith(k))
            ]
            return (
                np.array([sum(v[f] for v in q) for f in ("hit", "fp")])
                / sum(v["gt"] for v in q)
                * [1, -0.5]
            )

        y = np.array(list(map(score, keys)))
        for i, k in enumerate(["H / GT", "-0.5 FP / GT"]):
            ax.bar(np.arange(5) + (i - 0.5) * 0.36, y[:, i] - y[0, i], 0.36, label=k)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(5), [k + "\n%.5f" % v for k, v in zip(keys, y.sum(1))])
        ax.set_title(c + " | change vs A (EPA below)")
        ax.legend()
    finish("components")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, k in zip(axes, "HE"):
        x, y = (
            np.array(
                [(i["det"], i["fde"]) for i in sing if i["arm"] == k and "fde" in i]
            )
            .reshape(-1, 2)
            .T
        )
        ax.scatter(x, y, s=9, alpha=0.6)
        ax.axhline(0, c="k", lw=0.5)
        ax.axvline(0, c="k", lw=0.5)
        for i in (-1, 1):
            for j in (-1, 1):
                ax.text(
                    0.5 + 0.4 * i,
                    0.5 + 0.4 * j,
                    str(sum((x * i > 0) & (y * j > 0))),
                    transform=ax.transAxes,
                    bbox=dict(fc="white"),
                )
        ax.set(
            xlabel="center improvement (m)",
            ylabel="minFDE improvement (m)",
            title=k + " | common n=" + str(len(x)),
        )
    finish("disagreement")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    m = read(D.parent / "pnp_expanded_training_v1/dataset_manifest.json")
    from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global

    T = {i["token"]: get_T_global(i) for i in get(Path(m["train_infos"]))["infos"]}
    examples.update(get(W / "examples.pkl"))
    before = {
        a["t"]: p["t"]
        for sc in scenes(role)
        for (p, _), (a, _) in zip(load(sc), load(sc)[1:])
    }
    for ax, key in zip(axes.flat, ["success", "failure", "ambiguous", "null"]):
        if key not in examples:
            ax.set_title(key + " | no eligible case")
            continue
        _, r, x, g, A, B, l, j, t, u, y = examples[key]
        M = np.linalg.inv(T[r["sample"]]) @ T[before[r["sample"]]]
        x = (M @ np.r_[x, 0, 1])[:2]
        ax.plot(*np.array([x, y]).T, "o--", label="source → next row")
        ax.scatter(*g, marker="*", s=120, c="black", label="next GT")
        for o, i, name, col in [(A, l, "A", "#d7592d"), (B, j, r["arm"], "#096d75")]:
            if i is None:
                ax.plot([], [], color=col, label=name + " missing")
                continue
            ax.scatter(*o["boxes_3d"][i, :2], color=col, label=name)
            for path in o["trajs_3d"][i]:
                ax.plot(*path.T, color=col, alpha=0.4)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=7)
        ax.set_title(
            f"{key} | {r['scene']} | slot {r['row']} → row {r['row']} → k {r['k']}\n{t} → {u}",
            fontsize=9,
        )
    finish("cases")
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axis("off")
    for x, y, msg in [
        (0.13, 0.78, "t−1 cache (detach)\nactual gather → u"),
        (0.47, 0.78, "t refinement → v\nTop600 → slot k"),
        (0.84, 0.78, "A stream t+1\nrestore after fork"),
        (0.47, 0.23, "private copy at t\nwrite feature k only"),
        (0.84, 0.23, "replay t+1 heads\ndiscard state"),
        (0.13, 0.23, "sealed outputs + GT\noffline diagnosis"),
    ]:
        ax.text(
            x,
            y,
            msg,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=.6",
                fc="#ffedcc" if x == 0.13 and y < 0.5 else "#d3eeee",
            ),
        )
    for a, b in [
        ((0.23, 0.78), (0.36, 0.78)),
        ((0.58, 0.78), (0.73, 0.78)),
        ((0.47, 0.59), (0.47, 0.43)),
        ((0.58, 0.23), (0.73, 0.23)),
        ((0.36, 0.23), (0.25, 0.23)),
    ]:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))
    finish("flow")


def verify():
    test()
    from types import SimpleNamespace

    bank = SimpleNamespace(
        cached_feature=torch.ones(1, 600, 256), confidence=torch.ones(1, 600)
    )
    idx = torch.arange(600)
    rec = dict(cacheidx=idx, update_instance_ididx=idx, v=torch.ones(900, 256))
    raw = dict(
        s=torch.zeros(900), c=torch.zeros(900, dtype=torch.long), p=torch.ones(900)
    )

    def plan(rows):
        return plans("t", "sc", raw, rows, rec, bank, np.zeros(900))[0]

    assert not plan([0])
    rec.update(u=torch.zeros(600, 256), hist=torch.ones(600))
    assert not plan([600])
    z = plan([1])
    assert torch.equal(z["S0"][1], z["E"][1])
    z["E"][1].zero_()
    assert rec["v"].min() == 1 and bank.cached_feature.min() == 1
    del rec["u"]
    assert not plan([0])
    assert np.isnan(np.divide(0.0, 0.0, out=np.array(np.nan), where=False))
    m = read(D.parent / "pnp_expanded_training_v1/dataset_manifest.json")
    root = Path(m["dataset_root"]) / "v1.0-trainval"
    samples = {v["token"]: v for v in read(root / "sample.json")}
    scene = {v["token"]: v for v in read(root / "scene.json")}
    from nuscenes.utils.splits import val

    split = scenes("train") + scenes("cal")
    seen = set()
    logs = defaultdict(set)
    frames = Counter()
    for sc in split:
        s = scene[sc["token"]]
        assert (
            s["name"] == sc["scene"]
            and s["name"] not in val
            and s["log_token"] == sc["log"]
        )
        tok = s["first_sample_token"]
        prev = ""
        ts = 0
        seq = []
        while tok:
            r = samples[tok]
            assert (
                tok not in seen
                and r["prev"] == prev
                and ts < r["timestamp"]
                and r["scene_token"] == sc["token"]
            )
            seq.append(tok)
            seen.add(tok)
            prev, tok, ts = tok, r["next"], r["timestamp"]
        assert prev == s["last_sample_token"] and len(seq) == sc["frames"]
        logs[sc["role"]].add(sc["log"])
        frames[sc["role"]] += len(seq)
        if sc["role"] == role:
            assert seq == [a["t"] for a, o in load(sc)]
            assert (
                sha(W / ("main" + sc["scene"] + ".pkl"))
                == read(D / "trainseal.json")["inputs"][sc["scene"]]
            )
    assert (
        len(seen) == 4034
        and len(split) == 100
        and frames[role] == 3594
        and len(logs[role]) == 40
        and len(set.union(*logs.values())) == 49
        and sum(map(len, logs.values())) == 49
    )
    assert sha(W / "trainsample.pkl") == read(D / "trainseal.json")["single"]
    print("verified", frames)


def extra():
    tot, funnel, sing, curve, forward, examples = get(W / "analysis.pkl")
    rows = []
    for arm in "EH":
        for c in C:
            for key in ("stable", "all", "on", "off"):
                v = [
                    r
                    for r in sing
                    if r["arm"] == arm
                    and r["cls"] == c
                    and (
                        key == "all"
                        or r["stable"]
                        and (key == "stable" or r["trigger"] == (key == "on"))
                    )
                ]
                for k in (
                    "gain",
                    "center",
                    "competition",
                    "det",
                    "fde",
                    "origin",
                    "fixed",
                    "source",
                    "dpath",
                    "dduplicate",
                    "dother",
                    "others_plus",
                    "others_minus",
                    "dhit",
                    "dfp",
                ):
                    x = [r[k] for r in v if k in r]
                    rows.append(
                        dict(
                            arm=arm,
                            cls=c,
                            subset=key,
                            stat=k,
                            n=len(x),
                            missing=len(v) - len(x),
                            minus=sum(i < 0 for i in x),
                            plus=sum(i > 0 for i in x),
                            zero=sum(i == 0 for i in x),
                            mean=np.mean(x) if x else "NA",
                        )
                    )
    table("local", rows)
    for c in C:
        assert sum(
            len(v) for (b, k), v in funnel.items() if b == c and k.startswith("bucket_")
        ) == len(funnel[c, "gap"])
        assert (
            sum(
                forward[c, k]
                for k in ("present", "absent", "filtered", "background_or_competing")
            )
            == forward[c, "all"]
        )
    assert all(v["ok"] for v in read(D / "parity.json").values())
    assert len(sing) == 2 * read(D / "trainseal.json")["count"]


def frame_cases():
    global ego
    gt, ec, info, ids = context()
    m = read(D.parent / "pnp_expanded_training_v1/dataset_manifest.json")
    poses = {
        v["token"]: np.array(v["ego2global_translation"])
        for v in get(Path(m["train_infos"]))["infos"]
    }
    ex = {}
    for sc in scenes(role):
        z = load(sc)
        for (p, _), (a, o) in zip(z, z[1:]):
            if not p["weak"]:
                continue
            t = a["t"]
            T = info[t]
            A = o["A"]
            B = o["E"]
            for b, c in enumerate(C):
                G = [g for g in gt[t] if g.detection_name == c]
                ego = poses[t]
                ref, alt = [metric(x, b, G, T, ec.class_range[c])[1] for x in (A, B)]
                changed = ref[1].keys() ^ alt[1].keys()
                if not changed:
                    continue
                F = [g for g in gt[p["t"]] if g.detection_name == c]
                ego = poses[p["t"]]
                edges, pair, *_ = support(p, b, F, info[p["t"]], ec.class_range[c])
                assigned = {ids[F[i].uid]: j for i, j in pair.items() if j in p["weak"]}
                for i in changed:
                    j = assigned.get(ids[G[i].uid])
                    if j is None:
                        continue
                    k = list(p["idx"]).index(j)
                    g = ((np.array(G[i].translation) - T[:3, 3]) @ T[:3, :3])[:2]
                    key = "success" if i in alt[1] else "failure"
                    rank = H((sc["log"], t, j, "E"))
                    if key not in ex or rank < ex[key][0]:
                        r = dict(arm="E frame", row=j, k=k, scene=sc["scene"], sample=t)
                        ex[key] = (
                            rank,
                            r,
                            p["a"][j, :2],
                            g,
                            A,
                            B,
                            ref[1].get(i, ref[0].get(i)),
                            alt[1].get(i, alt[0].get(i)),
                            p["time"],
                            a["time"],
                            a["a"][k, :2],
                        )
    print("full frame examples", list(ex))
    write(W / "examples.pkl", ex)
