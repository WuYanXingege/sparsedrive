from reproduction.facs_export import *
from reproduction.facs import cls, sha, get
from reproduction.pnp_state_scene import BANK_FIELDS, QUEUE_FIELDS
import copy, random, json

W = Path("/home/ee615/pnp_memory_write_audit_v1")
D = DOC.parent / W.name
P = sha(D / "protocol.md") + sha(D / "config.json")
H = lambda x: hashlib.sha256(str(x).encode()).hexdigest()
arr = lambda v: v.detach().cpu().numpy().copy()


def write(p, x):
    with p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(x, f, 5)
    p.with_suffix(".tmp").replace(p)


def trace(bank):
    rec = {}
    for name in ("get", "update", "cache", "get_instance_id", "update_instance_id"):

        def wrap(*a, fn=getattr(bank, name), key=name, **kw):
            rec[key] = True
            if key == "update" and bank.cached_feature is not None and bank.mask.item():
                rec["u"] = bank.cached_feature[0].clone()
                rec["hist"] = bank.confidence[0].clone() * 0.6
            old = torch.topk

            def tap(*v, **x):
                o = old(*v, **x)
                rec[key + "idx"] = o.indices[0].clone()
                return o

            torch.topk = tap
            try:
                o = fn(*a, **kw)
            finally:
                torch.topk = old
            if key == "update" and "u" in rec:
                assert torch.equal(o[0][0, :600], rec["u"])
            if key == "cache":
                rec["v"] = a[0][0].clone()
                assert torch.equal(rec["v"][rec["cacheidx"]], bank.cached_feature[0])
            return o

        setattr(bank, name, wrap)
    return rec


def plans(t, sc, r, ix, rec, bank, dist):
    idx = rec["cacheidx"]
    rows = arr(idx)
    slot = {j: k for k, j in enumerate(rows)}
    assert len(rows) == 600 and rec["v"].shape == (900, 256)
    assert torch.equal(idx, rec["update_instance_ididx"])
    s, c = arr(r["s"]), cls(arr(r["c"]))
    sel = sorted(j for j in ix if j in slot and j < 600 and c[j] < 2 and "u" in rec)
    weak = [j for j in sel if s[j] < 0.2]
    high = [j for j in sel if s[j] >= 0.2]
    info = dict(
        idx=rows,
        top=ix,
        weak=weak,
        valid="u" in rec,
        rank=arr(bank.confidence[0]),
        hist=arr(rec["hist"]) if "u" in rec else None,
        update=arr(rec["updateidx"]) if "updateidx" in rec else None,
        dist=dist,
        source=H(arr(bank.cached_feature).tobytes()),
    )
    out = {}
    stats = {}
    if not weak:
        return out, info
    u = rec["u"].float()
    v = rec["v"].float()
    p = arr(r["p"])
    trig = [j for j in weak if info["hist"][j] > p[j]]

    def add(key, J, U=None):
        if not J:
            return
        x = u[J if U is None else U]
        y = v[J]
        z = (x + y) * 0.5
        if key == "H":
            z = x
        if key == "N":
            z = y
        if key.startswith("Norm"):
            n = z.norm(dim=1, keepdim=True)
            z = z * torch.where(
                n > 0, ((u[J] + y) * 0.5).norm(dim=1, keepdim=True) / n, 1.0
            )
        out[key] = ([slot[j] for j in J], z.to(bank.cached_feature.dtype))
        stats[key] = (
            J,
            U,
            arr(
                torch.stack(
                    [
                        y.norm(dim=1),
                        z.norm(dim=1),
                        (z - y).norm(dim=1),
                        torch.cosine_similarity(y, z),
                        (
                            torch.nn.functional.layer_norm(z, (256,))
                            - torch.nn.functional.layer_norm(y, (256,))
                        ).norm(dim=1),
                    ],
                    1,
                )
            ),
        )

    for k in ["N", "H", "E"]:
        add(k, weak)
    add("G", trig)
    groups = {}
    for j in weak:
        groups.setdefault(
            (int(c[j]), bool(dist[j] >= 30), bool(s[j] >= 0.1)), []
        ).append(j)
    for seed in range(3):
        mapping = {}
        for g, l in groups.items():
            z = l.copy()
            random.Random(H((seed, sc, t, g))).shuffle(z)
            mapping.update(zip(z, z[1:] + z[:1]))
        U = [mapping[j] for j in weak]
        for k in ("S", "Norm"):
            add(k + str(seed), weak, U)
        rnd = []
        for b in range(2):
            rnd += random.Random(H((seed, sc, t, b))).sample(
                [j for j in weak if c[j] == b], sum(c[j] == b for j in trig)
            )
        add("Rnd" + str(seed), rnd)
    pairs = []
    for same in (True, False):
        for j in weak:
            if j in dict(pairs):
                continue
            k = next(
                (
                    k
                    for k in high
                    if c[j] == c[k] and (not same or (dist[j] >= 30) == (dist[k] >= 30))
                ),
                None,
            )
            if k is not None:
                pairs.append((j, k))
                high.remove(k)
    add("High", [k for j, k in pairs])
    add("Matched", [j for j, k in pairs])
    info.update(stats=stats, trigger=trig)
    return out, info


def scenes(role):
    return sorted(
        [
            x
            for x in read(D.parent / "facs_pnp_v1_1/split_manifest.json")
            if x["role"] == role
        ],
        key=lambda x: H(x["token"]),
    )


@torch.no_grad()
def run(mode="check", role="train"):
    from pyquaternion import Quaternion

    cfg, ds, m = dataset("train")
    spec = read(MODELS)["A0"]
    net = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    wrap_fp16_model(net)
    load_strict_model(net, spec["path"], spec["sha256"])
    net.cuda().eval().requires_grad_(False)
    head = net.head
    mp = head.motion_plan_head
    bank = head.det_head.instance_bank
    rec = trace(bank)
    boundary = SceneReset(net, ds)
    objs = (
        [(x, BANK_FIELDS) for x in (bank, head.map_head.instance_bank)]
        + [(mp.instance_queue, QUEUE_FIELDS)]
        + [(x, ("dn_metas",)) for x in boundary.samplers.values()]
    )
    state = lambda: [[getattr(x, k) for k in keys] for x, keys in objs]

    def snap():
        return (
            copy.deepcopy(state()),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(),
            np.random.get_state(),
            random.getstate(),
        )

    def restore(z):
        for (x, keys), vals in zip(objs, copy.deepcopy(z[0])):
            for k, v in zip(keys, vals):
                setattr(x, k, v)
        torch.set_rng_state(z[1])
        torch.cuda.set_rng_state(z[2])
        np.random.set_state(z[3])
        random.setstate(z[4])

    def signature():
        return digest((str(i), v) for i, v in enumerate(flat(state())))

    def flat(z):
        if torch.is_tensor(z):
            yield z
        elif isinstance(z, (list, tuple)):
            for v in z:
                yield from flat(v)

    def step():
        rec.clear()
        det, maps, motion, plan = head(fmap, data)
        r = raw(det, motion)
        b = head.det_head.post_process(det)[0]
        mr, pr = mp.post_process(det, motion, plan, data)
        ids, order = r["ids"].sort()
        ix = order[torch.searchsorted(ids, b["instance_ids"].cuda())]
        assert torch.equal(r["ids"][ix].cpu(), b["instance_ids"].cpu()) and torch.equal(
            r["s"][ix].cpu(), b["scores_3d"].cpu()
        )
        assert len(ix.unique()) == 300 and torch.equal(
            r["y"][ix].cpu(), mr[0]["trajs_3d"].cpu()
        )
        b.update(mr[0])
        keep = b["scores_3d"] >= 0.2
        out = {k: arr(b[k].cpu()[keep.cpu()]) for k in (*DET, "trajs_3d")}
        out["query"] = arr(ix)[arr(keep)]
        return out, r, arr(ix), (det, maps, motion, plan)

    before = [digest(net.named_parameters()), digest(net.named_buffers())]
    ann = {x["token"]: x["sample_tokens"] for x in m["splits"]["train"]["scenes"]}
    inds = {x["token"]: i for i, x in enumerate(ds.data_infos)}
    todo = []
    tokens = []
    for sc in scenes(role):
        path = W / (mode + sc["scene"] + ".pkl")
        if path.exists():
            assert get(path)[0] == P
            continue
        todo.append((sc, path))
        tokens += ann[sc["token"]]
        if mode == "check":
            break
    if not todo:
        return
    loader = iter(
        build_dataloader(
            torch.utils.data.Subset(ds, [inds[t] for t in tokens]),
            1,
            3,
            dist=False,
            shuffle=False,
        )
    )
    sample = get(W / (role + "sample.pkl")) if mode == "single" else {}
    for sc, path in todo:
        reference = (
            get(W / ("mains" + sc["scene"][1:] + ".pkl"))[1]
            if mode == "single"
            else None
        )
        prev = {}
        result = []
        start = time.time()
        calls = Counter()
        for t in ann[sc["token"]]:
            batch = next(loader)
            boundary.prepare(batch)
            assert boundary.tokens[-1] == t
            data = scatter(batch, [0])[0]
            info = ds.data_infos[inds[t]]
            fmap = net.extract_feat(data["img"])
            calls["images"] += 1
            pre = snap()
            base, r, ix, full = step()
            calls["head"] += 1
            xyz = (
                arr(r["a"][:, :3])
                @ Quaternion(info["lidar2ego_rotation"]).rotation_matrix.T
                + info["lidar2ego_translation"]
            )
            jobs, audit = plans(
                t, sc["token"], r, ix, rec, bank, np.linalg.norm(xyz[:, :2], axis=1)
            )
            if reference is not None:
                ra, ro = reference[len(result)]
                assert (
                    ra["t"] == t
                    and ra["source"] == audit["source"]
                    and all(np.array_equal(ro["A"][k], base[k]) for k in base)
                )
            if prev:
                assert audit["valid"] and torch.equal(rec["u"], pre[0][0][0][0])
            audit.update({k: arr(r[k]) for k in ["a", "s", "p", "q", "ids", "c"]})
            audit.update(t=t, time=info["timestamp"])
            if mode == "single":
                selected = {}
                for j in sample.get(t, []):
                    h = audit["weak"].index(j)
                    for key in ("H", "E"):
                        slots, z = jobs[key]
                        selected[key + str(j)] = ([slots[h]], z[h : h + 1])
                jobs = selected
            outs = {"A": base}
            if prev:
                post = snap()
                sig = signature()
                seen = {}
                for key, (slots, z) in (
                    reversed(list(prev.items()))
                    if mode == "main" and sc == scenes(role)[0]
                    else prev.items()
                ):
                    code = H((slots, arr(z).tobytes()))
                    if code in seen:
                        outs[key] = outs[seen[code]]
                        continue
                    seen[code] = key
                    restore(pre)
                    bank.cached_feature = bank.cached_feature.clone()
                    bank.cached_feature[0, slots] = z
                    alt, rr, ii, ff = step()
                    calls["head"] += 1
                    if key == "N":
                        assert (
                            all(np.array_equal(base[k], alt[k]) for k in base)
                            and signature() == sig
                            and np.array_equal(ii, ix)
                        )
                        for k in ("a", "s", "ids", "feat", "y", "prob"):
                            assert torch.equal(r[k], rr[k]), k
                    outs[key] = alt
                restore(post)
                assert signature() == sig
            result.append((audit, outs))
            prev = jobs
        if mode == "main" and sc == scenes(role)[0] and role == "train":
            ref = get(W / ("check" + sc["scene"] + ".pkl"))[1]
            assert all(
                x["source"] == y["source"]
                and all(np.array_equal(o[k][h], p[k][h]) for k in o for h in o[k])
                for (x, o), (y, p) in zip(result, ref, strict=True)
            )
        assert before == [digest(net.named_parameters()), digest(net.named_buffers())]
        assert (
            shutil.disk_usage(".").free > 8 * 2**30
            and shutil.disk_usage(W).free > 65 * 2**30
        )
        record = dict(
            calls=calls,
            seconds=time.time() - start,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            before=before,
        )
        write(path, (P, result, record))
        print(path.name, record, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
