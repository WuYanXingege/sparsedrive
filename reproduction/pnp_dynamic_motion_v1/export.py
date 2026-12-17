from reproduction.facs_export import *
from reproduction.omsia import indices, Timeline
from reproduction.ome import QueueReader
from .common import *
import copy

arr = lambda t: t.detach().cpu().numpy().copy()


def part(s):
    return W / (s["scene"] + ".pkl")


def label(ds, i, b, timeline, first, an):
    x = timeline.step(ds, i, b, first)
    j = np.flatnonzero(x["rows"] >= 0)
    g = x["rows"][j]
    assert (x["target"][j] == an["instance_inds"][g]).all()
    pos = x["pos"][j]
    gt = an["gt_agent_fut_trajs"][g].astype(float).cumsum(1) + pos[:, None]
    a = gt[:, 2] - pos
    z = gt[:, -1] - gt[:, -4]
    u, v = [np.linalg.norm(y, axis=1) for y in (a, z)]
    return dict(
        j=j,
        g=g,
        gt=gt,
        mask=an["gt_agent_fut_masks"][g].astype(bool),
        id=x["target"][j],
        speed=np.where(x["causal"][j], np.linalg.norm(x["vel"][j], axis=1), np.nan),
        turn=(np.minimum(u, v) >= 0.5) & ((a * z).sum(1) <= u * v * np.cos(np.pi / 6)),
    )


def supervision(head, matcher, det, an):
    box = an["gt_bboxes_3d"]
    l = an["gt_labels_3d"]
    valid = (l >= 0) & (np.linalg.norm(box[:, :2], axis=1) <= 55)
    box = box[valid]
    box[:, 6] -= np.floor(box[:, 6] / (2 * np.pi) + 0.5) * 2 * np.pi
    matcher.sample(
        det["classification"][-1].float(),
        det["prediction"][-1][..., : len(head.det_head.reg_weights)].float(),
        [torch.tensor(l[valid], device="cuda").long()],
        [torch.tensor(box, device="cuda").float()],
    )
    q, g = matcher.indices[0]
    if q is None:
        q = g = torch.empty(0, dtype=torch.long, device="cuda")
    g = arr(g)
    return q, dict(
        target=an["gt_agent_fut_trajs"][valid][g].astype("f").cumsum(1)
        + box[g, None, :2].astype("f"),
        mask=an["gt_agent_fut_masks"][valid][g].astype("f"),
        g=np.flatnonzero(valid)[g],
    )


@torch.no_grad()
def export(check=False):
    import projects.mmdet3d_plugin.ops.deformable_aggregation_ext as ext

    assert Path(ext.__file__).resolve().parent == W / "lib"
    cv2.setNumThreads(1)
    set_random_seed(0, deterministic=True)
    cfg = Config.fromfile(str(CFG))
    assert (
        sha(CFG) == read(DOC / "dataset_manifest.json")["config_sha256"]
        and sha(Path(data["train_infos"])) == data["train_infos_sha256"]
    )
    cfg.data.test.update(
        data_root=data["dataset_root"] + "/", ann_file=data["train_infos"]
    )
    ds = build_dataset(cfg.data.test)
    spec = read(MODELS)["A0"]
    net = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    wrap_fp16_model(net)
    load_strict_model(net, spec["path"], spec["sha256"])
    net.cuda().eval().requires_grad_(False)
    head = net.head
    mp = head.motion_plan_head
    queue = mp.instance_queue
    capture = Capture(net)
    matcher = copy.deepcopy(head.det_head.sampler)
    boundary = SceneReset(net, ds)
    timeline = Timeline()
    reader = QueueReader(queue)
    original = queue.get

    def tap(*args, **kw):
        o = original(*args, **kw)
        reader.feat = o[2][0, :-1].clone()
        reader.anchor = o[3][0, :-1].clone()
        return o

    queue.get = tap
    calls = Counter()
    for k, bank in [
        ("det", head.det_head.instance_bank),
        ("map", head.map_head.instance_bank),
    ]:
        count_calls(bank, "cache", calls, k)
    for k in ("cache_motion", "cache_planning"):
        count_calls(queue, k, calls, k)
    state = lambda: [digest(net.named_parameters()), digest(net.named_buffers())]
    initial = state()
    ind = {v["token"]: i for i, v in enumerate(ds.data_infos)}
    plan = []
    todo = []
    for s in scenes[:2] if check else scenes:
        p = part(s)
        proof = p.with_suffix(".json")
        if not check and proof.exists():
            assert read(proof)["P"] == P and read(proof)["sha"] == sha(p)
            continue
        plan.append(s)
        todo.extend(ind[t] for t in seq[s["token"]])
    if not todo:
        return
    it = iter(
        build_dataloader(
            torch.utils.data.Subset(ds, todo), 1, 3, dist=False, shuffle=False
        )
    )
    for s in plan:
        buf = []
        past = []
        sig = hashlib.sha256()
        start = time.time()
        for h, t in enumerate(seq[s["token"]]):
            batch = next(it)
            boundary.prepare(batch)
            assert boundary.tokens[-1] == t
            data0 = scatter(batch, [0])[0]
            i = ind[t]
            info = ds.data_infos[i]
            meta = data0["img_metas"][0]
            meta["scene_token"] = s["token"]
            meta["timestamp"] = info["timestamp"] / 1e6
            fmap = net.extract_feat(data0["img"])
            det, maps, motion, planning = head(fmap, data0)
            r = raw(det, motion)
            b = head.det_head.post_process(det)[0]
            mr, pr = mp.post_process(det, motion, planning, data0)
            b.update(mr[0])
            b = {k: b[k].cpu() for k in (*DET, "trajs_3d", "trajs_score")}
            ix = indices(det, b)
            assert len(ix.unique()) == 300
            for key, val in zip(
                (
                    "instance_ids",
                    "labels_3d",
                    "scores_3d",
                    "boxes_3d",
                    "trajs_3d",
                    "trajs_score",
                ),
                (r["ids"], r["c"], r["s"], decode_box(r["a"]), r["y"], r["prob"]),
            ):
                assert torch.equal(val[ix].cpu(), b[key].cpu()), key
            update_hash(sig, head.map_head.post_process(maps)[0])
            update_hash(sig, {k: b[k] for k in (*DET, "trajs_score", "trajs_3d")})
            for bank in [head.det_head.instance_bank, head.map_head.instance_bank]:
                update_hash(sig, dict(f=bank.cached_feature, a=bank.cached_anchor))
            update_hash(sig, dict(f=reader.feat, a=reader.anchor))
            an = ds.get_ann_info(i)
            ev = label(ds, i, b, timeline, h == 0, an)
            q, train = supervision(head, matcher, det, an)
            rows = torch.cat((ix, q))
            v = reader.valid[0, rows]
            dt = reader.dt[0, rows]
            assert not (v[:, :-1] & ~v[:, 1:]).any()
            assert reader.feat.shape == (900, min(h + 1, 4), 256) and torch.equal(
                reader.feat[:, -1].float(), r["feat"]
            )
            assert torch.equal(reader.anchor[:, -1].float(), r["a"])
            n = len(rows)
            feat = torch.zeros(n, 3, 256, device="cuda")
            anc = torch.zeros(n, 3, 11, device="cuda")
            score = torch.zeros_like(dt)
            src = torch.full((n, 3), -1, dtype=torch.long, device="cuda")
            for j, (ids, p, f, ts) in enumerate(reversed(past), 1):
                valid = v[:, -j]
                id0 = r["ids"][rows[valid]]
                order, k = ids.sort()
                l = k[torch.searchsorted(order, id0)]
                assert (
                    torch.equal(ids[l], id0) and (p[l] > queue.tracking_threshold).all()
                )
                assert torch.equal(reader.feat[rows[valid], -1 - j].float(), f[l])
                feat[valid, -j] = f[l]
                anc[valid, -j] = reader.anchor[rows[valid], -1 - j].float()
                score[valid, -j] = p[l]
                src[valid, -j] = l
                assert (
                    (dt[valid, -j] - (info["timestamp"] - ts) * 1e-6).abs() < 1e-5
                ).all()
            past = (past + [(r["ids"], r["p"], r["feat"], info["timestamp"])])[-3:]
            z = [
                r["a"][rows],
                r["p"][rows, None],
                r["feat"][rows],
                det["anchor_embed"][0, rows],
                capture.query[0, rows],
                motion["prediction"][-1][0, rows],
                feat,
                anc,
                score,
                dt,
            ]
            X = torch.cat([a.float().flatten(1) for a in z], 1)
            assert torch.isfinite(X).all()
            compact = {k: arr(b[k]) for k in (*DET, "trajs_3d", "trajs_score")}
            buf.append(
                dict(
                    t=t,
                    time=info["timestamp"],
                    raw=arr(rows),
                    decoded=np.arange(300),
                    mode=np.arange(6),
                    src=arr(src),
                    quality=arr(r["q"][ix]),
                    X=arr(X),
                    b=compact,
                    train=train,
                    ev=ev,
                )
            )
            assert capture.count == reader.count == len(boundary.tokens) and all(
                x == reader.count for x in calls.values()
            )
        assert state() == initial and not any(
            p.requires_grad or p.grad is not None for p in net.parameters()
        )
        p = part(s)
        result = dict(
            P=P,
            state=initial,
            frames=len(buf),
            output=sig.hexdigest(),
            calls=dict(calls),
            seconds=time.time() - start,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        smoke = W / ("test" + s["scene"] + ".json")
        if check:
            result["bytes"] = len(pickle.dumps(buf, 5))
            atomic(smoke, result)
        else:
            if smoke.exists():
                assert result["output"] == read(smoke)["output"]
            assert shutil.disk_usage(W).free > 16 * 2**30
            put(p, buf)
            result.update(bytes=p.stat().st_size, sha=sha(p))
            atomic(p.with_suffix(".json"), result)
        print(
            s["scene"], result["frames"], result["bytes"], result["seconds"], flush=True
        )
