from .predict import *
import reproduction.memory_results as mr
from reproduction.facs_export import DET, Config, CFG, build_dataset
from projects.mmdet3d_plugin.datasets.evaluation.motion import motion_utils as mu
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes import NuScenes
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes
import os, contextlib


def prepare():
    cfg = Config.fromfile(str(CFG))
    cfg.data.test.update(
        data_root=data["dataset_root"] + "/", ann_file=data["train_infos"]
    )
    ds = build_dataset(cfg.data.test)
    n = NuScenes(version=ds.version, dataroot=ds.data_root, verbose=False)
    gt, ec, T, _ = mr.context()
    lookup = {v["token"]: v for v in ds.data_infos}
    group = {}
    frames = {}
    for sc in scenes:
        for a in get(part(sc)):
            b = a["b"]
            ix = np.flatnonzero(b["scores_3d"] >= 0.2)
            frames[a["t"]] = {k: b[k][ix] for k in (*DET, "trajs_3d")}
            group[a["t"]] = sc["log"]
    ds.data_infos = [v for v in ds.data_infos if v["token"] in frames]
    order = [v["token"] for v in ds.data_infos]
    assert len(order) == len(set(order)) == 3594
    ground = EvalBoxes()
    for t in order:
        ground.add_boxes(t, gt[t])
    with open(os.devnull, "w") as fd, contextlib.redirect_stdout(fd):
        raw = ds.format_motion_results(
            [
                dict(img_bbox={k: torch.from_numpy(x) for k, x in frames[t].items()})
                for t in order
            ],
            thresh=0.2,
        )
    ptr = {id(v["trajs"]): i for t in order for i, v in enumerate(raw["results"][t])}
    pred = mu.load_prediction(raw, ec.max_boxes_per_sample, mu.MotionBox)[0]
    pred = filter_eval_boxes(n, add_center_dist(n, pred), ec.class_range)
    for t in order:
        for p in pred[t]:
            p.row = ptr[id(p.traj)]
            assert p.detection_score == frames[t]["scores_3d"][
                p.row
            ] and np.array_equal(p.traj, frames[t]["trajs_3d"][p.row])
    return (
        ground,
        ec,
        T,
        pred,
        frames,
        group,
        {t: np.array(lookup[t]["ego2global_translation"]) for t in order},
    )


def score(base=False, s=0):
    assert s == 0
    if not base:
        assert (D / "oof0.json").exists()
    path = W / "native.pkl"
    fresh = not path.exists()
    if fresh:
        put(path, prepare())
    gt, ec, T, pred, frames, logs0, ego = get(path)
    file = D / "native.json"
    done = read(file) if file.exists() and not fresh else {}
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
    if not base:
        proof = read(D / "oof0.json")
        for sc in scenes:
            assert sha(sink(s, sc)) == proof[sc["scene"]]["sha"]
    for k in ["A0"] if base else streams:
        if k in done:
            continue
        start = time.time()
        records = {}
        counter = defaultdict(Counter)
        h = hashlib.sha256()
        if k != "A0":
            for sc in scenes:
                for row in get(sink(s, sc)):
                    a = frames[row["t"]]
                    assert all(np.array_equal(a[key], row["b"][key]) for key in DET)
                    a["trajs_3d"] = row["y"][k]
        for t in gt.sample_tokens:
            a = frames[t]
            mr.ego = ego[t]
            for key in (*DET, "trajs_3d"):
                h.update(a[key].tobytes())
            for p in pred[t]:
                p.traj = a["trajs_3d"][p.row]
            for b, c in enumerate(C):
                v = mr.metric(
                    a,
                    b,
                    [g for g in gt[t] if g.detection_name == c],
                    T[t],
                    ec.class_range[c],
                )[0]
                assert v["output"] == sum(p.detection_name == c for p in pred[t])
                counter[c, logs0[t]].update(v)
        scores = mr.native(gt, pred, ec)
        for c in C:
            total = sum((counter[c, l] for l in logs), Counter())
            assert records[c] == [total[u] for u in ("hit", "fp", "gt")], (
                c,
                k,
                records[c],
                total,
            )
            assert (
                scores[c + "_EPA"] == (total["hit"] - 0.5 * total["fp"]) / total["gt"]
            )
            for l in logs:
                if k != "A0":
                    assert all(
                        counter[c, l][u] == done["A0"]["logs"][c][l][u]
                        for u in ("gt", "fp", "output")
                    )
        done[k] = dict(
            counts=records,
            scores=scores,
            sha=h.hexdigest(),
            logs={c: {l: dict(counter[c, l]) for l in logs} for c in C},
            seconds=time.time() - start,
        )
        atomic(file, done)
        print("native validated", k, flush=True)
    mu.MotionMetricData.__init__ = old
