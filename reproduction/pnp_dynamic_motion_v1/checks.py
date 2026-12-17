"""Post-run verification. No optimization, selection or new detector pass."""

from .report import *
from .heads import torch, Head, deterministic, unpack, batch_loss


@torch.no_grad()
def checks():
    deterministic()
    sc = scenes[0]
    i = fold[sc["log"]]
    proof = read(D / "oof0.json")[sc["scene"]]

    def erase(a):
        del a["ev"], a["train"]
        return a["X"][:300].copy()

    x = torch.from_numpy(np.concatenate([erase(a) for a in get(part(sc))])).cuda()
    a, p, f, e, Q, inc, *_ = unpack(x)
    # No supervision, GT row, token or identifiers passed to the six trained heads.
    for k in arms:
        h = Head(k, 0, i).cuda()
        h.load_state_dict(
            torch.load(task(0, i, k), weights_only=False, map_location="cpu")["model"]
        )
        y = h(x, decode=True)[0]
        assert (
            hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest() == proof["hashes"][k]
        )
    # Synthetic hand calculation: two equal frames, only one valid target, plus 46 empty frames.
    y = torch.ones(2, 6, 12, 2)
    m = torch.ones(2, 12)
    m[1] = 0
    assert torch.isclose(
        batch_loss(y, torch.zeros(2, 12, 2), m, torch.ones(2)), torch.tensor(0.5 / 48)
    )
    assert not batch_loss(y, torch.zeros(2, 12, 2), 0 * m, torch.ones(2))
    assert np.isnan(ratio(np.array([0]), np.array([0]))[0])
    assert np.array_equal(weights(40), weights(40))
    # Compare the trained R to its original implementation for all rows of one frame.
    from reproduction.gdc import GDC

    net = GDC().cuda()
    net.load_state_dict(
        torch.load(task(0, i, "R"), weights_only=False, map_location="cpu")["model"]
    )
    z = slice(0, 300)
    det = dict(
        prediction=[a[None, z]],
        classification=[torch.logit(p[None, z])],
        instance_feature=f[None, z],
        anchor_embed=e[None, z],
    )
    ref = net(det, dict(prediction=[inc[None, z]]), Q[None, z])["absolute"][0]
    h = Head("R", 0, i).cuda()
    h.load_state_dict(net.state_dict())
    delta = (ref - h(x[z])).abs().max().item()
    torch.testing.assert_close(ref, h(x[z]), atol=4e-5, rtol=2e-6)
    atomic(
        D / "additional_checks.json",
        dict(
            label_erasure=sc["scene"],
            heads=6,
            rows=len(x),
            reference_R_max_error=delta,
            loss_empty=True,
        ),
    )
    out = []
    v = rows("strict")
    metrics0 = rows("native_metrics")
    for r in v:
        if r["model"] not in arms or not int(r["n"]):
            continue
        b = next(
            x
            for x in v
            if x["cls"] == r["cls"] and x["group"] == r["group"] and x["model"] == "A0"
        )
        n = next(x for x in metrics0 if x["model"] == r["model"])
        out.append(
            dict(
                cls=r["cls"],
                group=r["group"],
                model=r["model"],
                **{k: float(r[k]) - float(b[k]) for k in ("MR", "minADE", "minFDE")},
                full_EPA=float(n[r["cls"] + "_EPA"])
                - float(metrics0[0][r["cls"] + "_EPA"])
            )
        )
    tab("delta_A0", out)
    # Fold EPA from the same native log counts. No fold averaging.
    summary = []
    for k, v in read(D / "native.json").items():
        for i in range(5):
            z = {}
            for c in C:
                total = sum(
                    (Counter(r) for l, r in v["logs"][c].items() if fold[l] == i),
                    Counter(),
                )
                for u in ("hit", "fp", "gt", "output"):
                    z[c + "_" + u] = total[u]
                z[c] = (total["hit"] - 0.5 * total["fp"]) / total["gt"]
            summary.append(
                dict(model=k, fold=i, **z, macro=(z["car"] + z["pedestrian"]) / 2)
            )
    tab("folds_epa", summary)
    print("additional checks passed")
