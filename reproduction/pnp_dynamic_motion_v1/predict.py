from .heads import *
from .support import part

ops = ["I1a", "I1b"] + ["I2" + str(i) for i in range(1, 6)] + ["I3"]
streams = ["A0"] + arms + ops


def sink(s, scene):
    return W / f'oof{s}-{scene["scene"]}.pkl'


@torch.no_grad()
def oof(s=0):
    deterministic()
    assert s == 0 and all(
        task(s, i, k).with_suffix(".json").is_file() for i in range(5) for k in arms
    )
    seal = read(D / "export.json")
    proof = {}
    for i in range(5):
        models = {}
        for k in arms:
            p = task(s, i, k)
            assert sha(p) == read(p.with_suffix(".json"))["sha"]
            ck = torch.load(p, map_location="cpu", weights_only=False)
            assert ck["P"] == P and ck["u"] == 420 and ck["stat"]["fold"] == i
            net = Head(k, s, i)
            net.load_state_dict(ck["model"])
            models[k] = net.eval().cuda()
        for sc in scenes:
            if fold[sc["log"]] != i:
                continue
            path = sink(s, sc)
            meta = path.with_suffix(".json")
            if meta.exists():
                v = read(meta)
                assert v["P"] == P and sha(path) == v["sha"]
                proof[sc["scene"]] = v
                continue
            assert sha(part(sc)) == seal["scenes"][sc["scene"]]["sha"]
            block = get(part(sc))
            x = torch.from_numpy(np.concatenate([a["X"][:300] for a in block])).cuda()
            frozen = x._version
            refs = np.concatenate([a["b"]["trajs_3d"] for a in block])
            a, _, _, _, _, inc, *_ = unpack(x)
            assert np.array_equal(
                (inc.cumsum(2) + a[:, None, None, :2]).cpu().numpy(), refs
            )
            pred = {"A0": refs}
            delta = {}
            hashes = {}
            start = time.time()
            for k in arms + ["I0"] + ops:
                model = models[k if k in arms else "FM"]
                y, c = model(x, "" if k in arms else k, True)
                assert torch.isfinite(y).all()
                if k == "FM":
                    y0, c0 = y, c
                    assert (c[x[:, -1] == 0] == 0).all() and (
                        c[x[:, -2] == 0] == c[x[:, -2] == 0, :1]
                    ).all()
                    if sc == scenes[0]:
                        # Repeat with cloned prediction-only inputs. No index or target argument.
                        assert torch.equal(y, model(x.clone(), decode=True)[0])
                elif k == "I0":
                    assert torch.equal(y, y0) and torch.equal(c, c0)
                elif k in ops:
                    delta[k] = (
                        torch.linalg.vector_norm(c - c0, dim=-1).mean(1).cpu().numpy()
                    )
                if k.endswith("S"):
                    assert (c == c[:, :1]).all()
                pred[k] = y.cpu().numpy()
            assert frozen == x._version
            for k, y in pred.items():
                hashes[k] = hashlib.sha256(y.tobytes()).hexdigest()
            slots = []
            for h, a in enumerate(block):
                keep = np.flatnonzero(a["b"]["scores_3d"] >= 0.2)
                ix = 300 * h + keep
                slots.append(
                    dict(
                        t=a["t"],
                        keep=keep,
                        b={k: v[keep] for k, v in a["b"].items() if k != "trajs_3d"},
                        y={k: pred[k][ix] for k in streams},
                        diff={k: v[ix] for k, v in delta.items()},
                    )
                )
            put(path, slots)
            v = dict(
                P=P,
                hashes=hashes,
                sha=sha(path),
                seconds=time.time() - start,
                frames=len(block),
                fold=i,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
            atomic(meta, v)
            proof[sc["scene"]] = v
            print("oof", sc["scene"], flush=True)
    assert len(proof) == 89 and sum(x["frames"] for x in proof.values()) == 3594
    atomic(D / f"oof{s}.json", proof)
