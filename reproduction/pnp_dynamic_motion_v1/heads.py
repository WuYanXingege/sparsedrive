"""Independent FP32 readouts. Input is strictly one frozen prediction row."""

from .common import *
import torch, math
from torch import nn
from torch.nn import functional as F
from reproduction.gdc import GDC, digest


def seed(s, f, purpose):
    return int(hashlib.sha256(f"{2035+s}:{f}:{purpose}".encode()).hexdigest()[:8], 16)


def deterministic():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def normalize(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def unpack(x):
    a, p, f, e, Q, inc, past, h, score, dt = x.split(
        [11, 1, 256, 256, 1536, 144, 768, 33, 3, 3], 1
    )
    return (
        a,
        p,
        f,
        e,
        Q.view(-1, 6, 256),
        inc.view(-1, 6, 12, 2),
        past.view(-1, 3, 256),
        h.view(-1, 3, 11),
        score,
        dt,
    )


def geometry(a, p, f, past, h, score, dt):
    valid = dt > 0
    yaw = torch.atan2(a[:, 6:7], a[:, 7:8])

    def rot(z):
        x, y = z.unbind(-1)
        return torch.stack(
            [x * yaw.cos() + y * yaw.sin(), y * yaw.cos() - x * yaw.sin()], -1
        )

    r = rot(h[:, :, :2] - a[:, None, :2])
    u = rot(h[:, :, 8:10])
    v = rot(a[:, None, 8:10])
    angle = torch.atan2(h[:, :, 6], h[:, :, 7]) - yaw
    g = torch.cat(
        [
            r / 20,
            (u - v) / 10,
            angle.sin()[..., None],
            angle.cos()[..., None],
            dt[..., None] / 2,
            score[..., None],
            (r + dt[..., None] * v) / 10,
            u / 10,
            h[:, :, 3:6] - a[:, None, 3:6],
            p.expand(-1, 3)[..., None],
        ],
        -1,
    )
    g = g.masked_fill(~valid[..., None], 0)
    phi = g[..., None] * torch.arange(1, 9, device=a.device)
    phi = torch.stack([phi.sin(), phi.cos()], -1).flatten(2)
    newer = torch.cat([past[:, 1:], f[:, None]], 1)
    d = normalize((newer - past).masked_fill(~valid[..., None], 0))
    return g, phi, d, valid


class Head(GDC):
    def __init__(self, k, s, i):
        torch.manual_seed(seed(s, i, "base"))
        super().__init__()
        self.k = k
        self.base_hash = digest(self.named_parameters())
        if k.startswith("R"):
            return
        torch.manual_seed(seed(s, i, "history"))
        self.embed = nn.Sequential(nn.Linear(272, 64), nn.LayerNorm(64), nn.SiLU())
        self.K = nn.Linear(64, 64, bias=False)
        self.V = nn.Linear(64, 64, bias=False)
        self.Q = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64, bias=False))
        self.out = nn.Linear(64, 128, bias=False)

    def read(self, Q, tokens, op):
        g, phi, d, m = tokens
        if op == "I0":
            g, phi, d, m = [x.flip(1) for x in tokens]
        if self.k.startswith("G") or op == "I3":
            d = torch.zeros_like(d)
        elif op in ("I1a", "I1b"):
            perm = torch.where(
                m[:, 0, None, None],
                d.roll(1 if op == "I1a" else -1, 1),
                d[:, [0, 2, 1]],
            )
            d = torch.where(m[:, 1, None, None], perm, d)
        e = self.embed(torch.cat([g, normalize(phi + d)], -1))
        key, value = self.K(e), self.V(e)
        q = self.Q(Q if self.k.endswith("M") else Q.mean(1, keepdim=True).expand_as(Q))
        logit = (q @ key.transpose(1, 2)) / 8
        if op == "I0":
            logit, value, m = logit.flip(-1), value.flip(1), m.flip(1)
        w = logit.masked_fill(~m[:, None], -1e30).softmax(-1) * m[:, None]
        c = self.out(w @ value)
        if op.startswith("I2"):
            c = c.roll(int(op[-1]), 1)
        return c

    def forward(self, x, op="", decode=False):
        a, p, f, e, Q, inc, past, h, score, dt = unpack(x.detach())
        obj = self.object_encoder(
            torch.cat(
                [f, e, a / a.new_tensor([55, 55, 5, 1, 1, 1, 1, 1, 10, 10, 10]), p], 1
            )
        )
        base = inc.cumsum(2)
        c = (
            obj.new_zeros(len(x), 6, 128)
            if self.k.startswith("R")
            else self.read(Q, geometry(a, p, f, past, h, score, dt), op)
        )
        dp = self.origin(obj)
        dd = self.motion(
            torch.cat([obj[:, None] + c, Q, base.flatten(2) / 20], -1)
        ).view_as(base)
        if self.k == "R":
            dp = 2 * (dp / 2).tanh()
            dd = self.limits * (dd / self.limits).tanh()
        disp = base + dd + dp[:, None, None]
        y = disp + a[:, None, None, :2]
        if not decode:
            return y
        delta = torch.cat([disp[:, :, :1], disp[:, :, 1:] - disp[:, :, :-1]], 2)
        pred = delta.cumsum(2) + a[:, None, None, :2]
        torch.testing.assert_close(pred, y, atol=4e-5, rtol=2e-6)
        return pred, c


def batch_loss(y, target, mask, frame_weight):
    den = mask.sum(1).clamp_min(1)
    k = (
        (
            torch.linalg.vector_norm(y.detach() - target[:, None], dim=-1)
            * mask[:, None]
        ).sum(2)
        / den[:, None]
    ).argmin(1)
    err = F.huber_loss(
        y[torch.arange(len(k), device=k.device), k], target, reduction="none"
    ).mean(2)
    return ((err * mask).sum(1) / den * frame_weight).sum() / 48


def rate(u):
    return (
        0.0003
        * (0.001 + 0.999 * (1 + math.cos(math.pi * u / 420)) / 2)
        * min(1, 1 / 3 + 2 * u / 108)
    )


def package(items):
    x = []
    t = []
    m = []
    w = []
    offset = [0]
    for row in items:
        lab = row["train"]
        mask = lab["mask"]
        x.append(row["X"][300:].copy())
        m.append(mask)
        t.append(lab["target"])
        w.append(np.full(len(mask), 1 / max(1, mask.any(1).sum()), "f"))
        offset.append(offset[-1] + len(mask))
    return [torch.from_numpy(np.concatenate(v)).cuda() for v in (x, t, m, w)], np.array(
        offset
    )


def batches(offset, order):
    for ids in order.reshape(-1, 48):
        yield torch.tensor(
            np.concatenate([np.arange(offset[i], offset[i + 1]) for i in ids]),
            device="cuda",
        )


def optimize(model):
    return torch.optim.AdamW(
        model.parameters(), lr=0.0003, weight_decay=0.001, betas=(0.9, 0.999), eps=1e-8
    )


def step(net, opt, pack, idx, u):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = rate(u)
    x, t, m, w = [z[idx] for z in pack]
    loss = batch_loss(net(x), t, m, w)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(net.parameters(), 25, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(grad)


def smoke():
    deterministic()
    assert read(D / "export.json")["passed"]
    items = []
    for s in scenes:
        if fold[s["log"]] != 0:
            items += get(W / (s["scene"] + ".pkl"))
            if len(items) >= 48:
                break
    pack, offset = package(items[:48])
    x, t, m, w = pack
    idx = torch.arange(len(x), device="cuda")
    assert (x[:, -2] > 0).any()
    a, p, f, e, Q, inc, *_ = unpack(x)
    y = inc.cumsum(2) + a[:, None, None, :2]
    checks = {}
    init = []
    for k in arms:
        net = Head(k, 0, 0).cuda()
        opt = optimize(net)
        n = sum(v.numel() for v in net.parameters())
        if k.startswith("R"):
            assert n == 140186, n
        init.append((net.base_hash, digest(net.named_parameters())))
        assert torch.equal(net(x), y)
        for u in range(2):
            step(net, opt, pack, idx, u)
        grads = {l: float(v.grad.norm()) for l, v in net.named_parameters()}
        assert all(
            grads[l] > 0 for l in grads if l.startswith(("Q.", "K.", "V.", "embed."))
        )
        with torch.no_grad():
            out, c = net(x, decode=True)
            if k == "FM":
                assert not torch.equal(net(x), net(x, "I3"))
                assert torch.equal(out, net(x, "I0", True)[0])
                torch.testing.assert_close(
                    net(x),
                    torch.cat([net(i) for i in x.split(128)]),
                    atol=4e-5,
                    rtol=2e-6,
                )
            if k.endswith("S"):
                assert (c == c[:, :1]).all()
            assert (c[x[:, -1] == 0] == 0).all()
            assert (c[x[:, -2] == 0] == c[x[:, -2] == 0, :1]).all()
            assert batch_loss(out, t, torch.zeros_like(m), w) == 0
        checks[k] = dict(n=n, grads=grads)
    assert len(set(i[0] for i in init)) == 1 and len(set(init)) == 2
    assert 0 < 2 * np.tanh(0.01 / 2) <= 0.01 and 2 * np.tanh(10 / 2) < 10
    atomic(D / "smoke.json", checks)
    print("smoke ok", len(x))


def task(s, i, k):
    return W / f"{s}-{i}-{k}.pt"


def fit(s=0):
    deterministic()
    assert s == 0 and read(D / "export.json")["passed"] and read(D / "smoke.json")
    for i in range(5):

        def frames():
            for scene in scenes:
                if fold[scene["log"]] != i:
                    yield from get(W / (scene["scene"] + ".pkl"))

        if all(task(s, i, k).with_suffix(".json").exists() for k in arms):
            continue
        pack, offset = package(frames())
        n = len(offset) - 1
        rng = np.random.default_rng(seed(s, i, "data"))
        order = np.concatenate(
            [rng.permutation(n) for _ in range(math.ceil(20160 / n))]
        )[:20160]
        counts = np.bincount(order)
        for k in arms:
            path = task(s, i, k)
            meta = path.with_suffix(".json")
            if meta.exists():
                assert sha(path) == read(meta)["sha"]
                continue
            start = time.time()
            net = Head(k, s, i).cuda()
            opt = optimize(net)
            torch.cuda.reset_peak_memory_stats()
            stat = dict(
                seed=s,
                fold=i,
                arm=k,
                frames=n,
                pack_rows=len(pack[0]),
                min_repeats=counts.min(),
                max_repeats=counts.max(),
                frames_used=len(order),
                init=digest(net.named_parameters()),
                base=net.base_hash,
                schedule=hashlib.sha256(order.tobytes()).hexdigest(),
                **{p + "_rng": seed(s, i, p) for p in ["base", "history", "data"]},
            )
            u = 0
            history = []
            if path.exists():
                ck = torch.load(path, map_location="cpu", weights_only=False)
                assert ck["P"] == P and ck["stat"] == stat
                net.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                u = ck["u"]
                history = ck["history"]
                torch.set_rng_state(ck["cpu"])
                torch.cuda.set_rng_state(ck["cuda"])
            for idx in batches(offset, order[48 * u :]):
                history.append(step(net, opt, pack, idx, u))
                u += 1
                if u % 60 == 0:
                    tmp = path.with_suffix(".tmp")
                    torch.save(
                        dict(
                            P=P,
                            stat=stat,
                            model=net.state_dict(),
                            opt=opt.state_dict(),
                            history=history,
                            u=u,
                            cursor=48 * u,
                            next_lr=rate(u),
                            order=order,
                            rng=rng.bit_generator.state,
                            cpu=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state(),
                        ),
                        tmp,
                    )
                    tmp.replace(path)
            assert u == 420 and np.isfinite(history).all()
            active = sum(
                p.numel()
                for p in net.parameters()
                if p.grad is not None and p.grad.abs().sum() > 0
            )
            atomic(
                meta,
                dict(
                    **stat,
                    updates=u,
                    forward=u,
                    backward=u,
                    grad_mean=np.mean(history, 0)[1],
                    grad_max=np.max(history, 0)[1],
                    active=active,
                    sha=sha(path),
                    seconds=time.time() - start,
                    allocated=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),
                ),
            )
            print("finished", i, k, u, flush=True)
        del pack
    tab(
        "train_manifest",
        [read(task(s, i, k).with_suffix(".json")) for i in range(5) for k in arms],
    )
