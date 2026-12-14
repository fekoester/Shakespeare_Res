"""Attention-enhanced readout on a fixed sparse leaky reservoir, reservoir run on the fly over parallel streams.
python browser_demo/train_stream.py 1024 96 2 browser_demo/works.txt works   (attention-enhanced readout)
python browser_demo/train_stream.py 1024 0 1 browser_demo/works.txt works   (linear readout, the baseline)"""
import sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
N, H, EP, corpus, tag = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
K, RHO, LEAKMIN, SEED = 16, 0.95, 0.02, 12345
torch.set_num_threads(2); torch.manual_seed(0)
text = open(corpus).read(); vocab = sorted(set(text)); V = len(vocab); idx = {c: i for i, c in enumerate(vocab)}
ids = torch.tensor([idx[c] for c in text], dtype=torch.long)

def mulberry32(seed):
    a = seed & 0xffffffff
    while True:
        a = (a + 0x6D2B79F5) & 0xffffffff
        t = a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xffffffff
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xffffffff)) & 0xffffffff
        yield ((t ^ (t >> 14)) & 0xffffffff) / 4294967296
g = mulberry32(SEED)
cols = np.array([int(next(g) * N) for _ in range(N * K)], np.int64).reshape(N, K)
vals = np.array([next(g) * 2 - 1 for _ in range(N * K)]).reshape(N, K)
W = np.zeros((N, N)); np.add.at(W, (np.repeat(np.arange(N), K), cols.ravel()), vals.ravel())
scale = 0.95 / np.abs(np.linalg.eigvals(W)).max()
Win = torch.tensor([next(g) * 2 - 1 for _ in range(V * N)], dtype=torch.float32).view(V, N)
colsT = torch.tensor(cols); valsT = torch.tensor(vals * scale, dtype=torch.float32)
leak = torch.tensor(np.geomspace(LEAKMIN, 1.0, N), dtype=torch.float32)

def res_step(r, c):  # r: B x N, c: B
    return r + leak * (torch.tanh((r[:, colsT] * valsT).sum(-1) + Win[c]) - r)

class AE(nn.Module):
    def __init__(s):
        super().__init__(); s.g1 = nn.Linear(N, H); s.g2 = nn.Linear(H, H * H); s.p = nn.Linear(N, H, bias=False); s.c = nn.Linear(H, V)
    def forward(s, r):
        G = s.g2(F.relu(s.g1(r))).view(-1, H, H)
        return s.c((G @ s.p(r).unsqueeze(-1)).squeeze(-1))
model = AE() if H > 0 else nn.Linear(N, V); npar = sum(p.numel() for p in model.parameters())
cut = int(len(ids) * 0.97); tr, va = ids[:cut], ids[cut:]
B, T, WASH = 512, 8, 50
Ls = len(tr) // B; streams = tr[: B * Ls].view(B, Ls)
steps = int(EP * (Ls - WASH) / T)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.03)

@torch.no_grad()
def evaluate():
    model.eval(); Bv = 64; Lv = len(va) // Bv; vs = va[: Bv * Lv].view(Bv, Lv)
    r = torch.zeros(Bv, N); tot = n = 0
    for t in range(Lv - 1):
        r = res_step(r, vs[:, t])
        if t >= WASH and t % 4 == 0:
            tot += F.cross_entropy(model(r), vs[:, t + 1], reduction='sum').item(); n += Bv
    model.train(); return tot / n

r = torch.zeros(B, N); pos = 0; t0 = time.time(); s = 0
with torch.no_grad():
    for t in range(WASH): r = res_step(r, streams[:, t])
pos = WASH
while s < steps:
    if pos + T + 1 >= Ls:  # wrap: restart the streams from a shifted offset
        r = torch.zeros(B, N); pos = 0
        with torch.no_grad():
            for t in range(WASH): r = res_step(r, streams[:, t])
        pos = WASH
    xs = []
    with torch.no_grad():
        for t in range(T):
            r = res_step(r, streams[:, pos + t]); xs.append(r)
    X = torch.cat(xs); Y = torch.cat([streams[:, pos + t + 1] for t in range(T)])
    pos += T
    loss = F.cross_entropy(model(X), Y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); s += 1
    if s % max(1, steps // 8) == 0:
        print(f'step {s}/{steps} train {loss.item():.3f} val {evaluate():.4f} ({time.time()-t0:.0f}s)', flush=True)
v = evaluate()
print(f'RESULT {"ae" if H else "linear"} N={N} H={H} params={npar} val_nats={v:.4f} bpc={v/np.log(2):.3f}')
torch.save(model.state_dict(), f'browser_demo/ro_ae_{N}_{H}_{tag}.pt')
json.dump(dict(N=N, K=K, rho=RHO, scale=float(scale), leakmin=LEAKMIN, vocab=''.join(vocab), seed=SEED,
               val_nats=v, params=npar, corpus=corpus), open(f'browser_demo/res_{N}_{H}_{tag}.json', 'w'))
