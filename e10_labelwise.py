"""E10: label-wise PSO tuning with equal budgets of 300 evaluations (published split).
PI: Kp, Ki, Kd, Kr. T1FLS: 4 gains + 5 width multipliers (one per net-load label).
IT2FLS: 4 gains + 5 width multipliers + 5 FOU multipliers k_j (one per net-load label)."""
import json, copy, sys, time
import numpy as np
from scipy import stats
import sim
import exp_lib as X

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 5
data = X.Data(1)
MF = data.identify(np.isin(X.GROUP, [0, 2]))
val = data.scenarios(X.GROUP == 1, 512, seed=11)
test = data.scenarios(X.GROUP == 3, 10000, seed=2026)
nc = X.summarise(X.run(sim.NoControl(), val)); C0, S0 = nc["cost"].mean(), nc["sd"].mean()
J = lambda c: (lambda s: float(s["cost"].mean() / C0 + s["sd"].mean() / S0))(X.summarise(X.run(c, val)))


class LabelwiseFLS(sim.FuzzyController):
    """IT2 sets with a separate FOU multiplier k_j for each net-load label (SoC sets keep k = mean(k_j))."""
    def __init__(self, mf, kvec, *g):
        super().__init__(mf, float(np.mean(kvec)), True, *g); self.kvec = np.asarray(kvec, float)

    def _memb(self, var, x):
        if var not in ("dev",):
            return super()._memb(var, x)
        m, s, e = self.mf[var]["m"], self.mf[var]["s"], self.mf[var]["err"]
        x = np.clip(x, m[0], m[-1])[:, None]
        su = s + self.kvec * e
        sl = np.maximum(s - self.kvec * e, 0.05 * s)
        return sim.gauss(x, m, sl), sim.gauss(x, m, su)


def mf_w(wvec):
    mf = copy.deepcopy(MF); mf["dev"]["s"] = MF["dev"]["s"] * np.asarray(wvec); return mf


def pso(f, lo, hi, n_part=20, n_iter=15, seed=SEED):
    rng = np.random.default_rng(seed); lo, hi = np.array(lo, float), np.array(hi, float); D = len(lo)
    x = lo + rng.random((n_part, D)) * (hi - lo); v = np.zeros_like(x)
    fx = np.array([f(p) for p in x]); pb, pbf = x.copy(), fx.copy(); g = pb[pbf.argmin()].copy(); gf = pbf.min()
    for it in range(n_iter - 1):
        r1, r2 = rng.random((2, n_part, D))
        v = 0.72 * v + 1.49 * r1 * (pb - x) + 1.49 * r2 * (g - x)
        x = np.clip(x + v, lo, hi); fx = np.array([f(p) for p in x])
        imp = fx < pbf; pb[imp], pbf[imp] = x[imp], fx[imp]
        if pbf.min() < gf: gf = pbf.min(); g = pb[pbf.argmin()].copy()
    return g, float(gf)


t0 = time.time(); out = dict(seed=SEED, budget=300)
p1, j1 = pso(lambda p: J(sim.PIController(*p)), [0.05, 0, 0.25, 0.25], [2, 1, 3, 3]); print("PI", j1, f"{time.time()-t0:.0f}s", flush=True)
p2, j2 = pso(lambda p: J(sim.FuzzyController(mf_w(p[4:9]), 0, False, *p[:4])), [0.25] * 4 + [0.5] * 5, [2.5] * 4 + [2] * 5); print("T1", j2, f"{time.time()-t0:.0f}s", flush=True)
p3, j3 = pso(lambda p: J(LabelwiseFLS(mf_w(p[4:9]), p[9:14], *p[:4])), [0.25] * 4 + [0.5] * 5 + [0] * 5, [2.5] * 4 + [2] * 5 + [3] * 5); print("IT2", j3, f"{time.time()-t0:.0f}s", flush=True)
out["params"] = dict(PI=p1.tolist(), T1=p2.tolist(), IT2=p3.tolist()); out["J"] = dict(PI=j1, T1=j2, IT2=j3)
ctr = {"PI": sim.PIController(*p1), "T1": sim.FuzzyController(mf_w(p2[4:9]), 0, False, *p2[:4]),
       "IT2": LabelwiseFLS(mf_w(p3[4:9]), p3[9:14], *p3[:4])}
res = {n: X.summarise(X.run(c, test)) for n, c in ctr.items()}
out["test"] = {n: {m: float(r[m].mean()) for m in ("cost", "sd", "peak", "starts")} for n, r in res.items()}
out["cmp"] = {}
for a, b in (("IT2", "T1"), ("IT2", "PI")):
    for m in ("cost", "sd", "starts"):
        mean, lo, hi = X.cluster_boot_ci(res[a][m], res[b][m], test["day"])
        _, da = X.day_means(res[a][m], test["day"]); _, db = X.day_means(res[b][m], test["day"])
        out["cmp"][f"{a}-{b}|{m}"] = dict(mean=mean, ci=[lo, hi], p=float(stats.wilcoxon(da, db).pvalue))
json.dump(out, open(f"e10_labelwise_seed{SEED}.json", "w"), indent=1)
print("DONE", out["J"], {k: round(v["mean"], 1) for k, v in out["cmp"].items()}, flush=True)
