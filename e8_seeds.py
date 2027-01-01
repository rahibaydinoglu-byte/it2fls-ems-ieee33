"""E8b: repeat the PSO tuning (144 evaluations per controller) with further seeds and test each tuned controller.
Usage: python e8_seeds.py SEED [SEED ...]  -> e8_seed{SEED}.json"""
import json, sys, copy, time
import numpy as np
from scipy import stats
import sim
import exp_lib as X

data = X.Data(1)
MF = data.identify(np.isin(X.GROUP, [0, 2]))
val = data.scenarios(X.GROUP == 1, 512, seed=11)
test = data.scenarios(X.GROUP == 3, 10000, seed=2026)
nc = X.summarise(X.run(sim.NoControl(), val)); C0, S0 = nc["cost"].mean(), nc["sd"].mean()
J = lambda c: (lambda s: float(s["cost"].mean() / C0 + s["sd"].mean() / S0))(X.summarise(X.run(c, val)))


def scaled_mf(w):
    mf = copy.deepcopy(MF); mf["dev"]["s"] = MF["dev"]["s"] * w; return mf


def pso(f, lo, hi, seed, n_part=12, n_iter=12):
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


for seed in map(int, sys.argv[1:]):
    t0 = time.time(); out = dict(seed=seed)
    p1, j1 = pso(lambda p: J(sim.PIController(*p)), [0.05, 0, 0.25, 0.25], [2, 1, 3, 3], seed)
    p2, j2 = pso(lambda p: J(sim.FuzzyController(scaled_mf(p[4]), 0, False, *p[:4])), [0.25] * 4 + [0.5], [2.5] * 4 + [2], seed)
    p3, j3 = pso(lambda p: J(sim.FuzzyController(scaled_mf(p[4]), p[5], True, *p[:4])), [0.25] * 4 + [0.5, 0], [2.5] * 4 + [2, 3], seed)
    out["params"] = dict(PI=p1.tolist(), T1=p2.tolist(), IT2=p3.tolist()); out["J"] = dict(PI=j1, T1=j2, IT2=j3)
    ctr = {"PI": sim.PIController(*p1), "T1": sim.FuzzyController(scaled_mf(p2[4]), 0, False, *p2[:4]),
           "IT2": sim.FuzzyController(scaled_mf(p3[4]), p3[5], True, *p3[:4])}
    res = {n: X.summarise(X.run(c, test)) for n, c in ctr.items()}
    out["test"] = {n: {m: float(r[m].mean()) for m in ("cost", "sd", "peak", "starts")} for n, r in res.items()}
    out["cmp"] = {}
    for a, b in (("IT2", "T1"), ("IT2", "PI")):
        for m in ("cost", "sd", "starts"):
            mean, lo, hi = X.cluster_boot_ci(res[a][m], res[b][m], test["day"])
            _, da = X.day_means(res[a][m], test["day"]); _, db = X.day_means(res[b][m], test["day"])
            out["cmp"][f"{a}-{b}|{m}"] = dict(mean=mean, ci=[lo, hi], p=float(stats.wilcoxon(da, db).pvalue))
    json.dump(out, open(f"e8_seed{seed}.json", "w"), indent=1)
    print(seed, f"{time.time()-t0:.0f}s", out["J"], {k: round(v["mean"], 1) for k, v in out["cmp"].items()}, flush=True)
