"""E1 (R1.1, R1.2): four-fold rotation of the interleaved day groups.
Fold t: test = group t, validation = group (t+2)%4, training (MF identification) = the other two groups.
Fold t=3 is the published split. In every fold the test days are used once, after all selection.
Each fold: selection under both criteria (J = published, cost = preliminary); test of IT2 (k selected),
IT2 with k fixed a priori at 1, T1, PI, no control on 10,000 scenarios.
Every one of the 255 days is a test day exactly once across folds -> pooled day-level comparison."""
import json, sys, time
import numpy as np
from scipy import stats
import sim
import exp_lib as X

dc = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0          # demand charge EUR/kW-month (E3 reuses this)
pv_win = int(sys.argv[2]) if len(sys.argv) > 2 else 1         # PV smoothing window, minutes (E4 reuses this)
folds = [int(f) for f in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2, 3]
tag = f"dc{dc:g}_pv{pv_win}" + ("_blocked" if X.SPLIT_MODE == "blocked" else "")
data = X.Data(pv_win)
log = lambda s: print(s, flush=True)
METRICS = ("cost", "sd", "peak", "peak15", "starts", "rur", "vd", "energy_cost")
out = dict(dc=dc, pv_win=pv_win, folds={})
daylevel = {}
for t in folds:
    t0 = time.time()
    val_g = (t + 2) % 4
    train = ~np.isin(X.GROUP, [t, val_g])
    mf = data.identify(train)
    val = data.scenarios(X.GROUP == val_g, 512, seed=11)
    sel = X.tune(data, mf, val, dc=dc, criteria=("J", "cost"), log=log)
    test = data.scenarios(X.GROUP == t, 10000, seed=2026)
    fold = dict(test_group=t, val_group=val_g, mf_dev_sigma=mf["dev"]["s"].tolist(), mf_dev_err=mf["dev"]["err"],
                mf_dev_m=mf["dev"]["m"].tolist(), sel={}, test={})
    for cr, s in sel.items():
        fold["sel"][cr] = dict(pi=s["pi"], t1=s["t1"], k=s["k"], k_scores=s["k_scores"])
        ctr = X.controllers(mf, s)
        ctr["IT2FLS_k1"] = sim.FuzzyController(mf, 1.0, True, *s["t1"])
        res = {}
        for n, c in ctr.items():
            if cr == "cost" and n == "No control":
                res[n] = daylevel[(t, "J", "No control")]
                continue
            sm = X.summarise(X.run(c, test), dc)
            ud, _ = X.day_means(sm["cost"], test["day"])
            dm = {m: X.day_means(sm[m], test["day"])[1] for m in METRICS}
            daylevel[(t, cr, n)] = dict(days=ud, **dm)
            res[n] = daylevel[(t, cr, n)]
        fold["test"][cr] = {n: {m: float(np.mean(r[m])) for m in METRICS} for n, r in res.items()}
        for n in res:
            daylevel[(t, cr, n)] = res[n]
    out["folds"][t] = fold
    log(f"fold {t} done {time.time()-t0:.0f}s  k*J={sel['J']['k']} k*cost={sel['cost']['k']}")


def cmp(a, b):
    d = a - b
    w = stats.wilcoxon(a, b) if not np.allclose(d, 0) else None
    rng = np.random.default_rng(7)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
    return dict(mean_diff=float(d.mean()), rel=float(d.mean() / b.mean()), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                dz=float(d.mean() / d.std(ddof=1)), p=(float(w.pvalue) if w else None), n_days=int(len(d)),
                folds_favouring_a=None)


out["pooled"] = {}
for cr in ("J", "cost"):
    for a_n, b_n in (("IT2FLS", "T1FLS"), ("IT2FLS", "PI"), ("IT2FLS_k1", "T1FLS"), ("T1FLS", "PI"), ("IT2FLS_k1", "PI")):
        for m in ("cost", "sd", "peak", "starts", "rur", "vd"):
            a = np.concatenate([daylevel[(t, cr, a_n)][m] for t in folds])
            b = np.concatenate([daylevel[(t, cr, b_n)][m] for t in folds])
            r = cmp(a, b)
            r["per_fold_diff"] = [float(np.mean(daylevel[(t, cr, a_n)][m] - daylevel[(t, cr, b_n)][m])) for t in folds]
            out["pooled"][f"{cr}|{a_n}-{b_n}|{m}"] = r
    for n in ("IT2FLS", "IT2FLS_k1", "T1FLS", "PI", "No control"):
        out["pooled"][f"{cr}|mean|{n}"] = {m: float(np.mean(np.concatenate([daylevel[(t, cr, n)][m] for t in folds]))) for m in METRICS}
json.dump(out, open(f"e1_{tag}.json", "w"), indent=1)
np.savez_compressed(f"e1_{tag}_daylevel.npz", **{f"{t}|{cr}|{n}|{m}": v[m] for (t, cr, n), v in daylevel.items() for m in METRICS + ("days",)})
log("DONE " + tag)
