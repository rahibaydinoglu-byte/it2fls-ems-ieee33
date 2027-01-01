"""E5 (LMF floor, R1.8), E6 (Monte Carlo size, R1.10), E7 (why P matches the FLS, R1.4), E8 (PSO-tuned
baselines with equal budgets, R2.4/R1.2). Published split; MFs and grid selections from results2.json.
Usage: python e5_e8.py e5|e6|e7|e8"""
import json, sys, time, copy
import numpy as np
from scipy import stats
import sim
import exp_lib as X

R = json.load(open("results2.json"))
data = X.Data(1)
TRAIN = np.isin(X.GROUP, [0, 2])
MF = data.identify(TRAIN)
PG = (R["pi"]["kp"], R["pi"]["ki"], R["pi"]["kd"], R["pi"]["kr"])
TG = (R["t1"]["s_d"], R["t1"]["g_b"], R["t1"]["g_d"], R["t1"]["g_r"])
KB = R["k_best"]
log = lambda s: print(s, flush=True)


class FloorFLS(sim.FuzzyController):
    def __init__(self, mf, k, floor, *g):
        super().__init__(mf, k, True, *g); self.floor = floor

    def _memb(self, var, x):
        m, s, e = self.mf[var]["m"], self.mf[var]["s"], self.mf[var]["err"]
        x = np.clip(x, m[0], m[-1])[:, None]
        su = s + self.k * e
        sl = np.maximum(s - self.k * e, self.floor * s)
        return sim.gauss(x, m, sl), sim.gauss(x, m, su)


def e5():
    val = data.scenarios(X.GROUP == 1, 512, seed=11)
    nc = X.summarise(X.run(sim.NoControl(), val)); C0, S0 = nc["cost"].mean(), nc["sd"].mean()
    s, e = MF["dev"]["s"], MF["dev"]["err"]
    out = dict(k_bind_dev=(0.95 * s / e).tolist(), k_zero_dev=(s / e).tolist(), sigma_dev=s.tolist(), err_dev=e,
               k_bind_soc=(0.95 * MF["soc"]["s"] / MF["soc"]["err"]).tolist(), rows=[])
    for floor in (0.05, 0.25, 0.5):
        for k in X.K_GRID:
            sm = X.summarise(X.run(FloorFLS(MF, float(k), floor, *TG), val))
            r = dict(floor=floor, k=float(k), J=float(sm["cost"].mean() / C0 + sm["sd"].mean() / S0),
                     cost=float(sm["cost"].mean()), sd=float(sm["sd"].mean()), starts=float(sm["starts"].mean()),
                     peak=float(sm["peak"].mean()))
            out["rows"].append(r); log(r)
    json.dump(out, open("e5.json", "w"), indent=1)


def e6():
    """Uses the per-scenario test results of the re-run published protocol (results2_test.npz)."""
    Z = np.load("results2_test.npz")
    day = Z["day"]
    out = {}
    for m, key in (("sd", "pdv"), ("cost", "cost")):
        a = Z[f"IT2FLS_{key}"]; b = Z[f"T1FLS_{key}"]
        if m == "sd":
            a, b = np.sqrt(a), np.sqrt(b)
        d = a - b
        ud, dm = X.day_means(d, day)
        within = float(np.mean([d[day == u].var(ddof=1) for u in ud]))
        between = float(dm.var(ddof=1))
        rows = []
        rng = np.random.default_rng(3)
        for n in (500, 1000, 2000, 5000, 10000):
            ests = []
            for rep in range(200 if n < 10000 else 1):
                idx = rng.choice(len(d), n, replace=False) if n < 10000 else np.arange(len(d))
                ests.append(d[idx].mean())
            mean, lo, hi = X.cluster_boot_ci(a[idx], b[idx], day[idx], n_boot=2000)
            rows.append(dict(n=n, sd_of_estimate=float(np.std(ests)), example_ci=[lo, hi], mean=mean))
        out[m] = dict(within_day_var=within, between_day_var=between, rows=rows)
        log((m, out[m]))
    # second independent set of 10,000 scenarios (new seed) for the three final controllers
    test2 = data.scenarios(X.GROUP == 3, 10000, seed=99)
    res = {}
    for n, c in {"IT2FLS": sim.FuzzyController(MF, KB, True, *TG), "T1FLS": sim.FuzzyController(MF, 0, False, *TG),
                 "PI": sim.PIController(*PG)}.items():
        res[n] = X.summarise(X.run(c, test2))
    out["seed99"] = {n: {m: float(r[m].mean()) for m in ("cost", "sd", "peak", "starts")} for n, r in res.items()}
    for m in ("cost", "sd"):
        out["seed99"][f"IT2-T1_{m}_ci"] = X.cluster_boot_ci(res["IT2FLS"][m], res["T1FLS"][m], test2["day"])
        out["seed99"][f"IT2-PI_{m}_ci"] = X.cluster_boot_ci(res["IT2FLS"][m], res["PI"][m], test2["day"])
    # role of initial SoC and sensor noise: deterministic runs (no noise, SoC0 = 50%) on each test day
    det = data.scenarios(X.GROUP == 3, int((X.GROUP == 3).sum()), seed=1)
    det["nd"][:] = 0; det["ns"][:] = 0; det["soc0"][:] = 50.0
    rd = {n: X.summarise(X.run(c, det)) for n, c in {"IT2FLS": sim.FuzzyController(MF, KB, True, *TG),
                                                     "T1FLS": sim.FuzzyController(MF, 0, False, *TG)}.items()}
    out["deterministic"] = {m: X.cluster_boot_ci(rd["IT2FLS"][m], rd["T1FLS"][m], det["day"]) for m in ("cost", "sd")}
    json.dump(out, open("e6.json", "w"), indent=1); log(out["seed99"]); log(out["deterministic"])


def e7():
    """Battery-module control surfaces: how close are the T1/IT2 rule bases to a (saturated) linear law in dev?"""
    dev = np.linspace(MF["dev"]["m"][0], MF["dev"]["m"][-1], 401)
    out = dict(kp=PG[0], ki=PG[1], s_d=TG[0], g_b=TG[1], surfaces={})
    base = np.array([-1.0, -0.5, 0.0, 0.5, 1.0]); m = MF["dev"]["m"]
    lin = np.polyfit(m, base, 1); pred = np.polyval(lin, m)
    out["consequent_vs_centre"] = dict(slope=float(lin[0]), intercept=float(lin[1]),
                                       r2=float(1 - ((base - pred) ** 2).sum() / ((base - base.mean()) ** 2).sum()))
    # empirical operating points: deviations and SoC over the training days
    dsamp = ((data.nl[TRAIN] - data.ref[TRAIN, None]) / 1000.0)[:, ::5].ravel()
    ssamp = X.SOC_DATA[TRAIN][:, ::5].ravel()
    rng = np.random.default_rng(0); idx = rng.choice(len(dsamp), 20000, replace=False)
    dsamp, ssamp = dsamp[idx], ssamp[idx]
    for name, c in (("T1", sim.FuzzyController(MF, 0, False, *TG)), ("IT2", sim.FuzzyController(MF, KB, True, *TG))):
        surf = {}
        for soc in (20.0, 50.0, 80.0):
            u = np.clip(c.g_b * c._infer("dev", c.s_d * dev, "soc", np.full_like(dev, soc), sim.RULES["bat"]), -1, 1)
            surf[str(soc)] = u.tolist()
        u_s = np.clip(c.g_b * c._infer("dev", c.s_d * dsamp, "soc", ssamp, sim.RULES["bat"]), -1, 1)
        u_p = np.clip(PG[0] * dsamp, -1, 1)
        A = np.vstack([dsamp, np.ones_like(dsamp)]).T
        coef, *_ = np.linalg.lstsq(A, u_s, rcond=None)
        r2 = 1 - ((u_s - A @ coef) ** 2).sum() / ((u_s - u_s.mean()) ** 2).sum()
        out["surfaces"][name] = surf
        out[name] = dict(lin_slope=float(coef[0]), lin_intercept=float(coef[1]), r2_linear=float(r2),
                         corr_with_P=float(np.corrcoef(u_s, u_p)[0, 1]), mean_abs_diff_P=float(np.abs(u_s - u_p).mean()),
                         frac_saturated=float(np.mean(np.abs(u_s) >= 0.999)), frac_saturated_P=float(np.mean(np.abs(u_p) >= 0.999)))
        log((name, out[name]))
    out["dev_grid"] = dev.tolist(); out["consequent"] = out["consequent_vs_centre"]; log(out["consequent_vs_centre"])
    json.dump(out, open("e7.json", "w"), indent=1)


def pso(f, lo, hi, n_part=12, n_iter=12, seed=5):
    """Standard global-best PSO (inertia 0.72, c1=c2=1.49); budget n_part*n_iter evaluations."""
    rng = np.random.default_rng(seed); lo, hi = np.array(lo, float), np.array(hi, float); D = len(lo)
    x = lo + rng.random((n_part, D)) * (hi - lo); v = np.zeros_like(x)
    fx = np.array([f(p) for p in x]); pb, pbf = x.copy(), fx.copy(); g = pb[pbf.argmin()].copy(); gf = pbf.min()
    hist = [float(gf)]
    for it in range(n_iter - 1):
        r1, r2 = rng.random((2, n_part, D))
        v = 0.72 * v + 1.49 * r1 * (pb - x) + 1.49 * r2 * (g - x)
        x = np.clip(x + v, lo, hi)
        fx = np.array([f(p) for p in x])
        imp = fx < pbf; pb[imp], pbf[imp] = x[imp], fx[imp]
        if pbf.min() < gf:
            gf = pbf.min(); g = pb[pbf.argmin()].copy()
        hist.append(float(gf))
    return g, float(gf), hist


def scaled_mf(w):
    mf = copy.deepcopy(MF); mf["dev"]["s"] = MF["dev"]["s"] * w; return mf


def e8():
    val = data.scenarios(X.GROUP == 1, 512, seed=11)
    nc = X.summarise(X.run(sim.NoControl(), val)); C0, S0 = nc["cost"].mean(), nc["sd"].mean()
    J = lambda c: (lambda s: float(s["cost"].mean() / C0 + s["sd"].mean() / S0))(X.summarise(X.run(c, val)))
    out = {}
    t0 = time.time()
    g, jf, h = pso(lambda p: J(sim.PIController(*p)), [0.05, 0, 0.25, 0.25], [2, 1, 3, 3])
    out["PI_pso"] = dict(params=g.tolist(), J=jf, hist=h); log(("PI", out["PI_pso"]["params"], jf, f"{time.time()-t0:.0f}s"))
    g, jf, h = pso(lambda p: J(sim.FuzzyController(scaled_mf(p[4]), 0, False, *p[:4])), [0.25] * 4 + [0.5], [2.5] * 4 + [2])
    out["T1_pso"] = dict(params=g.tolist(), J=jf, hist=h); log(("T1", out["T1_pso"]["params"], jf, f"{time.time()-t0:.0f}s"))
    g, jf, h = pso(lambda p: J(sim.FuzzyController(scaled_mf(p[4]), p[5], True, *p[:4])), [0.25] * 4 + [0.5, 0], [2.5] * 4 + [2, 3])
    out["IT2_pso"] = dict(params=g.tolist(), J=jf, hist=h); log(("IT2", out["IT2_pso"]["params"], jf, f"{time.time()-t0:.0f}s"))
    test = data.scenarios(X.GROUP == 3, 10000, seed=2026)
    p1, p2, p3 = out["PI_pso"]["params"], out["T1_pso"]["params"], out["IT2_pso"]["params"]
    ctr = {"PI_pso": sim.PIController(*p1), "T1_pso": sim.FuzzyController(scaled_mf(p2[4]), 0, False, *p2[:4]),
           "IT2_pso": sim.FuzzyController(scaled_mf(p3[4]), p3[5], True, *p3[:4]),
           "IT2FLS": sim.FuzzyController(MF, KB, True, *TG), "T1FLS": sim.FuzzyController(MF, 0, False, *TG),
           "PI": sim.PIController(*PG)}
    res = {n: X.summarise(X.run(c, test)) for n, c in ctr.items()}
    out["test"] = {n: {m: float(r[m].mean()) for m in ("cost", "sd", "peak", "starts", "rur", "vd")} for n, r in res.items()}
    out["cmp"] = {}
    for a, b in (("IT2_pso", "T1_pso"), ("IT2_pso", "PI_pso"), ("T1_pso", "PI_pso"), ("IT2_pso", "IT2FLS")):
        for m in ("cost", "sd", "peak", "starts"):
            mean, lo, hi = X.cluster_boot_ci(res[a][m], res[b][m], test["day"])
            _, da = X.day_means(res[a][m], test["day"]); _, db = X.day_means(res[b][m], test["day"])
            out["cmp"][f"{a}-{b}|{m}"] = dict(mean=mean, ci=[lo, hi], rel=mean / float(db.mean()),
                                              p=float(stats.wilcoxon(da, db).pvalue), dz=float((da - db).mean() / (da - db).std(ddof=1)))
    json.dump(out, open("e8.json", "w"), indent=1); log(out["test"]); log(out["cmp"])


{"e5": e5, "e6": e6, "e7": e7, "e8": e8}[sys.argv[1]]()
