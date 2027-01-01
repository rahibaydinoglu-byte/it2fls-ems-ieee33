"""Revision experiments (JIFS IFS-26-1380, round 1): shared machinery.

Generalises setup_data.py / protocol2.py so that the split, the PV smoothing window and the cost
definition (optional demand charge) can be varied, while keeping the published protocol unchanged:
  - MFs identified on training days only;
  - PI (144-point grid), T1FLS (144-point grid) and IT2FLS (T1 gains + k in {0,...,3}) selected on
    validation days (512 scenarios, seed 11) with J = cost/cost_nc + sd/sd_nc;
  - each selected controller run once on the test scenarios.
"""
import itertools
import numpy as np
import sim

P = np.load("profiles.npz")
DAYS = P["days"]
PREV = P["prev_idx"]
SOC_DATA = P["soc"]
import os
SPLIT_MODE = os.environ.get("SPLIT", "interleaved")
if SPLIT_MODE == "blocked":
    # four contiguous (seasonal) blocks of days: a stricter split without neighbouring days across sets
    GROUP = (np.arange(len(DAYS)) * 4) // len(DAYS)
else:
    GROUP = np.arange(len(DAYS)) % 4      # published split: train {0,2}, validation {1}, test {3}

PI_GRID = list(itertools.product([0.25, 0.5, 1.0, 2.0], [0.0, 0.25, 0.5, 1.0], [0.5, 1.0, 2.0], [0.5, 1.0, 2.0]))
FZ_GRID = list(itertools.product([0.5, 0.75, 1.0, 1.25], [0.5, 0.75, 1.0, 1.25], [0.5, 1.0, 1.5], [0.5, 1.0, 1.5]))
K_GRID = np.round(np.arange(0.0, 3.01, 0.25), 2)


def ref_index(i):
    if PREV[i] >= 0:
        return PREV[i]
    return max(i - 1, 0)


def residual_noise(x, win=15):
    k = np.ones(win) / win
    out = []
    for row in x:
        ma = np.convolve(row, k, mode="same")
        out.append((row - ma)[win:-win])
    return float(np.std(np.concatenate(out)))


class Data:
    """Feeder profiles for a given PV smoothing window (minutes; 1 = as measured, i.e. the published setting)."""

    def __init__(self, pv_smooth=1):
        pv = P["pv"] if pv_smooth <= 1 else sim.smooth(P["pv"], pv_smooth)
        self.load_kw, self.pv_av = sim.feeder_profiles(P["load"], pv)
        self.nl = self.load_kw - self.pv_av
        self.ref = np.array([self.nl[ref_index(i)].mean() for i in range(len(DAYS))])

    def identify(self, train_mask):
        dev = (self.nl[train_mask] - self.ref[train_mask, None]) / 1000.0
        dev_noise = float(np.hypot(residual_noise(self.nl[train_mask] / 1000.0), sim.CFG["sensor_dev_mw"]))
        soc = SOC_DATA[train_mask]
        soc_noise = float(np.hypot(residual_noise(soc), sim.CFG["sensor_soc"]))
        return sim.identify_mfs(dev.ravel(), dev_noise, soc.ravel(), soc_noise)

    def scenarios(self, day_mask, n, seed):
        rng = np.random.default_rng(seed)
        pool = np.flatnonzero(day_mask)
        d = rng.choice(pool, n, replace=True) if n != len(pool) else pool.copy()
        nd = rng.normal(0, sim.CFG["sensor_dev_mw"], (n, 288))
        ns = rng.normal(0, sim.CFG["sensor_soc"], (n, 288))
        soc0 = rng.uniform(30, 70, n)
        return dict(day=d, load=self.load_kw[d], pv=self.pv_av[d], ref=self.ref[d], soc0=soc0, nd=nd, ns=ns)


def run(ctrl, sc):
    return sim.simulate(ctrl, sc["load"], sc["pv"], sc["ref"], sc["soc0"], sc["nd"], sc["ns"])


def total_cost(o, dc=0.0):
    """Daily energy cost + prorated demand charge dc (EUR/kW-month) on the daily 15-min peak import (/30 days)."""
    return o["cost"] + dc * o["peak15"] / 30.0


def summarise(o, dc=0.0):
    return dict(cost=total_cost(o, dc), sd=np.sqrt(o["pdv"]), peak=o["peak"], peak15=o["peak15"],
                starts=o["starts"], rur=o["rur"], vd=o["vd"], energy_cost=o["cost"])


def tune(data, mf, val, dc=0.0, criteria=("J",), log=None):
    """Grid selection as in the published protocol, for one or more criteria evaluated on the same runs.
    'J' = cost/cost_nc + sd/sd_nc (published protocol); 'cost' = mean cost (preliminary protocol).
    Returns {criterion: selection}."""
    nc = summarise(run(sim.NoControl(), val), dc)
    C0, S0 = float(nc["cost"].mean()), float(nc["sd"].mean())

    def scores(o):
        s = summarise(o, dc)
        c, d = float(s["cost"].mean()), float(s["sd"].mean())
        return {"J": c / C0 + d / S0, "cost": c,
                "J25": 0.5 * (0.25 * c / C0 + 0.75 * d / S0) * 2, "J75": 0.5 * (0.75 * c / C0 + 0.25 * d / S0) * 2}

    pi_runs = [(scores(run(sim.PIController(*g), val)), g) for g in PI_GRID]
    t1_runs = [(scores(run(sim.FuzzyController(mf, 0, False, *g), val)), g) for g in FZ_GRID]
    out = {}
    for cr in criteria:
        pi = min(pi_runs, key=lambda r: r[0][cr])
        t1 = min(t1_runs, key=lambda r: r[0][cr])
        ksc = [(scores(run(sim.FuzzyController(mf, float(k), True, *t1[1]), val))[cr], float(k)) for k in K_GRID]
        kb = min(ksc)[1]
        out[cr] = dict(pi=pi[1], t1=t1[1], k=kb, k_scores=ksc, C0=C0, S0=S0,
                       pi_score=pi[0][cr], t1_score=t1[0][cr])
        if log:
            log(f"  [{cr}] PI {pi[1]} T1 {t1[1]} k*={kb}")
    return out


def controllers(mf, sel, k=None):
    return {"IT2FLS": sim.FuzzyController(mf, sel["k"] if k is None else k, True, *sel["t1"]),
            "T1FLS": sim.FuzzyController(mf, 0, False, *sel["t1"]),
            "PI": sim.PIController(*sel["pi"]), "No control": sim.NoControl()}


def day_means(x, day):
    ud = np.unique(day)
    return ud, np.array([x[day == u].mean() for u in ud])


def cluster_boot_ci(a, b, day, n_boot=5000, seed=7):
    """Day-level cluster bootstrap 95% CI of mean(a-b) (scenarios nested in days)."""
    ud, dd = day_means(a - b, day)
    rng = np.random.default_rng(seed)
    bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(n_boot)])
    return float(dd.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
