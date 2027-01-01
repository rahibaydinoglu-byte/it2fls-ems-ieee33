"""Post-hoc analyses reported in Sections 6.3 and 6.6.3:
(1) demand charge on the monthly maximum of the daily 15-min peak, evaluated over the 255 held-out days of
    the four-fold rotation (needs e1_dc0_pv1_daylevel.npz from `python e1_cv.py 0 1`);
(2) Holm-adjusted p-values for the twelve comparisons of Table 6 (needs results2_test.npz from protocol2.py)."""
import numpy as np, json, sys
from scipy import stats
import exp_lib as X

d = np.load("e1_dc0_pv1_daylevel.npz")
ctr = ["No control", "PI", "T1FLS", "IT2FLS"]
cat = lambda c, m: np.concatenate([d[f"{t}|J|{c}|{m}"] for t in range(4)])
days = cat("PI", "days")
dates = np.array(X.DAYS)[days]
month = np.array([str(x)[:7] for x in dates])
out = {"months": len(set(month))}
for dc in (5, 10):
    tot = {}
    for c in ctr:
        e, p = cat(c, "energy_cost"), cat(c, "peak15")
        charge = sum(dc * p[month == m].max() for m in set(month))
        tot[c] = float(e.mean() + charge / len(e))
    out[f"monthly_dc{dc}"] = tot
# break-even charge: extra energy cost per day equals saved monthly charge per day
e0 = cat("No control", "energy_cost").mean()
pk = {c: sum(cat(c, "peak15")[month == m].max() for m in set(month)) / len(days) for c in ctr}
out["break_even"] = {c: float((cat(c, "energy_cost").mean() - e0) / (pk["No control"] - pk[c])) for c in ctr[1:]}

r = np.load("results2_test.npz")
ps = []
for b in ("T1FLS", "PI"):
    for m in ("pdv", "peak", "cost", "rur", "vd", "starts"):
        _, a = X.day_means(r[f"IT2FLS_{m}"], r["day"]); _, bb = X.day_means(r[f"{b}_{m}"], r["day"])
        ps.append((f"IT2FLS-{b}|{m}", float(stats.wilcoxon(a, bb).pvalue)))
order = np.argsort([p for _, p in ps]); adj, run = {}, 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (len(ps) - rank) * ps[i][1])); adj[ps[i][0]] = (ps[i][1], run)
out["holm"] = adj
json.dump(out, open("post_hoc.json", "w"), indent=1)
print(json.dumps(out, indent=1))
