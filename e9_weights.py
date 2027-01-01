"""E9: sensitivity to the weights of the selection criterion (published split).
J25 = 0.25*OC/OC0 + 0.75*SD/SD0 (smoothing-oriented), J75 = 0.75*OC/OC0 + 0.25*SD/SD0 (cost-oriented)."""
import json
import numpy as np
import sim
import exp_lib as X

data = X.Data(1)
mf = data.identify(np.isin(X.GROUP, [0, 2]))
val = data.scenarios(X.GROUP == 1, 512, seed=11)
test = data.scenarios(X.GROUP == 3, 10000, seed=2026)
sel = X.tune(data, mf, val, criteria=("J25", "J75"), log=lambda s: print(s, flush=True))
out = {}
for cr, s in sel.items():
    res = {n: X.summarise(X.run(c, test)) for n, c in X.controllers(mf, s).items()}
    out[cr] = dict(pi=s["pi"], t1=s["t1"], k=s["k"],
                   test={n: {m: float(r[m].mean()) for m in ("cost", "sd", "peak", "starts")} for n, r in res.items()},
                   cmp={f"IT2FLS-{b}|{m}": X.cluster_boot_ci(res["IT2FLS"][m], res[b][m], test["day"])
                        for b in ("T1FLS", "PI") for m in ("cost", "sd")})
    print(cr, out[cr]["k"], {k: [round(v, 1) for v in vv] for k, vv in out[cr]["cmp"].items()}, flush=True)
json.dump(out, open("e9_weights.json", "w"), indent=1)
print("DONE")
