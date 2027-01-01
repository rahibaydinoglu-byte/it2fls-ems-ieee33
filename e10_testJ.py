"""Test-day criterion J for the label-wise PSO controllers (seeds 5, 11, 23, 37, 41), normalized by no control on the same test scenarios."""
import json, numpy as np, exp_lib as X, sim
data = X.Data(1)
test = data.scenarios(X.GROUP == 3, 10000, seed=2026)
nc = X.summarise(X.run(sim.NoControl(), test)); C0, S0 = float(nc["cost"].mean()), float(nc["sd"].mean())
out = {"OC0": C0, "SD0": S0}
for s in (5, 11, 23, 37, 41):
    t = json.load(open(f"e10_labelwise_seed{s}.json"))["test"]
    out[s] = {n: t[n]["cost"] / C0 + t[n]["sd"] / S0 for n in ("PI", "T1", "IT2")}
json.dump(out, open("e10_testJ.json", "w"), indent=1); print(json.dumps(out, indent=1))
