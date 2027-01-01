"""Figure 4: battery-module control surfaces of the tuned T1FLS and IT2FLS versus the tuned proportional law."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
e = json.load(open("e7.json")); d = np.array(e["dev_grid"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "legend.fontsize": 10})
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
for ax, soc in zip(axs, ("20.0", "50.0", "80.0")):
    ax.plot(d, e["surfaces"]["T1"][soc], color="#d9822b", lw=1.8, ls="--", label="T1FLS")
    ax.plot(d, e["surfaces"]["IT2"][soc], color="#1f5fa8", lw=1.8, label="IT2FLS (k = 1)")
    ax.plot(d, np.clip(e["kp"] * d, -1, 1), color="#3a9a5b", lw=1.6, ls=":", label=f"P law ($K_p$ = {e['kp']:g})")
    ax.axhline(0, color="0.7", lw=0.6); ax.axvline(0, color="0.7", lw=0.6)
    ax.set_title(f"SoC = {float(soc):.0f}%"); ax.set_xlabel("Net-load deviation $d$ (p.u.)"); ax.grid(alpha=0.25)
axs[0].set_ylabel("Battery command $u_{bat}$")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig("fig4_control_surface.png", dpi=600, bbox_inches="tight")
