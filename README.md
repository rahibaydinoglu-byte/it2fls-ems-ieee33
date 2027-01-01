# Simulation code: IT2FLS / T1FLS / PI energy management on the IEEE 33-bus feeder

Data: PV_Battery_EMS_Operational_Dataset (Mendeley Data, DOI 10.17632/p4bvdjrgzr.1). Unzip it, then:

    python load.py <dataset_folder>/PV_Battery_EMS_Operational_Dataset data.pkl
    python profiles.py data.pkl profiles.npz
    python run_experiments.py   # preliminary protocol (cost-only criterion) -> results.json (kept as results_prelim.json)
    python protocol2.py         # final protocol reported in the paper -> results2.json, results2_test.npz
    python make_figures.py      # Figures 1-3

Requirements: Python 3.11+, numpy, pandas, scipy, matplotlib.
Files: sim.py (feeder model, load flow, controllers, EKM), setup_data.py (profiles, train/validation/test split,
membership-function identification), results2.json (all numbers reported in the paper), results_prelim.json (preliminary run).

## Revision 1 (robustness analyses requested by the reviewers)

`sim.py` additionally returns `peak15` (maximum 15-min average import, used for the demand charge); all other outputs are unchanged, and `protocol2.py` reproduces `results2.json` exactly.

    python e1_cv.py 0 1            # four-fold rotation, criteria J and cost, IT2 with k fixed at 1 -> e1_dc0_pv1.json
    python e1_cv.py 5 1 3          # demand charge 5 EUR/kW-month, published split -> e1_dc5_pv1.json
    python e1_cv.py 10 1 3         # demand charge 10 EUR/kW-month -> e1_dc10_pv1.json
    python e1_cv.py 0 5 3          # PV smoothed with 5-min moving average (also 15, 30) -> e1_dc0_pv5.json ...
    SPLIT=blocked python e1_cv.py 0 1   # rotation with four blocked (seasonal) folds -> e1_dc0_pv1_blocked.json
    python e5_e8.py e5             # lower bound of the LMF -> e5.json
    python e5_e8.py e6             # Monte Carlo settings (needs results2_test.npz from protocol2.py) -> e6.json
    python e5_e8.py e7             # control surfaces -> e7.json ; python fig4.py -> Figure 4
    python e5_e8.py e8             # PSO tuning with 144 evaluations per controller, seed 5 -> e8.json
    python e8_seeds.py 11 23 37 41 # PSO repeated with four further seeds -> e8_seed11.json ...
    python e9_weights.py           # smoothing- and cost-oriented weights of the criterion -> e9_weights.json
    python e10_labelwise.py 5      # label-wise PSO tuning, 300 evaluations per controller -> e10_labelwise_seed5.json
    python e10_labelwise.py 11     # ... and seeds 23, 37, 41 -> e10_labelwise_seed11.json ...
    python e10_testJ.py            # test-day criterion J of the label-wise tuned controllers -> e10_testJ.json
    python post_hoc.py             # monthly-maximum demand charge and Holm-adjusted p-values -> post_hoc.json
    python summ.py e1_*.json       # print summaries

Files: exp_lib.py (generalised protocol: interleaved or blocked split, PV smoothing, demand charge, cluster bootstrap), e1_cv.py, e5_e8.py, e8_seeds.py, e9_weights.py, e10_labelwise.py, e10_testJ.py, post_hoc.py, fig4.py, summ.py, and the result files e1_*.json, e5.json, e6.json, e7.json, e8*.json, e9_weights.json, e10_labelwise_seed*.json, e10_testJ.json, post_hoc.json.
