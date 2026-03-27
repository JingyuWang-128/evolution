# Baseline Serial Report Summary

run_dir: `outputs\baseline_berlin52_strict_20260326_193525`
strict_datasets: `True`
num_runs: `60`

## berlin52

| experiment | best_min | best_mean | best_std | time_mean(s) |
|---|---:|---:|---:|---:|
| SimulatedAnnealing | 7544.37 | 7544.37 | 0.00 | 10.461 |
| Ablation_GA_SA | 7544.37 | 7686.22 | 245.71 | 17.493 |
| Hybrid_GA_SA_2opt | 7544.37 | 7686.22 | 245.71 | 17.841 |
| NearestNeighbor | 8182.19 | 8182.19 | 0.00 | 0.022 |
| TwoOpt | 8182.19 | 8182.19 | 0.00 | 0.045 |
| GA_Roulette_PMX_Inversion | 8215.21 | 8278.11 | 55.65 | 3.397 |
| Ablation_GA_2opt | 8203.05 | 8332.99 | 177.57 | 7.537 |
| GA_Param_Pop120 | 8017.97 | 9480.17 | 1583.64 | 9.405 |
| GA_Param_Mut0.1 | 9210.00 | 9493.79 | 262.97 | 7.520 |
| GA_Param_Pop200 | 8861.01 | 9648.58 | 692.77 | 16.440 |
| GA_Tournament_OX_Swap | 9382.68 | 9784.75 | 471.11 | 7.411 |
| GA_Param_Elite0.2 | 8784.05 | 10176.75 | 1269.31 | 6.464 |
| GA | 9701.40 | 10225.25 | 461.06 | 7.450 |
| GA_Param_Mut0.05 | 9701.40 | 10225.25 | 461.06 | 7.333 |
| GA_Param_Elite0.1 | 9701.40 | 10225.25 | 461.06 | 7.193 |
| GA_Param_Pop80 | 9503.08 | 10659.25 | 1096.49 | 5.855 |
| GA_Param_Mut0.02 | 9885.61 | 10665.33 | 788.40 | 7.278 |
| GA_Tournament_CX_Swap | 10379.82 | 10773.49 | 542.35 | 4.869 |
| GA_Param_Elite0.05 | 10394.45 | 10980.54 | 507.95 | 7.919 |
| RandomSearch | 23399.41 | 23676.88 | 367.05 | 0.228 |

