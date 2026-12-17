# Upstream Provenance — `E1: TEAM-CAST` (`COAT_submodule`)

- **Baseline ID**: `E1` (`TEAM-CAST`)
- **Paper Reference**: Kieu, D., Kieu, T., Han, P., Yang, B., & Jensen, C. S. (2024). *TEAM: Topological Evolution-aware Framework for Traffic Forecasting*. Proceedings of the VLDB Endowment (PVLDB), 18(2), 265–278. `DOI: 10.14778/3705829.3705844`
- **Official Upstream Repository (`upstream`)**: https://github.com/kvmduc/TEAM-topo-evo-traffic-forecasting.git
- **Submodule Fork Repository (`origin`)**: https://github.com/SeisoNeko/TEAM-topo-evo-traffic-forecasting.git
- **Pinned Upstream Commit SHA**: `a6f44149c651fdfb372f55625c3fe21bda4a906c` (`a6f44149`)
- **Upstream Commit Date & Message**: `2025-05-15 00:49:38 +1000` — `Update README.md`
- **Clone & Version-Control Policy**: Retains its own `.git/` directory descended directly from upstream commit `a6f44149c651fdfb372f55625c3fe21bda4a906c` so all Task-A modifications and adapter files inside `baseline/TEAM-topo-evo-traffic-forecasting/` are version-controlled independently within this baseline repository rather than flattened into the main repository.

## Preserved Official Architecture & Native Loss

From `src/model/model.py`, `conf/cast_pems04.json`, and `lib/metrics.py`:

1. **Official `CAST` (`COAT_submodule`) Stack & Dimensions**:
   - `nb_block = 3` (`L = 3` stacked `COAT_block` layers with residual `1x1` shortcut, Backcast `x = x - x_l`, and Forecast accumulation `z = z + h`);
   - ChebNetII order `K = 3`, `nb_chev_filter = 64`, `nb_time_filter = 64`, input temporal length `x_len = 12`, daily readout `num_for_predict = 192` (`96 slots x 2 channels`);
   - Spatial Transformer multi-head attention set to **`n_heads = 3`** matching `conf/cast_pems04.json` and the paper (`64 * 12 = 768`, evenly divisible by `3`, correcting the hardcoded `nheads=2` in upstream `src/model/model.py:154` and registering heads in `nn.ModuleList`), while preserving the exact dense `(N, N)` `Spatial_Attention_layer` formula (`sigmoid -> softmax(dim=1)`).
   - ChebNetII `cheb_interpolation_conv` computes `T_k(L_tilde) X` via the mathematically bit-equivalent sparse three-term Chebyshev recurrence over the scaled symmetric normalized Laplacian `L_tilde = L_sym - I` (`lambda_max <= 2`), preserving exact `Gamma` parameter shapes `(K, F_in, F_out)`.
2. **Official Repo Native Training Objective**:
   - Single-branch **`masked_mse`** per `conf/cast_pems04.json` (`"loss": "masked_mse"`) and `lib/metrics.py`, masked strictly by `post_mask` (note: although §3.4 of the paper mentions Huber loss, the official repository configuration and code exclusively configure `masked_mse`).
   - Post-opening continual fine-tuning (§3.3 EWC / Experience Replay requiring `t >= t_0` ground-truth observations) is excluded per the Task-A zero-post-opening-observation boundary.

## Task-A Adaptation Boundary (`task_a_adapter.py`)

- Adds `task_a_adapter.py` implementing `TeamCastTaskAModel`: feeds the 12 consecutive pre-opening calendar days `[d12, d11, ..., d1]` (`x_len = 12`, each step carrying that day's full `96 x 2 = 192` 15-min curve + valid flags + 14-day `wd/we` summary stats + 44-dim `[x_static(G_k), dx_base, has_pre_history, road_has_sensor]` + 10-dim target-day conditioners), advances the 28 target days in micro-chunks (`chunk_days`) to bound dense `(N, N)` memory, and enforces full-closure physical zeroing (`(-norm_mean) / norm_std`).
