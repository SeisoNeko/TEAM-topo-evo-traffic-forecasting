"""Task-A inductive adapter and native `masked_mse` loss for `E1: TEAM-CAST` (`05` §4.4).

Faithfully instantiates the official `CAST` (`COAT_submodule`) backbone from
`src/model/model.py` and `conf/cast_pems04.json` (commit `a6f44149c651fdfb372f55625c3fe21bda4a906c`):
- `nb_block = 3` (`L = 3` `COAT_block` layers with residual `1x1` shortcut, Backcast `x = x - x_l`,
  and Forecast accumulation `z = z + h`);
- ChebNetII order `K = 3`, `nb_chev_filter = 64`, `nb_time_filter = 64`, `x_len = 12`,
  `n_heads = 3` (`64 * 12 = 768` divisible by `3`), `num_for_predict = 192` (`96 x 2`);
- Full dense `(N, N)` `Spatial_Attention_layer` preserved 100% unmodified, advancing the `K = 28`
  target days in micro-chunks (`chunk_days = 2`) per unpadded graph (`0 .. N_k - 1`);
- Bit-equivalent sparse three-term Chebyshev recurrence over the scaled symmetric normalized
  Laplacian `L_tilde = L_sym - I` (`lambda_max <= 2`);
- Native training objective (`conf/cast_pems04.json` & `lib/metrics.py`): single-branch
  **`masked_mse`** over `post_mask`, with §1.1 Defense A physical zeroing (`(-norm_mean)/norm_std`)
  on full-closure link-days (`V_closed`).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.shared_12day_input import (
    LAG_DAYS_12,
    NUM_CHANNELS_DEFAULT,
    SHARED_12DAY_INPUT_DIM,
    SLOTS_PER_DAY_DEFAULT,
    attach_target_day_conditioners,
    build_stage_node_12day_static_base,
    compute_runtime_stage_age,
    extract_12day_g0_base_tensors,
)


def _load_upstream_coat_module() -> Any:
    if "team_cast_upstream_model" in sys.modules:
        return sys.modules["team_cast_upstream_model"]
    model_py = Path(__file__).resolve().parent / "src" / "model" / "model.py"
    spec = importlib.util.spec_from_file_location("team_cast_upstream_model", model_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load upstream TEAM-CAST model module from {model_py}.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["team_cast_upstream_model"] = mod
    spec.loader.exec_module(mod)
    return mod


_TEAM_MOD = _load_upstream_coat_module()
COAT_submodule = _TEAM_MOD.COAT_submodule
make_team_coat_model = _TEAM_MOD.make_model


def build_sparse_scaled_laplacian(
    gk: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct sparse symmetric scaled Laplacian `L_tilde = L_sym - I` (`spectrum in [-1, 1]`).

    For symmetric undirected open adjacency `A` with degrees `d_i = sum_j A_{ij}`:
    - Non-isolated nodes (`d_i > 0`): `(L_sym)_{ii} = 1`, `(L_sym)_{ij} = -A_{ij} / sqrt(d_i d_j)`,
      so `(L_tilde)_{ii} = 0` and `(L_tilde)_{ij} = -A_{ij} / sqrt(d_i d_j)`.
    - Isolated nodes (`d_i == 0`, e.g. severed `V_closed` slots): `(L_sym)_{ii} = 0`, so
      `(L_tilde)_{ii} = -1.0`.
    Returns `(sym_edge_index: (2, E_sym), edge_weight: (E_sym,), diag: (N,))`.
    """
    n_nodes = int(gk["x_static"].shape[0])
    ei_raw = gk["bidir_edge_index"].to(device=device, dtype=torch.long)
    if n_nodes == 0 or ei_raw.numel() == 0:
        empty_ei = torch.zeros((2, 0), device=device, dtype=torch.long)
        empty_ew = torch.zeros((0,), device=device, dtype=dtype)
        diag_iso = torch.full((n_nodes,), -1.0, device=device, dtype=dtype)
        return empty_ei, empty_ew, diag_iso

    src = ei_raw[0]
    dst = ei_raw[1]
    valid = (src >= 0) & (src < n_nodes) & (dst >= 0) & (dst < n_nodes) & (src != dst)
    if not bool(valid.any()):
        empty_ei = torch.zeros((2, 0), device=device, dtype=torch.long)
        empty_ew = torch.zeros((0,), device=device, dtype=dtype)
        diag_iso = torch.full((n_nodes,), -1.0, device=device, dtype=dtype)
        return empty_ei, empty_ew, diag_iso

    # Symmetrize & deduplicate off-diagonal undirected edges `(u, v)` and `(v, u)`.
    u_all = torch.cat([src[valid], dst[valid]], dim=0)
    v_all = torch.cat([dst[valid], src[valid]], dim=0)
    pair_keys = u_all * n_nodes + v_all
    uniq_keys = torch.unique(pair_keys, sorted=True)
    u_sym = torch.div(uniq_keys, n_nodes, rounding_mode="floor")
    v_sym = uniq_keys % n_nodes
    sym_ei = torch.stack([u_sym, v_sym], dim=0)

    deg = torch.zeros((n_nodes,), device=device, dtype=torch.float32)
    deg.index_add_(0, v_sym, torch.ones((v_sym.shape[0],), device=device, dtype=torch.float32))
    inv_sqrt_deg = torch.where(deg > 0.0, torch.rsqrt(deg.clamp(min=1.0)), torch.zeros_like(deg))
    ew = (-inv_sqrt_deg[u_sym] * inv_sqrt_deg[v_sym]).to(dtype=dtype)
    diag = torch.where(
        deg > 0.0,
        torch.zeros((n_nodes,), device=device, dtype=dtype),
        torch.full((n_nodes,), -1.0, device=device, dtype=dtype),
    )
    return sym_ei, ew, diag


class E1MaskedMSELoss(nn.Module):
    """Official repo native `masked_mse` loss (`conf/cast_pems04.json` & `lib/metrics.py`)."""

    def forward(
        self,
        model_out: Mapping[str, Any],
        batch: Mapping[str, Any],
    ) -> Dict[str, torch.Tensor]:
        y_hat: torch.Tensor = model_out["y_hat_norm"]
        target: torch.Tensor = batch["post_target_norm"]
        mask: torch.Tensor = batch["post_mask"]

        m_bool = mask > 0.5
        m_eff = torch.where(m_bool, mask, torch.zeros_like(mask))
        sq_err = torch.where(m_bool, (y_hat - target) ** 2, torch.zeros_like(y_hat))
        denom = m_eff.sum()
        zero = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
        mse = (sq_err * m_eff).sum() / denom if float(denom.detach().item()) > 0.0 else zero
        return {
            "loss": mse,
            "l_mse": mse.detach(),
            "l_traj": mse.detach(),
        }


class TeamCastTaskAModel(nn.Module):
    """Official `TEAM-CAST` (`COAT_submodule`) Task-A baseline (`05` §4.4)."""

    NB_BLOCK_NATIVE: int = 3
    CHEB_ORDER_K_NATIVE: int = 3
    NB_CHEV_FILTER_NATIVE: int = 64
    NB_TIME_FILTER_NATIVE: int = 64
    N_HEADS_NATIVE: int = 3
    X_LEN_NATIVE: int = LAG_DAYS_12  # 12

    def __init__(
        self,
        *,
        in_channels: int = SHARED_12DAY_INPUT_DIM,
        slots_per_day: int = SLOTS_PER_DAY_DEFAULT,
        num_channels: int = NUM_CHANNELS_DEFAULT,
        chunk_days: int = 2,
    ) -> None:
        super().__init__()
        if chunk_days < 1:
            raise ValueError(f"chunk_days must be >= 1, got {chunk_days}.")
        self.in_channels = int(in_channels)
        self.slots_per_day = int(slots_per_day)
        self.num_channels = int(num_channels)
        self.num_for_predict = self.slots_per_day * self.num_channels  # 192
        self.chunk_days = int(chunk_days)

        # 100% official `CAST` (`COAT_submodule`) stack (`L=3, K=3, filter=64, n_heads=3, x_len=12`).
        self.coat = make_team_coat_model(
            DEVICE=None,
            nb_block=self.NB_BLOCK_NATIVE,
            in_channels=self.in_channels,
            K=self.CHEB_ORDER_K_NATIVE,
            nb_chev_filter=self.NB_CHEV_FILTER_NATIVE,
            nb_time_filter=self.NB_TIME_FILTER_NATIVE,
            time_strides=1,
            num_for_predict=self.num_for_predict,
            len_input=self.X_LEN_NATIVE,
            n_heads=self.N_HEADS_NATIVE,
        )

        # Zero-init 1D diurnal waveform adapter + 4 locked city scalars unlocked strictly in `Adapt-Pre` (`01` 1-C).
        self.time_smooth = nn.Conv1d(
            in_channels=self.num_channels,
            out_channels=self.num_channels,
            kernel_size=3,
            padding=1,
        )
        nn.init.zeros_(self.time_smooth.weight)
        nn.init.zeros_(self.time_smooth.bias)

        init_raw_gain = math.log(math.expm1(1.0))
        self.city_scale_raw_gain = nn.Parameter(
            torch.full((self.num_channels,), init_raw_gain, dtype=torch.float32),
            requires_grad=False,
        )
        self.city_scale_bias = nn.Parameter(
            torch.zeros((self.num_channels,), dtype=torch.float32),
            requires_grad=False,
        )

    def configure_train_freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
        self.city_scale_raw_gain.requires_grad = False
        self.city_scale_bias.requires_grad = False

    def configure_adapt_pre_freeze(self, scope: str = "standard") -> Dict[str, int]:
        """Symmetric `Adapt-Pre` freeze boundary for `E1`: locks `CAST` backbone, adapts waveform + 4 scalars."""
        del scope
        for p in self.parameters():
            p.requires_grad = False

        for _, p in self.named_adapt_pre_trainable_parameters():
            p.requires_grad = True

        for p in self.coat.BlockList.parameters():
            assert not p.requires_grad
        assert not self.coat.final_conv.weight.requires_grad

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "frozen": total - trainable, "total": total}

    def named_adapt_pre_trainable_parameters(
        self, scope: str = "standard"
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        del scope
        if self.coat.final_conv.bias is not None:
            yield "coat.final_conv.bias", self.coat.final_conv.bias
        for name, p in self.time_smooth.named_parameters():
            yield f"time_smooth.{name}", p
        yield "city_scale_raw_gain", self.city_scale_raw_gain
        yield "city_scale_bias", self.city_scale_bias

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        cache_stage_graphs: bool = True,
    ) -> Dict[str, torch.Tensor]:
        g0_list = batch["g0_list"]
        stage_graphs_list = batch["stage_graphs_list"]
        stage_for_day = batch["stage_for_day"]
        is_step_shock = batch["is_step_shock"]
        post_dow = batch["post_dow"]

        bsz, k_days = int(stage_for_day.shape[0]), int(stage_for_day.shape[1])
        nmax_pad = int(batch["num_roads_max"].max().item())
        dev = batch["x_full_norm"].device
        dt = batch["x_full_norm"].dtype

        day_seq_g0_list, stats_14d_g0_list, g0_has_sensor = extract_12day_g0_base_tensors(
            batch, lag_days=self.X_LEN_NATIVE, slots_per_day=self.slots_per_day
        )
        stage_age = compute_runtime_stage_age(stage_for_day)
        stage_cpu = stage_for_day.detach().cpu().tolist()

        g_city = F.softplus(self.city_scale_raw_gain).view(1, 1, 1, self.num_channels).to(
            device=dev, dtype=dt
        )
        b_city = self.city_scale_bias.view(1, 1, 1, self.num_channels).to(device=dev, dtype=dt)
        norm_mean_f = batch["norm_mean"].to(device=dev, dtype=torch.float32)
        norm_std_f = batch["norm_std"].to(device=dev, dtype=torch.float32).clamp(min=1e-6)
        zero_norm = ((-norm_mean_f) / norm_std_f).to(dtype=dt)  # (B, 2)
        post_closed = batch.get("post_closed_road_mask")

        batch_trajs: List[torch.Tensor] = []

        # Evaluate per scenario `b` on exact unpadded `N_s` nodes across `chunk_days` micro-batches:
        # preserves 100% exact dense `(N_s, N_s)` Spatial_Attention_layer without batch-padding leakage.
        for b in range(bsz):
            day_preds_b: List[Optional[torch.Tensor]] = [None] * k_days
            stage_prep_cache: Dict[
                int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
            ] = {}

            # Group target days `[0 .. K-1]` by stage id so each micro-chunk shares a single stage graph.
            days_by_stage: Dict[int, List[int]] = {}
            for d in range(k_days):
                s_id = int(stage_cpu[b][d])
                if cache_stage_graphs:
                    days_by_stage.setdefault(s_id, []).append(d)
                else:
                    days_by_stage[d] = [d]

            for key_id, day_list in days_by_stage.items():
                s_id = key_id if cache_stage_graphs else int(stage_cpu[b][day_list[0]])
                if cache_stage_graphs and s_id in stage_prep_cache:
                    base_12_nk, sparse_cheb, closed_s = stage_prep_cache[s_id]
                else:
                    gk = stage_graphs_list[b][s_id]
                    base_12_nk, _ = build_stage_node_12day_static_base(
                        gk,
                        g0_list[b],
                        day_seq_g0_list[b],
                        stats_14d_g0_list[b],
                        g0_has_sensor[b],
                    )
                    sparse_cheb = build_sparse_scaled_laplacian(gk, device=dev, dtype=torch.float32)
                    if "is_closed_road" in gk:
                        closed_s = gk["is_closed_road"].to(device=dev) >= 0.5
                    else:
                        closed_s = gk["x_static"][:, 1].to(device=dev) <= 1e-6
                    if cache_stage_graphs:
                        stage_prep_cache[s_id] = (base_12_nk, sparse_cheb, closed_s)

                nk = int(base_12_nk.shape[1])
                pad_n = nmax_pad - nk
                for start in range(0, len(day_list), self.chunk_days):
                    sub_days = day_list[start : start + self.chunk_days]
                    d_sub = len(sub_days)
                    # `(D_sub, 12, N_k, F_in)` -> COAT input `(D_sub, N_k, F_in, 12)`
                    x_chunk_12 = attach_target_day_conditioners(
                        base_12_nk,
                        day_indices=sub_days,
                        post_dow_b=post_dow[b],
                        stage_age_b=stage_age[b],
                        is_step_shock_b=is_step_shock[b],
                    )
                    x_coat = x_chunk_12.permute(0, 2, 3, 1).contiguous()
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        out_coat = self.coat(x_coat.float(), sparse_cheb)  # (D_sub, N_k, 192)

                    raw_curve = out_coat.to(dtype=dt).view(
                        d_sub, nk, self.slots_per_day, self.num_channels
                    )
                    flat = raw_curve.reshape(
                        d_sub * nk, self.slots_per_day, self.num_channels
                    ).transpose(1, 2)
                    smooth = (flat + self.time_smooth(flat)).transpose(1, 2).view(
                        d_sub, nk, self.slots_per_day, self.num_channels
                    )
                    y_sub = smooth.permute(0, 2, 1, 3).contiguous()  # (D_sub, 96, N_k, 2)
                    y_sub = (g_city * y_sub + b_city).to(dtype=dt)

                    z_b = zero_norm[b].view(1, 1, self.num_channels)
                    for idx_local, d_orig in enumerate(sub_days):
                        y_bd = y_sub[idx_local]  # (96, N_k, 2)
                        if post_closed is not None:
                            closed_bd = post_closed[b, d_orig, :nk].to(
                                device=dev, dtype=torch.bool
                            )
                        else:
                            closed_bd = closed_s
                        if bool(closed_bd.any()):
                            y_bd = torch.where(
                                closed_bd.view(1, nk, 1), z_b.expand_as(y_bd), y_bd
                            )
                        if pad_n > 0:
                            y_bd = F.pad(y_bd, (0, 0, 0, pad_n))
                        day_preds_b[d_orig] = y_bd

            batch_trajs.append(torch.stack([t for t in day_preds_b if t is not None], dim=0))

        y_hat = torch.stack(batch_trajs, dim=0)
        return {
            "y_hat_norm": y_hat,
            "y_basis_norm": y_hat,
            "gated_res": torch.zeros_like(y_hat),
            "s_k": torch.ones((bsz, k_days, nmax_pad), device=dev, dtype=dt),
        }
