"""Single-head margin Δ: coordinate RMSE, MMFF energy excess, or both.

Δ (same as 4D-Humans MARGIN_DELTA_MODE):
  rmse     -> α * RMSE
  ff       -> β * relu(E_ff(pred) - E_ff(gt))   (0 on FF failure)
  rmse_ff  -> α * RMSE + β_eff * relu(...)

``ff`` falls back to RMSE before ``ff_warmup_epochs`` and after FF is disabled
for failing too often. A composed geometry delta (``delta_compose``) can replace
the whole thing through ``delta_override``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import dgl
import torch

from lossnet.margin.rmse import molecule_rmse


class ScalarDelta:
    VALID_DELTA_MODES = ("rmse", "ff", "rmse_ff")

    def __init__(
        self,
        delta_mode: str = "rmse",
        alpha: float = 1.0,
        ff_beta: float = 0.0,
        ff_warmup_epochs: float = 1.0,
        ff_fail_rate_disable: float = 0.5,
        ff_fail_min_samples: int = 64,
        atom_type_map: Optional[list] = None,
        fake_atoms: bool = False,
        explicit_aromaticity: bool = False,
    ):
        self.delta_mode = str(delta_mode).lower()
        if self.delta_mode not in self.VALID_DELTA_MODES:
            raise ValueError(
                f"delta_mode must be one of {self.VALID_DELTA_MODES}, got {delta_mode!r}"
            )
        self.alpha = float(alpha)
        self.ff_beta = float(ff_beta)
        self.ff_warmup_epochs = float(ff_warmup_epochs)
        self.ff_fail_rate_disable = float(ff_fail_rate_disable)
        self.ff_fail_min_samples = int(ff_fail_min_samples)
        self.atom_type_map = list(atom_type_map) if atom_type_map is not None else None
        self.fake_atoms = bool(fake_atoms)
        self.explicit_aromaticity = bool(explicit_aromaticity)

        self._gt_ff_cache: Dict[str, Optional[float]] = {}
        self._ff_n_total = 0
        self._ff_n_fail = 0
        self._ff_disabled = False

    @property
    def uses_ff(self) -> bool:
        return self.delta_mode in ("ff", "rmse_ff") and not self._ff_disabled

    def _update_fail_stats(self, success: torch.Tensor) -> None:
        n = int(success.numel())
        n_fail = int((~success).sum().item())
        self._ff_n_total += n
        self._ff_n_fail += n_fail
        if (
            self._ff_n_total >= self.ff_fail_min_samples
            and (self._ff_n_fail / max(self._ff_n_total, 1)) > self.ff_fail_rate_disable
        ):
            if not self._ff_disabled:
                print(
                    f"[SEAL margin] disabling FF Δ: fail_rate="
                    f"{self._ff_n_fail / self._ff_n_total:.3f} > {self.ff_fail_rate_disable}"
                )
            self._ff_disabled = True

    def __call__(
        self,
        x_hat: torch.Tensor,
        x_gt: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        g: Optional[dgl.DGLGraph] = None,
        epoch_exact: float = 0.0,
        delta_override: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Returns per-molecule Δ (B,) and stats."""
        from lossnet.margin.ff_margin import mmff_energies_batch

        rmse = molecule_rmse(x_hat, x_gt, node_batch_idx, batch_num_nodes, node_mask=node_mask)
        ff_excess = torch.zeros_like(rmse)
        ff_fail_rate = 0.0
        beta_eff = 0.0

        want_ff = self.delta_mode in ("ff", "rmse_ff") and delta_override is None
        past_warmup = epoch_exact >= self.ff_warmup_epochs

        if want_ff and past_warmup and not self._ff_disabled:
            if g is None or self.atom_type_map is None:
                raise ValueError("FF margin delta requires graph g and atom_type_map")
            e_pred, ok_pred = mmff_energies_batch(
                g, x_hat, self.atom_type_map,
                fake_atoms=self.fake_atoms,
                explicit_aromaticity=self.explicit_aromaticity,
                gt_cache=None, use_gt_cache=False,
            )
            e_gt, ok_gt = mmff_energies_batch(
                g, x_gt, self.atom_type_map,
                fake_atoms=self.fake_atoms,
                explicit_aromaticity=self.explicit_aromaticity,
                gt_cache=self._gt_ff_cache, use_gt_cache=True,
            )
            ok = ok_pred & ok_gt
            self._update_fail_stats(ok)
            ff_fail_rate = float((~ok).float().mean().item())
            excess = torch.relu(e_pred - e_gt)
            ff_excess = torch.where(ok, excess, torch.zeros_like(excess))
            if not self._ff_disabled:
                beta_eff = self.ff_beta

        if delta_override is not None:
            # Composed geometry delta (rmse + bond + dihedral + ...) replaces the FF/RMSE delta.
            delta = delta_override
        elif self.delta_mode == "rmse" or (self.delta_mode == "ff" and beta_eff == 0.0):
            # pure RMSE, or FF-only during warmup / after disable -> RMSE fallback
            delta = self.alpha * rmse
        elif self.delta_mode == "ff":
            delta = beta_eff * ff_excess
        else:  # rmse_ff
            delta = self.alpha * rmse + beta_eff * ff_excess

        stats = {
            "delta_rmse_mean": float(rmse.mean().item()),
            "delta_ff_excess_mean": float(ff_excess.mean().item()),
            "ff_beta_eff": float(beta_eff),
            "ff_fail_rate": float(ff_fail_rate),
            "ff_fail_rate_cum": float(self._ff_n_fail / max(self._ff_n_total, 1)),
            "ff_disabled": float(self._ff_disabled),
            "gt_ff_cache_size": float(len(self._gt_ff_cache)),
            "rmse": float(rmse.mean().detach()),
            "delta": float(delta.mean().detach()),
        }
        return delta, stats
