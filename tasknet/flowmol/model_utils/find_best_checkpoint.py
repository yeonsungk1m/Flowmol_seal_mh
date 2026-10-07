"""Select the val-best checkpoint from a Lightning ModelCheckpoint directory."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch


def _resolve_local(path: Path, ckpt_dir: Path) -> Optional[Path]:
    cand = ckpt_dir / Path(path).name
    return cand if cand.exists() else None


def collect_checkpoint_scores(ckpt_dir: Path) -> Dict[Path, float]:
    """Map existing checkpoint paths -> best known val monitor scores (lower is better)."""
    ckpt_dir = Path(ckpt_dir)
    scores: Dict[Path, float] = {}

    candidates = (list(ckpt_dir.glob("epoch=*.ckpt")) + list(ckpt_dir.glob("best*.ckpt"))
                  + list(ckpt_dir.glob("last*.ckpt")))
    for ckpt in candidates:
        try:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)

        for cb_state in state.get("callbacks", {}).values():
            if not isinstance(cb_state, dict):
                continue

            best_k = cb_state.get("best_k_models")
            if isinstance(best_k, dict):
                for path, score in best_k.items():
                    local = _resolve_local(Path(path), ckpt_dir)
                    if local is None:
                        continue
                    sc = float(score)
                    if local not in scores or sc < scores[local]:
                        scores[local] = sc

            bmp = cb_state.get("best_model_path")
            bms = cb_state.get("best_model_score")
            if bmp is not None and bms is not None:
                local = _resolve_local(Path(bmp), ckpt_dir)
                if local is None:
                    continue
                sc = float(bms)
                if local not in scores or sc < scores[local]:
                    scores[local] = sc

    return scores


def find_best_checkpoint(ckpt_dir: Path) -> Tuple[Path, float]:
    """Return (path, score) for the lowest val_total_loss among saved checkpoints."""
    scores = collect_checkpoint_scores(ckpt_dir)
    if not scores:
        raise FileNotFoundError(
            f"No scored checkpoints found under {ckpt_dir}. "
            "Expected Lightning ModelCheckpoint state with best_k_models."
        )
    best_path, best_score = min(scores.items(), key=lambda item: item[1])
    return best_path, best_score


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt_dir", type=Path, help="Directory containing .ckpt files")
    p.add_argument("--list", action="store_true", help="Print all scored candidates")
    args = p.parse_args()

    scores = collect_checkpoint_scores(args.ckpt_dir)
    ordered = sorted(scores.items(), key=lambda item: item[1])
    if args.list:
        for path, score in ordered:
            print(f"{score:.6f}\t{path}")
    best_path, best_score = ordered[0]
    print(f"BEST\t{best_score:.6f}\t{best_path}")
