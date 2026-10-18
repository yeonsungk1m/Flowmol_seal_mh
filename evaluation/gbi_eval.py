#!/usr/bin/env python3
"""GBI post-hoc evaluation.

Subcommands use the same arguments and the same computation as the previous
separate scripts:

  pos     coordinate update (formerly eval_gbi_metrics.py)
  weight  task-weight update (formerly eval_gbi_weight_opt.py)
  sweep   hyperparameter sweep (formerly gbi_sweep.py)
  score   validity / PoseBusters / MMFF scoring (formerly gbi_sweep_metrics.py)

Examples:
  python evaluation/gbi_eval.py pos --checkpoint RUN.ckpt --n_mols 1000 --before_sdf before.sdf --after_sdf after.sdf
  python evaluation/gbi_eval.py weight --checkpoint RUN.ckpt --grad_last_k 1 --before_sdf before.sdf --after_sdf after.sdf
  python evaluation/gbi_eval.py sweep --mode pos --checkpoint RUN.ckpt --out_dir sweep_pos
  python evaluation/gbi_eval.py score sweep_pos --pb_workers 16
"""

from __future__ import annotations

import sys


_COMMANDS = {
    "pos": ("posthoc.gbi_pos", "coordinate update"),
    "weight": ("posthoc.gbi_weight", "task-weight update"),
    "sweep": ("posthoc.gbi_sweep", "hyperparameter sweep"),
    "score": ("posthoc.gbi_score", "metric scoring"),
}


def main(argv=None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.rstrip())
        print("\nCommands:")
        for name, (_, blurb) in _COMMANDS.items():
            print(f"  {name:8} {blurb}")
        print("\nPass COMMAND -h for that command's arguments.")
        return
    command, rest = argv[0], argv[1:]
    if command not in _COMMANDS:
        raise SystemExit(
            f"Unknown command {command!r}. Expected one of: {', '.join(_COMMANDS)}."
        )
    module_name, _ = _COMMANDS[command]
    # The implementation parses sys.argv itself, so hand it only its own flags.
    sys.argv = [f"gbi_eval.py {command}", *rest]
    module = __import__(module_name, fromlist=["main"])
    module.main()


if __name__ == "__main__":
    main()
