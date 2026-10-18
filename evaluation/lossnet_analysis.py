#!/usr/bin/env python3
"""Post-hoc loss-net analysis.

Subcommands use the same arguments and the same computation as the previous
separate scripts:

  landscape   energy vs MMFF drop, and gradient/random line scan
              (formerly probe_loss_net.py)
  ranking     pairwise ranking of RMSE on graph-conditioned samples
              (formerly analysis_lossnet.py)

Examples:
  python evaluation/lossnet_analysis.py landscape --generator RUN.ckpt --loss_checkpoints A.ckpt B.ckpt --out_json out.json
  python evaluation/lossnet_analysis.py ranking --checkpoint RUN.ckpt --n_mols 500
"""

from __future__ import annotations

import sys


_COMMANDS = {
    "landscape": ("posthoc.lossnet_landscape", "energy landscape and line scan"),
    "ranking": ("posthoc.lossnet_ranking", "RMSE ranking accuracy"),
}


def main(argv=None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.rstrip())
        print("\nCommands:")
        for name, (_, blurb) in _COMMANDS.items():
            print(f"  {name:12} {blurb}")
        print("\nPass COMMAND -h for that command's arguments.")
        return
    command, rest = argv[0], argv[1:]
    if command not in _COMMANDS:
        raise SystemExit(
            f"Unknown command {command!r}. Expected one of: {', '.join(_COMMANDS)}."
        )
    module_name, _ = _COMMANDS[command]
    sys.argv = [f"lossnet_analysis.py {command}", *rest]
    module = __import__(module_name, fromlist=["main"])
    module.main()


if __name__ == "__main__":
    main()
