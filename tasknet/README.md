# tasknet

Generative backbones (task-nets) trained with the SEAL loss-nets in `../lossnet/`.

| Package | Model |
|---------|-------|
| `flowmol/` | FlowMol3 (upstream Dunni3/FlowMol) with SEAL hooks in `models/flowmol.py` |
| `megalodon/` | Megalodon source, vendored from [NVIDIA-BioNeMo/megalodon](https://github.com/NVIDIA-BioNeMo/megalodon) at commit `7cf61f4` (2025-07-22, unmodified when vendored). Used through `flowmol/models/megalodon_tasknet.py` |

Packages are imported by their own name (`import flowmol`), so `tasknet/` must be on
`PYTHONPATH` (the `slurm/` scripts export it) or installed with `pip install -e .`.
