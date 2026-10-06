# tasknet

Generative backbones (task-nets) trained with the SEAL loss-nets in `../lossnet/`.

| Package | Model |
|---------|-------|
| `flowmol/` | FlowMol3 (upstream Dunni3/FlowMol) with SEAL hooks in `models/flowmol.py` |

To add another backbone (e.g. Megalodon), give it its own top-level package here
(`tasknet/megalodon/`) and add it to `include` under `[tool.setuptools.packages.find]`
in `pyproject.toml`. Packages are imported by their own name (`import flowmol`), so
`tasknet/` must be on `PYTHONPATH` or installed with `pip install -e .`.

The loss-net reads the task-net through `lossnet.features.LossNetInput`: the noisy
state and time the task-net saw (`noisy_state`) and its endpoint prediction
(`predicted_candidate`). A new task-net needs to produce those two.
