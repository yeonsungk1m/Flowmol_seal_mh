import functools
import torch

# Checkpoints and processed data files hold pathlib objects and plain Python containers, which
# torch>=2.6 refuses under its default weights_only=True. pytorch_lightning 2.1 calls torch.load
# without the argument (checkpoint resume, load_from_checkpoint), so make weights_only=False the
# default for every caller; an explicit weights_only=... still wins.
if not getattr(torch.load, '_weights_only_default_false', False):
    _torch_load = torch.load

    @functools.wraps(_torch_load)
    def _load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return _torch_load(*args, **kwargs)

    _load._weights_only_default_false = True
    torch.load = _load

from flowmol.models.flowmol import FlowMol
