from pathlib import Path
 
def flowmol_root() -> str:
    """Returns the repository root (data/, evaluation/, ...); the package lives at tasknet/flowmol."""
    import flowmol
    fm_path = str(flowmol.__path__[0])
    return str(Path(fm_path).parents[1])
