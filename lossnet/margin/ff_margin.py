"""FF energy excess for SEAL margin Δ (GT topology + pred/GT coords)."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

import dgl
import torch
from rdkit import Chem, RDLogger

from flowmol.analysis.ff_energy import compute_mmff_energy
from flowmol.analysis.molecule_builder import (
    build_molecule,
    copy_graph,
    extract_moldata_from_graph,
)
from flowmol.data_processing.utils import get_upper_edge_mask

RDLogger.DisableLog("rdApp.*")


def _fake_atom_mask(a_oh: torch.Tensor, fake_atoms: bool) -> Optional[torch.Tensor]:
    if not fake_atoms:
        return None
    return a_oh.argmax(dim=-1) == (a_oh.shape[-1] - 1)


def _real_atom_cache_key(
    positions: torch.Tensor,
    atom_types: torch.Tensor,
    charges: torch.Tensor,
    edge_types: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    fake_mask: Optional[torch.Tensor],
) -> str:
    """Hash GT topology + coords of real atoms only (fake atoms excluded)."""
    if fake_mask is not None and fake_mask.any():
        keep = ~fake_mask
        positions = positions[keep]
        atom_types = atom_types[keep]
        charges = charges[keep]
        old_to_new = -torch.ones(fake_mask.shape[0], dtype=torch.long, device=positions.device)
        old_to_new[keep] = torch.arange(int(keep.sum().item()), device=positions.device)
        src_m = old_to_new[src]
        dst_m = old_to_new[dst]
        edge_keep = (src_m >= 0) & (dst_m >= 0)
        src = src_m[edge_keep]
        dst = dst_m[edge_keep]
        edge_types = edge_types[edge_keep]

    h = hashlib.sha1()
    for t in (positions, atom_types, charges, edge_types, src, dst):
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _mmff_one_graph(
    gi: dgl.DGLGraph,
    positions: torch.Tensor,
    atom_type_map: List[str],
    fake_atoms: bool,
    explicit_aromaticity: bool,
) -> Optional[float]:
    """MMFF energy for one molecule: GT a/c/e + given coords. Fake atoms stripped."""
    g = copy_graph(gi)
    # Force CPU for RDKit
    g = g.to("cpu")
    pos_cpu = positions.detach().cpu().float()
    g.ndata["x_1"] = pos_cpu
    g.ndata["a_1"] = g.ndata["a_1_true"]
    g.ndata["c_1"] = g.ndata["c_1_true"]
    g.edata["e_1"] = g.edata["e_1_true"]
    if "ue_mask" not in g.edata:
        g.edata["ue_mask"] = get_upper_edge_mask(g)

    type_map = list(atom_type_map)
    if fake_atoms and "Sn" not in type_map:
        # extract_moldata_from_graph treats index len(type_map) - 2 as the fake-atom token
        type_map = type_map + ["Sn", "Se"]

    try:
        pos, atoms, charges, bond_types, bond_src, bond_dst = extract_moldata_from_graph(
            g,
            type_map,
            ctmc_mol=False,
            fake_atoms=fake_atoms,
            show_fake_atoms=False,
            explicit_aromaticity=explicit_aromaticity,
        )
        mol = build_molecule(pos, atoms, charges, bond_src, bond_dst, bond_types)
        if mol is None:
            return None
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        return compute_mmff_energy(mol)
    except Exception:
        return None


@torch.no_grad()
def mmff_energies_batch(
    g: dgl.DGLGraph,
    positions: torch.Tensor,
    atom_type_map: List[str],
    fake_atoms: bool = False,
    explicit_aromaticity: bool = False,
    gt_cache: Optional[Dict[str, Optional[float]]] = None,
    use_gt_cache: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-molecule MMFF energies for ``positions`` on GT topology (a/c/e_1_true).

    Returns energies (B,) and success (B,). Failures -> energy 0, success False.
    """
    device = positions.device
    batch_size = int(g.batch_size)
    energies = torch.zeros(batch_size, device=device, dtype=torch.float32)
    success = torch.zeros(batch_size, device=device, dtype=torch.bool)

    graphs = dgl.unbatch(g)
    node_offset = 0
    for i, gi in enumerate(graphs):
        n_i = gi.num_nodes()
        pos_i = positions[node_offset:node_offset + n_i]
        node_offset += n_i

        e_val: Optional[float] = None
        if use_gt_cache and gt_cache is not None:
            a = gi.ndata["a_1_true"]
            c = gi.ndata["c_1_true"]
            e = gi.edata["e_1_true"]
            src, dst = gi.edges()
            key = _real_atom_cache_key(
                pos_i, a, c, e, src, dst, _fake_atom_mask(a, fake_atoms)
            )
            if key in gt_cache:
                e_val = gt_cache[key]
            else:
                e_val = _mmff_one_graph(
                    gi, pos_i, atom_type_map, fake_atoms, explicit_aromaticity
                )
                gt_cache[key] = e_val
        else:
            e_val = _mmff_one_graph(
                gi, pos_i, atom_type_map, fake_atoms, explicit_aromaticity
            )

        if e_val is not None:
            energies[i] = float(e_val)
            success[i] = True

    return energies, success
