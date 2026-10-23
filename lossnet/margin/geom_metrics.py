"""Geometric constraints on GT topology for the SEAL loss net.

All quantities are functions of atom coordinates only (packed ``(N_atoms, 3)``),
so they are differentiable and run on GPU. Topology comes from ``e_1_true`` on
the batched DGL graph and never changes, so the index tensors are built once per
graph and reused for gold / pred / every negative.

Per molecule, against gold coordinates:

  bond     sqrt(mean over GT bonds of (len - len_gold)^2)          [A]
  angle    sqrt(mean over i-j-k of (theta - theta_gold)^2)         [rad]
  dihedral sqrt(mean over i-j-k-l of wrap(phi - phi_gold)^2)       [rad]
  clash    sqrt(mean over non-bonded pairs of relu(r_min - r)^2)   [A]

``clash`` is the only one that does not reference gold coordinates: it measures
whether a structure is physically legal on its own. Use the excess form
``relu(clash(cand) - clash(gold))`` when feeding it into a gold-referenced delta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import dgl
import torch

# Fallback VdW radii in Angstrom, used when RDKit is unavailable.
_FALLBACK_VDW = {
    "H": 1.2, "C": 1.7, "N": 1.6, "O": 1.55, "F": 1.5, "P": 1.95,
    "S": 1.8, "Cl": 1.8, "Br": 1.9, "I": 2.1, "B": 1.8, "Si": 2.1,
    "Se": 1.9, "Sn": 2.2,
}
_DEFAULT_VDW = 1.7


def vdw_radii_tensor(
    atom_type_map: Sequence[str],
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-atom-type VdW radius in Angstrom, indexed like ``atom_type_map``."""
    try:
        from rdkit import Chem

        table = Chem.GetPeriodicTable()

        def lookup(symbol: str) -> float:
            try:
                return float(table.GetRvdw(symbol))
            except Exception:
                return float(_FALLBACK_VDW.get(symbol, _DEFAULT_VDW))
    except Exception:
        def lookup(symbol: str) -> float:
            return float(_FALLBACK_VDW.get(symbol, _DEFAULT_VDW))

    return torch.tensor([lookup(s) for s in atom_type_map], device=device, dtype=dtype)


@dataclass
class GeometryIndex:
    """Topology-derived index tensors for one batched graph. Coordinate-free."""

    bond_i: torch.Tensor          # (n_bond,)
    bond_j: torch.Tensor
    bond_mol: torch.Tensor        # (n_bond,) molecule id
    angle_i: torch.Tensor         # (n_angle,) outer atom
    angle_j: torch.Tensor         # center atom
    angle_k: torch.Tensor         # outer atom
    angle_mol: torch.Tensor
    dih_i: torch.Tensor           # (n_dih,)
    dih_j: torch.Tensor
    dih_k: torch.Tensor
    dih_l: torch.Tensor
    dih_mol: torch.Tensor
    pair_a: torch.Tensor          # (n_pair,) non-bonded pair, excludes 1-2 and 1-3
    pair_b: torch.Tensor
    pair_mol: torch.Tensor
    pair_r_min: torch.Tensor      # (n_pair,) clash threshold in Angstrom
    batch_size: int

    @property
    def n_bond(self) -> int:
        return int(self.bond_i.numel())

    @property
    def n_angle(self) -> int:
        return int(self.angle_j.numel())

    @property
    def n_dihedral(self) -> int:
        return int(self.dih_j.numel())

    @property
    def n_pair(self) -> int:
        return int(self.pair_a.numel())


def _gt_bonds(g: dgl.DGLGraph) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unique GT bonds (upper triangle, bond order != 0) as global node ids."""
    # Resolve the task-net helper only when needed; importing it at module load
    # creates a cycle through flowmol -> lossnet.loss -> geom_metrics.
    from flowmol.data_processing.utils import get_upper_edge_mask

    upper = get_upper_edge_mask(g)
    e = g.edata["e_1_true"]
    is_bond = e.argmax(dim=-1) != 0
    keep = upper & is_bond
    src, dst = g.edges()
    return src[keep], dst[keep]


def _neighbor_blocks(
    bond_i: torch.Tensor,
    bond_j: torch.Tensor,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Sorted adjacency. Returns (center, neighbor, block_start_per_node, max_degree)."""
    center = torch.cat([bond_i, bond_j])
    neighbor = torch.cat([bond_j, bond_i])
    order = torch.argsort(center, stable=True)
    center = center[order]
    neighbor = neighbor[order]
    degree = torch.zeros(num_nodes, dtype=torch.long, device=bond_i.device)
    degree.scatter_add_(0, center, torch.ones_like(center))
    start = torch.zeros(num_nodes, dtype=torch.long, device=bond_i.device)
    if num_nodes > 1:
        start[1:] = torch.cumsum(degree, dim=0)[:-1]
    max_degree = int(degree.max().item()) if num_nodes > 0 and degree.numel() else 0
    return neighbor, degree, start, max_degree


def _build_angles(
    bond_i: torch.Tensor,
    bond_j: torch.Tensor,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All i-j-k with i<k, both bonded to center j."""
    device = bond_i.device
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if bond_i.numel() == 0:
        return empty, empty, empty

    neighbor, degree, start, max_degree = _neighbor_blocks(bond_i, bond_j, num_nodes)
    if max_degree < 2:
        return empty, empty, empty

    nodes = torch.arange(num_nodes, device=device)
    i_list: List[torch.Tensor] = []
    j_list: List[torch.Tensor] = []
    k_list: List[torch.Tensor] = []
    for a in range(max_degree):
        for b in range(a + 1, max_degree):
            valid = degree > b
            if not bool(valid.any()):
                continue
            centers = nodes[valid]
            base = start[valid]
            i_list.append(neighbor[base + a])
            j_list.append(centers)
            k_list.append(neighbor[base + b])
    if not j_list:
        return empty, empty, empty
    return torch.cat(i_list), torch.cat(j_list), torch.cat(k_list)


def _build_dihedrals(
    bond_i: torch.Tensor,
    bond_j: torch.Tensor,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """All i-j-k-l around each GT bond j-k, with i bonded to j and l bonded to k."""
    device = bond_i.device
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if bond_i.numel() == 0:
        return empty, empty, empty, empty

    neighbor, degree, start, max_degree = _neighbor_blocks(bond_i, bond_j, num_nodes)
    if max_degree < 2:
        return empty, empty, empty, empty

    j_center = bond_i
    k_center = bond_j
    deg_j = degree[j_center]
    deg_k = degree[k_center]
    start_j = start[j_center]
    start_k = start[k_center]

    i_list: List[torch.Tensor] = []
    j_list: List[torch.Tensor] = []
    k_list: List[torch.Tensor] = []
    l_list: List[torch.Tensor] = []
    for a in range(max_degree):
        has_a = deg_j > a
        if not bool(has_a.any()):
            continue
        cand_i = neighbor[(start_j + a).clamp(max=max(neighbor.numel() - 1, 0))]
        for b in range(max_degree):
            has_b = deg_k > b
            valid = has_a & has_b
            if not bool(valid.any()):
                continue
            cand_l = neighbor[(start_k + b).clamp(max=max(neighbor.numel() - 1, 0))]
            # i must differ from k, l must differ from j, and i != l (avoids 3-rings)
            valid = valid & (cand_i != k_center) & (cand_l != j_center) & (cand_i != cand_l)
            if not bool(valid.any()):
                continue
            i_list.append(cand_i[valid])
            j_list.append(j_center[valid])
            k_list.append(k_center[valid])
            l_list.append(cand_l[valid])
    if not j_list:
        return empty, empty, empty, empty
    return torch.cat(i_list), torch.cat(j_list), torch.cat(k_list), torch.cat(l_list)


def _build_nonbonded_pairs(
    g: dgl.DGLGraph,
    bond_i: torch.Tensor,
    bond_j: torch.Tensor,
    angle_i: torch.Tensor,
    angle_k: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    radii: Optional[torch.Tensor],
    clash_scale: float,
    real_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same-molecule atom pairs excluding 1-2 and 1-3, with per-pair r_min."""
    device = bond_i.device
    num_nodes = int(node_batch_idx.numel())
    empty = torch.zeros(0, dtype=torch.long, device=device)

    # All same-molecule pairs, one vectorized triu per molecule.
    a_chunks: List[torch.Tensor] = []
    b_chunks: List[torch.Tensor] = []
    offset = 0
    for mol in range(int(batch_num_nodes.shape[0])):
        n_i = int(batch_num_nodes[mol].item())
        if n_i > 1:
            tri = torch.triu_indices(n_i, n_i, offset=1, device=device)
            a_chunks.append(tri[0] + offset)
            b_chunks.append(tri[1] + offset)
        offset += n_i
    if not a_chunks:
        return empty, empty, torch.zeros(0, device=device, dtype=torch.float32)

    pair_a = torch.cat(a_chunks)
    pair_b = torch.cat(b_chunks)

    # Drop 1-2 and 1-3 pairs, plus any pair touching a padding atom.
    excluded_keys: List[torch.Tensor] = []
    for first, second in ((bond_i, bond_j), (angle_i, angle_k)):
        if first.numel() == 0:
            continue
        lo = torch.minimum(first, second)
        hi = torch.maximum(first, second)
        excluded_keys.append(lo * num_nodes + hi)
    pair_keys = pair_a * num_nodes + pair_b
    if excluded_keys:
        keep = ~torch.isin(pair_keys, torch.cat(excluded_keys))
    else:
        keep = torch.ones_like(pair_keys, dtype=torch.bool)
    if real_mask is not None:
        keep = keep & real_mask[pair_a] & real_mask[pair_b]
    pair_a = pair_a[keep]
    pair_b = pair_b[keep]
    if pair_a.numel() == 0:
        return empty, empty, torch.zeros(0, device=device, dtype=torch.float32)

    if radii is None:
        r_min = torch.full(
            (pair_a.numel(),), float(clash_scale) * 2.0 * _DEFAULT_VDW, device=device
        )
    else:
        types = g.ndata["a_1_true"].argmax(dim=-1).clamp(max=radii.numel() - 1)
        r_atom = radii.to(device)[types]
        r_min = float(clash_scale) * (r_atom[pair_a] + r_atom[pair_b])
    del num_nodes
    return pair_a, pair_b, r_min


@torch.no_grad()
def build_geometry_index(
    g: dgl.DGLGraph,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    atom_type_map: Optional[Sequence[str]] = None,
    clash_scale: float = 0.8,
    real_mask: Optional[torch.Tensor] = None,
    need_clash: bool = True,
) -> GeometryIndex:
    """Build bond / angle / dihedral / non-bonded indices from GT topology."""
    bond_i, bond_j = _gt_bonds(g)
    num_nodes = int(g.num_nodes())

    if real_mask is not None and bond_i.numel() > 0:
        keep = real_mask[bond_i] & real_mask[bond_j]
        bond_i, bond_j = bond_i[keep], bond_j[keep]

    angle_i, angle_j, angle_k = _build_angles(bond_i, bond_j, num_nodes)
    dih_i, dih_j, dih_k, dih_l = _build_dihedrals(bond_i, bond_j, num_nodes)

    if need_clash:
        radii = (
            vdw_radii_tensor(atom_type_map, device=g.device)
            if atom_type_map is not None
            else None
        )
        pair_a, pair_b, pair_r_min = _build_nonbonded_pairs(
            g, bond_i, bond_j, angle_i, angle_k,
            node_batch_idx, batch_num_nodes, radii, clash_scale, real_mask,
        )
    else:
        empty = torch.zeros(0, dtype=torch.long, device=g.device)
        pair_a, pair_b = empty, empty
        pair_r_min = torch.zeros(0, device=g.device)

    return GeometryIndex(
        bond_i=bond_i,
        bond_j=bond_j,
        bond_mol=node_batch_idx[bond_i] if bond_i.numel() else bond_i,
        angle_i=angle_i,
        angle_j=angle_j,
        angle_k=angle_k,
        angle_mol=node_batch_idx[angle_j] if angle_j.numel() else angle_j,
        dih_i=dih_i,
        dih_j=dih_j,
        dih_k=dih_k,
        dih_l=dih_l,
        dih_mol=node_batch_idx[dih_j] if dih_j.numel() else dih_j,
        pair_a=pair_a,
        pair_b=pair_b,
        pair_mol=node_batch_idx[pair_a] if pair_a.numel() else pair_a,
        pair_r_min=pair_r_min,
        batch_size=int(batch_num_nodes.shape[0]),
    )


def _masked_rms_per_mol(
    values: torch.Tensor,
    mol_idx: torch.Tensor,
    batch_size: int,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """sqrt(sum w*v^2 / sum w) per molecule. Molecules with no terms give 0."""
    device = values.device if values.numel() else mol_idx.device
    dtype = values.dtype if values.numel() else torch.float32
    num = torch.zeros(batch_size, device=device, dtype=dtype)
    den = torch.zeros(batch_size, device=device, dtype=dtype)
    if values.numel() == 0:
        return num
    w = torch.ones_like(values) if weight is None else weight.to(values.dtype)
    num = num.scatter_add(0, mol_idx, w * values.square())
    den = den.scatter_add(0, mol_idx, w)
    return torch.sqrt(num / den.clamp(min=1e-8)) * (den > 0).to(dtype)


def _wrap_angle(delta: torch.Tensor) -> torch.Tensor:
    """Map an angle difference into [-pi, pi]."""
    import math

    two_pi = 2.0 * math.pi
    return delta - two_pi * torch.round(delta / two_pi)


def bond_lengths(positions: torch.Tensor, idx: GeometryIndex) -> torch.Tensor:
    if idx.n_bond == 0:
        return positions.new_zeros(0)
    return torch.linalg.norm(positions[idx.bond_i] - positions[idx.bond_j], dim=-1)


def bond_angles(positions: torch.Tensor, idx: GeometryIndex) -> torch.Tensor:
    """atan2-based angle at the center atom. Stable near 0 and pi."""
    if idx.n_angle == 0:
        return positions.new_zeros(0)
    v1 = positions[idx.angle_i] - positions[idx.angle_j]
    v2 = positions[idx.angle_k] - positions[idx.angle_j]
    cross = torch.linalg.cross(v1, v2, dim=-1)
    return torch.atan2(torch.linalg.norm(cross, dim=-1), (v1 * v2).sum(dim=-1))


def dihedral_angles(
    positions: torch.Tensor,
    idx: GeometryIndex,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torsion angle and |sin| of the two defining bond angles (for masking)."""
    if idx.n_dihedral == 0:
        return positions.new_zeros(0), positions.new_zeros(0)
    b1 = positions[idx.dih_j] - positions[idx.dih_i]
    b2 = positions[idx.dih_k] - positions[idx.dih_j]
    b3 = positions[idx.dih_l] - positions[idx.dih_k]
    n1 = torch.linalg.cross(b1, b2, dim=-1)
    n2 = torch.linalg.cross(b2, b3, dim=-1)
    b2_norm = torch.linalg.norm(b2, dim=-1, keepdim=True).clamp(min=1e-8)
    m = torch.linalg.cross(n1, b2 / b2_norm, dim=-1)
    phi = torch.atan2((m * n2).sum(dim=-1), (n1 * n2).sum(dim=-1))

    # |sin| of angle(i,j,k) and angle(j,k,l); small values mean a degenerate plane.
    sin_ijk = torch.linalg.norm(n1, dim=-1) / (
        torch.linalg.norm(b1, dim=-1) * b2_norm.squeeze(-1)
    ).clamp(min=1e-8)
    sin_jkl = torch.linalg.norm(n2, dim=-1) / (
        b2_norm.squeeze(-1) * torch.linalg.norm(b3, dim=-1)
    ).clamp(min=1e-8)
    return phi, torch.minimum(sin_ijk, sin_jkl)


def bond_length_rms(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    idx: GeometryIndex,
) -> torch.Tensor:
    """(B,) RMS bond-length deviation from gold, in Angstrom."""
    if idx.n_bond == 0:
        return positions.new_zeros(idx.batch_size)
    diff = bond_lengths(positions, idx) - bond_lengths(positions_gold, idx)
    return _masked_rms_per_mol(diff, idx.bond_mol, idx.batch_size)


def bond_angle_rms(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    idx: GeometryIndex,
) -> torch.Tensor:
    """(B,) RMS bond-angle deviation from gold, in radians."""
    if idx.n_angle == 0:
        return positions.new_zeros(idx.batch_size)
    diff = bond_angles(positions, idx) - bond_angles(positions_gold, idx)
    return _masked_rms_per_mol(diff, idx.angle_mol, idx.batch_size)


def dihedral_rms(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    idx: GeometryIndex,
    sin_threshold: float = 0.1,
) -> torch.Tensor:
    """(B,) RMS torsion deviation from gold, in radians.

    Torsions whose defining planes are near-degenerate in either structure are
    dropped, so gold and candidate always use the same set of torsions.
    """
    if idx.n_dihedral == 0:
        return positions.new_zeros(idx.batch_size)
    phi, sin_cand = dihedral_angles(positions, idx)
    phi_gold, sin_gold = dihedral_angles(positions_gold, idx)
    keep = (torch.minimum(sin_cand, sin_gold) >= float(sin_threshold)).to(phi.dtype)
    diff = _wrap_angle(phi - phi_gold)
    return _masked_rms_per_mol(diff, idx.dih_mol, idx.batch_size, weight=keep)


def clash_rms(positions: torch.Tensor, idx: GeometryIndex) -> torch.Tensor:
    """(B,) RMS non-bonded overlap relu(r_min - r), in Angstrom. Gold-free."""
    if idx.n_pair == 0:
        return positions.new_zeros(idx.batch_size)
    r = torch.linalg.norm(positions[idx.pair_a] - positions[idx.pair_b], dim=-1)
    overlap = torch.relu(idx.pair_r_min.to(r.dtype) - r)
    return _masked_rms_per_mol(overlap, idx.pair_mol, idx.batch_size)


def clash_excess(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    idx: GeometryIndex,
) -> torch.Tensor:
    """(B,) relu(clash(cand) - clash(gold)): only penalize overlap gold does not have."""
    return torch.relu(clash_rms(positions, idx) - clash_rms(positions_gold, idx))


GEOM_TERMS = ("bond", "angle", "dihedral", "clash")


def geometry_terms(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    idx: GeometryIndex,
    terms: Sequence[str] = GEOM_TERMS,
    dihedral_sin_threshold: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """Named (B,) geometry deltas against gold. ``clash`` uses the excess form."""
    out: Dict[str, torch.Tensor] = {}
    for name in terms:
        if name == "bond":
            out[name] = bond_length_rms(positions, positions_gold, idx)
        elif name == "angle":
            out[name] = bond_angle_rms(positions, positions_gold, idx)
        elif name == "dihedral":
            out[name] = dihedral_rms(
                positions, positions_gold, idx, sin_threshold=dihedral_sin_threshold
            )
        elif name == "clash":
            out[name] = clash_excess(positions, positions_gold, idx)
        else:
            raise ValueError(f"Unknown geometry term {name!r}. Valid: {GEOM_TERMS}")
    return out
