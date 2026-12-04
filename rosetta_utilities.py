from __future__ import annotations

import math
import time
from typing import Iterable

import numpy as np
from pyrosetta import rosetta
from pyrosetta.rosetta.core.conformation import Residue
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pack.task import PackerTask, TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import (
    IncludeCurrent,
    InitializeFromCommandline,
    RestrictToRepacking,
)
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import (
    ScoreFunction,
    ScoreFunctionFactory,
    score_type_from_name,
)
from pyrosetta.rosetta.protocols.minimization_packing import (
    MinMover,
    PackRotamersMover,
)
from pyrosetta.rosetta.protocols.moves import DsspMover

from rosetta_constants import (
    ANGLE,
    ATOM_PAIR,
    CHROMOPHORE_RESIDUES,
    COORDINATE,
    DIHEDRAL,
    DNA_BB_TORSION,
    DNA_SUGAR_CLOSE,
    FA_STACK,
    METAL_COORDINATION_CUTOFF,
    METAL_DONOR_ELEMENTS,
    POCKET_RESIDUE_DISTANCE_CUTOFF,
    RNA_SUGAR_CLOSE,
    RNA_TORSION,
    WATER_RESIDUES,
)

def windows_to_wsl_path(path: str) -> str:
    """Strip surrounding quotes and convert a Windows drive path to a WSL /mnt path."""
    path = path.strip("\"'")
    if len(path) >= 3 and path[0].isalpha() and path[1] == ":" and path[2] in ("\\", "/"):
        drive = path[0].lower()
        path = f"/mnt/{drive}" + path[2:].replace("\\", "/")
    return path

def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    mins, secs = divmod(seconds, 60.0)
    if mins < 60.0:
        return f"{int(mins)}m {secs:.2f}s"
    hours, mins = divmod(mins, 60.0)
    return f"{int(hours)}h {int(mins)}m {secs:.2f}s"

def is_water(res: Residue) -> bool:
    """Return True if residue is a water molecule."""
    return res.is_water() or res.name3().strip() in WATER_RESIDUES

def is_metal(res: Residue) -> bool:
    """Return True if residue is a non-virtual metal ion."""
    if res.is_virtual_residue() or is_water(res):
        return False
    return res.is_metal()

def is_ligand(res: Residue) -> bool:
    """Return True if residue is a non-virtual, non-water, non-metal ligand."""
    if res.is_virtual_residue() or is_water(res) or is_metal(res):
        return False
    return res.is_ligand()

def is_chromophore(res: Residue) -> bool:
    """Return True if residue is a covalently-embedded or known fluorescent protein chromophore."""
    if res.is_virtual_residue() or is_water(res) or is_metal(res):
        return False
    if res.name3().strip().upper() in CHROMOPHORE_RESIDUES:
        return True
    return (
        res.is_polymer()
        and res.is_protein()
        and not res.has("CA")
        and res.nheavyatoms() >= 10
    )

def is_ptm(res: Residue) -> bool:
    """Return True if residue is a protein residue carrying a native side-chain PTM patch."""
    if res.is_virtual_residue() or not res.is_protein() or is_chromophore(res):
        return False
    variants = {v.upper() for v in res.type().properties().get_list_of_variants()}
    non_term = {
        v for v in variants
        if "TERM" not in v and "LOWER" not in v and "UPPER" not in v
    }
    if res.name3().strip().upper() in {"SEP", "TPO", "PTR", "ALY", "MLZ", "MLY", "M3L", "HYP"}:
        return True
    return any(
        kw in v
        for v in non_term
        for kw in ("PHOSPHO", "ACETYL", "METHYL", "HYDROXYL", "CARBOXYL", "SULFAT")
    )

def detect_residue_types(pose: Pose) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
    """Detect residue classes present in the pose."""
    has_protein = False
    has_nucleic = False
    has_dna = False
    has_rna = False
    has_water = False
    has_metal = False
    has_ligand = False

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_protein():
            has_protein = True
        elif res.is_DNA():
            has_nucleic = True
            has_dna = True
        elif res.is_RNA():
            has_nucleic = True
            has_rna = True
        elif is_water(res):
            has_water = True
        elif is_metal(res):
            has_metal = True
        elif is_ligand(res):
            has_ligand = True

    return (
        has_protein,
        has_nucleic,
        has_dna,
        has_rna,
        has_water,
        has_metal,
        has_ligand,
    )

def get_residue_sets(pose: Pose) -> dict[str, set[int]]:
    """Partition pose residue indices by molecular class for protocol-level selection."""
    sets: dict[str, set[int]] = {
        "all": set(),
        "protein": set(),
        "chromophore": set(),
        "nucleic": set(),
        "dna": set(),
        "rna": set(),
        "polymer": set(),
        "ligand": set(),
        "metal": set(),
        "water": set(),
        "virtual": set(),
    }

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        sets["all"].add(i)
        if res.is_virtual_residue():
            sets["virtual"].add(i)
        elif is_water(res):
            sets["water"].add(i)
        elif is_metal(res):
            sets["metal"].add(i)
        elif is_chromophore(res):
            sets["chromophore"].add(i)
            if res.is_polymer():
                sets["polymer"].add(i)
        elif is_ligand(res):
            sets["ligand"].add(i)
        else:
            if res.is_polymer():
                sets["polymer"].add(i)
            if res.is_protein():
                sets["protein"].add(i)
            elif res.is_DNA():
                sets["nucleic"].add(i)
                sets["dna"].add(i)
            elif res.is_RNA():
                sets["nucleic"].add(i)
                sets["rna"].add(i)

    return sets

def get_residues_by_chain(pose: Pose, chain_ids: Iterable[str]) -> set[int]:
    """Select all non-virtual residue indices belonging to the given PDB chain ID(s)."""
    target_chains = set(chain_ids)
    pdb_info = pose.pdb_info()
    return {
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue()
        and (pdb_info.chain(i) if pdb_info is not None else str(pose.chain(i))) in target_chains
    }

def get_residues_within_cutoff(
    pose: Pose,
    target_residues: Iterable[int],
    distance_cutoff: float,
    *,
    include_targets: bool = True,
    exclude_virtual: bool = True,
    exclude_waters: bool = False,
) -> set[int]:
    """Find all residues having any heavy atom within distance_cutoff (Å) of target_residues."""
    pose.update_residue_neighbors()
    target_set = set(target_residues)
    selected: set[int] = set(target_set) if include_targets else set()

    for t_idx in target_set:
        t_res = pose.residue(t_idx)
        for r_idx in range(1, pose.total_residue() + 1):
            if r_idx in selected or r_idx in target_set:
                continue
            res = pose.residue(r_idx)
            if exclude_virtual and res.is_virtual_residue():
                continue
            if exclude_waters and is_water(res):
                continue

            nbr_dist = t_res.nbr_atom_xyz().distance(res.nbr_atom_xyz())
            if nbr_dist > t_res.nbr_radius() + res.nbr_radius() + distance_cutoff + 2.0:
                continue

            is_close = False
            for a_t in range(1, t_res.nheavyatoms() + 1):
                xyz_t = t_res.xyz(a_t)
                for a_r in range(1, res.nheavyatoms() + 1):
                    if (xyz_t - res.xyz(a_r)).norm() <= distance_cutoff:
                        is_close = True
                        break
                if is_close:
                    break
            if is_close:
                selected.add(r_idx)

    return selected

def get_jump_map(pose: Pose, virtual_root: int) -> dict[int, int]:
    """Map each FoldTree jump ID to its child residue index relative to virtual_root."""
    jump_map: dict[int, int] = {}
    for j in range(1, pose.num_jump() + 1):
        edge = pose.fold_tree().jump_edge(j)
        child_res = edge.stop() if edge.start() == virtual_root else edge.start()
        jump_map[j] = child_res
    return jump_map

def select_jumps(
    pose: Pose,
    virtual_root: int,
    target_residues: Iterable[int],
) -> set[int]:
    """Return all jump IDs whose child residue belongs to target_residues."""
    targets = set(target_residues)
    return {
        j
        for j, child_res in get_jump_map(pose, virtual_root).items()
        if child_res in targets
    }

def get_secondary_structure(pose: Pose) -> str:
    """Assign DSSP secondary structure and return per-residue string."""
    try:
        dssp = DsspMover()
        dssp.apply(pose)
    except RuntimeError:
        pass
    return pose.secstruct()

def get_pocket_residues(
    pose: Pose,
    distance_cutoff: float = POCKET_RESIDUE_DISTANCE_CUTOFF,
    extra_target_indices: Iterable[int] | None = None,
) -> set[int]:
    """Find standard residues within distance_cutoff of ligand, metal, or chromophore."""
    pose.update_residue_neighbors()
    extra_targets = set(extra_target_indices or ())
    pocket_residues: set[int] = set()
    ligand_metal_indices: list[int] = []
    standard_indices: list[int] = []

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue():
            continue
        if i in extra_targets or is_ligand(res) or is_metal(res) or is_chromophore(res):
            ligand_metal_indices.append(i)
        elif not is_water(res):
            standard_indices.append(i)

    for lig_idx in ligand_metal_indices:
        lig_res = pose.residue(lig_idx)
        for std_idx in standard_indices:
            if std_idx in pocket_residues:
                continue

            std_res = pose.residue(std_idx)
            nbr_dist = lig_res.nbr_atom_xyz().distance(std_res.nbr_atom_xyz())
            if (
                nbr_dist
                > lig_res.nbr_radius() + std_res.nbr_radius() + distance_cutoff + 2.0
            ):
                continue

            is_close = False
            for a_lig in range(1, lig_res.nheavyatoms() + 1):
                xyz_lig = lig_res.xyz(a_lig)
                for a_std in range(1, std_res.nheavyatoms() + 1):
                    if (xyz_lig - std_res.xyz(a_std)).norm() <= distance_cutoff:
                        is_close = True
                        break
                if is_close:
                    break

            if is_close:
                pocket_residues.add(std_idx)

    return pocket_residues

def get_coordinating_residues(
    pose: Pose,
    distance_cutoff: float = METAL_COORDINATION_CUTOFF,
    donor_elements: tuple[str, ...] = METAL_DONOR_ELEMENTS,
) -> set[int]:
    """Find residue indices that donate coordination bonds to metals."""
    donor_set = {el.upper() for el in donor_elements}
    coordinating_residues: set[int] = set()

    metal_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue() and is_metal(pose.residue(i))
    ]

    for m_idx in metal_indices:
        m_res = pose.residue(m_idx)
        m_xyz = m_res.xyz(1)

        for r_idx in range(1, pose.total_residue() + 1):
            if r_idx == m_idx or pose.residue(r_idx).is_virtual_residue():
                continue

            res = pose.residue(r_idx)
            if m_xyz.distance(res.nbr_atom_xyz()) > (res.nbr_radius() + distance_cutoff + 2.0):
                continue

            for atom_idx in range(1, res.nheavyatoms() + 1):
                if res.atom_type(atom_idx).element().upper() in donor_set:
                    if (res.xyz(atom_idx) - m_xyz).norm() <= distance_cutoff:
                        coordinating_residues.add(r_idx)
                        break

    return coordinating_residues

def create_base_scorefunctions() -> tuple[ScoreFunction, ScoreFunction]:
    """Create fresh base torsion (ref2015) and Cartesian (ref2015_cart) score functions."""
    return (
        ScoreFunctionFactory.create_score_function("ref2015"),
        ScoreFunctionFactory.create_score_function("ref2015_cart"),
    )

def reset_score_weights(
    base_sfxn: ScoreFunction,
    is_cartesian: bool = False,
    weight_overrides: dict[str, float] | None = None,
) -> ScoreFunction:
    """Clone base score function, apply custom/constraint weights, and apply optional overrides."""
    scorefxn = base_sfxn.clone()
    scorefxn.set_weight(score_type_from_name("dna_bb_torsion"), DNA_BB_TORSION)
    scorefxn.set_weight(score_type_from_name("rna_torsion"), RNA_TORSION)
    scorefxn.set_weight(score_type_from_name("fa_stack"), FA_STACK)

    if is_cartesian:
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded, 1.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_length, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_angle, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_ring, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_torsion, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_improper, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_proper, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.pro_close, 0.0)
        scorefxn.set_weight(score_type_from_name("dna_sugar_close"), 0.0)
        scorefxn.set_weight(score_type_from_name("rna_sugar_close"), 0.0)
    else:
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.pro_close, 1.25)
        scorefxn.set_weight(score_type_from_name("dna_sugar_close"), DNA_SUGAR_CLOSE)
        scorefxn.set_weight(score_type_from_name("rna_sugar_close"), RNA_SUGAR_CLOSE)

    scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, DIHEDRAL)
    scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, ATOM_PAIR)
    scorefxn.set_weight(rosetta.core.scoring.coordinate_constraint, COORDINATE)
    scorefxn.set_weight(rosetta.core.scoring.angle_constraint, ANGLE)

    if weight_overrides:
        for term_name, weight in weight_overrides.items():
            scorefxn.set_weight(score_type_from_name(term_name), float(weight))

    return scorefxn

def sinusoidal_ramp(start: float, end: float, n_steps: int) -> list[float]:
    """Generate sinusoidal ramp values from start to end."""
    if n_steps < 2:
        return [end] * max(n_steps, 0)
    return [
        start + (end - start) * 0.5 * (1 - np.cos(np.pi * i / (n_steps - 1)))
        for i in range(n_steps)
    ]

def build_movemap(
    *,
    base_movemap: MoveMap | None = None,
    default_bb: bool = False,
    default_chi: bool = False,
    default_jump: bool = False,
    bb_residues: Iterable[int] | None = None,
    fixed_bb_residues: Iterable[int] | None = None,
    chi_residues: Iterable[int] | None = None,
    fixed_chi_residues: Iterable[int] | None = None,
    mobile_jumps: Iterable[int] | None = None,
    fixed_jumps: Iterable[int] | None = None,
    fixed_all_residues: Iterable[int] | None = None,
) -> MoveMap:
    """
    Policy-free MoveMap builder.
    Starts from global defaults or clones `base_movemap`, then applies explicit
    protocol-defined mobile/fixed residue and jump overrides.
    """
    if base_movemap is not None:
        mm = base_movemap.clone()
    else:
        mm = MoveMap()
        mm.set_bb(default_bb)
        mm.set_chi(default_chi)
        mm.set_jump(default_jump)

    for r in bb_residues or ():
        mm.set_bb(int(r), True)
    for r in fixed_bb_residues or ():
        mm.set_bb(int(r), False)

    for r in chi_residues or ():
        mm.set_chi(int(r), True)
    for r in fixed_chi_residues or ():
        mm.set_chi(int(r), False)

    for j in mobile_jumps or ():
        mm.set_jump(int(j), True)
    for j in fixed_jumps or ():
        mm.set_jump(int(j), False)

    for r in fixed_all_residues or ():
        ri = int(r)
        mm.set_bb(ri, False)
        mm.set_chi(ri, False)
        mm.set_nu(ri, False)
        mm.set_branches(ri, False)

    return mm

def build_packer_task(
    pose: Pose,
    *,
    repack_residues: Iterable[int] | None = None,
    fixed_residues: Iterable[int] | None = None,
    restrict_to_repacking: bool = True,
    include_current: bool = True,
    init_from_commandline: bool = True,
    extra_operations: Iterable | None = None,
) -> PackerTask:
    """
    Policy-free PackerTask builder.
      - If `repack_residues` is provided, only those residues remain eligible to pack.
      - Any index in `fixed_residues` always gets `prevent_repacking()`.
      - Optional `extra_operations` attaches custom TaskOperations (e.g., design).
    """
    tf = TaskFactory()
    if init_from_commandline:
        tf.push_back(InitializeFromCommandline())
    if restrict_to_repacking:
        tf.push_back(RestrictToRepacking())
    if include_current:
        tf.push_back(IncludeCurrent())
    for op in extra_operations or ():
        tf.push_back(op)

    packer_task = tf.create_task_and_apply_taskoperations(pose)

    repack_set = set(repack_residues) if repack_residues is not None else None
    fixed_set = set(fixed_residues) if fixed_residues is not None else set()

    for i in range(1, pose.total_residue() + 1):
        if i in fixed_set or (repack_set is not None and i not in repack_set):
            packer_task.nonconst_residue_task(i).prevent_repacking()

    return packer_task

def run_repacking(
    pose: Pose,
    scorefxn: ScoreFunction,
    packer_task: PackerTask,
) -> None:
    """Apply PackRotamersMover and refresh pose neighbor graph."""
    pack_mover = PackRotamersMover(scorefxn, packer_task)
    pack_mover.apply(pose)
    pose.update_residue_neighbors()

def run_minimization(
    pose: Pose,
    movemap: MoveMap,
    scorefxn: ScoreFunction,
    *,
    cartesian: bool = False,
    min_type: str | None = None,
    tolerance: float = 0.0,
    max_iter: int = 50,
) -> None:
    """Run torsion or Cartesian MinMover and refresh pose neighbor graph."""
    if min_type is None:
        min_type = "lbfgs_armijo_nonmonotone" if cartesian else "dfpmin_armijo_nonmonotone"

    min_mover = MinMover()
    min_mover.movemap(movemap)
    min_mover.score_function(scorefxn)
    min_mover.min_type(min_type)
    min_mover.tolerance(tolerance)
    min_mover.cartesian(cartesian)
    min_mover.max_iter(max_iter)
    min_mover.apply(pose)
    pose.update_residue_neighbors()

def make_dry_pose(pose: Pose) -> Pose:
    """Return a cloned pose with all water residues removed in fast contiguous ranges."""
    dry_pose = pose.clone()
    dry_pose.remove_constraints()
    
    water_indices = [
        i for i in range(1, dry_pose.total_residue() + 1)
        if is_water(dry_pose.residue(i))
    ]
    if water_indices:
        sorted_idx = sorted(water_indices, reverse=True)
        hi = lo = sorted_idx[0]
        for idx in sorted_idx[1:]:
            if idx == lo - 1:
                lo = idx
            else:
                dry_pose.conformation().delete_residue_range_slow(lo, hi)
                hi = lo = idx
        dry_pose.conformation().delete_residue_range_slow(lo, hi)
        
    return dry_pose

def score_pose_dry(
    pose: Pose,
    scorefxn_name: str = "ref2015_cart",
) -> tuple[float, Pose, ScoreFunction]:
    """Score a water-stripped clone with zero side effects on the input pose."""
    scorefxn_clean = ScoreFunctionFactory.create_score_function(scorefxn_name)
    dry_pose = make_dry_pose(pose)
    dry_pose.remove_constraints()
    dry_pose.energies().clear()
    score_clean = scorefxn_clean(dry_pose)
    return score_clean, dry_pose, scorefxn_clean

def print_rmsd_report(ref_pose: Pose, current_pose: Pose) -> None:
    """Calculate and display an accurate RMSD breakdown across all molecular classes."""
    prot_heavy_d2: list[float] = []
    chrom_heavy_d2: list[float] = []
    nuc_heavy_d2: list[float] = []
    lig_heavy_d2: list[float] = []
    metal_dists: list[float] = []
    all_heavy_d2: list[float] = []

    for i in range(1, current_pose.total_residue() + 1):
        res = current_pose.residue(i)
        if res.is_virtual_residue() or is_water(res):
            continue
        ref_res = ref_pose.residue(i)

        if is_metal(res):
            d = (res.xyz(1) - ref_res.xyz(1)).norm()
            metal_dists.append(d)
            all_heavy_d2.append(d * d)
        elif is_chromophore(res):
            for a in range(1, res.nheavyatoms() + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                chrom_heavy_d2.append(d2)
                all_heavy_d2.append(d2)
        elif is_ligand(res):
            for a in range(1, res.nheavyatoms() + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                lig_heavy_d2.append(d2)
                all_heavy_d2.append(d2)
        elif res.is_DNA() or res.is_RNA():
            for a in range(1, res.nheavyatoms() + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                nuc_heavy_d2.append(d2)
                all_heavy_d2.append(d2)
        elif res.is_protein():
            for a in range(1, res.nheavyatoms() + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                prot_heavy_d2.append(d2)
                all_heavy_d2.append(d2)

    print("r.m.s.d. to input (Å):")
    print("")
    if prot_heavy_d2:
        try:
            ca_aligned = rosetta.core.scoring.CA_rmsd(ref_pose, current_pose)
        except RuntimeError:
            ca_d2 = [
                (current_pose.residue(i).xyz("CA") - ref_pose.residue(i).xyz("CA")).norm_squared()
                for i in range(1, current_pose.total_residue() + 1)
                if current_pose.residue(i).is_protein()
                and not is_chromophore(current_pose.residue(i))
                and current_pose.residue(i).has("CA")
            ]
            ca_aligned = math.sqrt(sum(ca_d2) / len(ca_d2)) if ca_d2 else 0.0
        prot_heavy_rms = math.sqrt(sum(prot_heavy_d2) / len(prot_heavy_d2))
        print(f"• Protein Cα (aligned)   =     {ca_aligned:6.3f}")
        print(f"• Protein heavy (drift)  =     {prot_heavy_rms:6.3f}")
    if chrom_heavy_d2:
        chrom_rms = math.sqrt(sum(chrom_heavy_d2) / len(chrom_heavy_d2))
        print(f"• Chromophore (drift)    =     {chrom_rms:6.3f}")
    if nuc_heavy_d2:
        nuc_rms = math.sqrt(sum(nuc_heavy_d2) / len(nuc_heavy_d2))
        print(f"• Nucleic heavy (drift)  =     {nuc_rms:6.3f}")
    if lig_heavy_d2:
        lig_rms = math.sqrt(sum(lig_heavy_d2) / len(lig_heavy_d2))
        print(f"• Ligand heavy (drift)   =     {lig_rms:6.3f}")
    if metal_dists:
        metal_max = max(metal_dists)
        print(f"• Metal ion max drift    =     {metal_max:6.3f}")
    if all_heavy_d2:
        total_rms = math.sqrt(sum(all_heavy_d2) / len(all_heavy_d2))
        print(f"• Overall complex heavy  =     {total_rms:6.3f}")

def score_and_report_dry(
    pose: Pose,
    initial: Pose,
    terms=None,
    leading_blank: bool = False,
    scorefxn_name: str = "ref2015_cart",
    verbose: bool = True,
):
    """Score a water-stripped clone, optionally print weighted decomposition + RMSD, and return (score, terms)."""
    score_clean, pose_for_scoring, scorefxn_clean = score_pose_dry(
        pose, scorefxn_name=scorefxn_name
    )

    if terms is None:
        terms = scorefxn_clean.get_nonzero_weighted_scoretypes()

    if verbose:
        if leading_blank:
            print("")
        print("Score decomposition (weighted REU):")
        print("")
        for term in terms:
            weight = scorefxn_clean.get_weight(term)
            raw_val = pose_for_scoring.energies().total_energies()[term]
            weighted_val = weight * raw_val
            term_name = str(term).replace("ScoreType.", "")
            print(f"• {term_name:<22} = {weighted_val:10.3f}")
        print("")
        print(f"Total score (weighted REU) = {score_clean:.3f}")
        print("")
        print_rmsd_report(initial, pose)
        print("")

    return score_clean, terms

def strip_virtual_root(pose: Pose) -> Pose:
    """Remove trailing virtual root residue from pose in place if present."""
    if (
        pose.total_residue() > 0
        and pose.residue(pose.total_residue()).type().is_virtual_residue()
    ):
        pose.delete_residue_slow(pose.total_residue())
    return pose

def dump_final_pose(
    pose: Pose,
    output_pdb_path: str,
    verbose: bool = True,
    start_time: float | None = None,
) -> str:
    """Strip virtual root, write PDB to disk, and optionally log output path and elapsed time."""
    out_pose = strip_virtual_root(pose.clone())
    out_pose.dump_pdb(output_pdb_path)
    if verbose:
        print(f"Dumped final pose to {output_pdb_path}")
        if start_time is not None:
            total_elapsed = format_elapsed(time.perf_counter() - start_time)
            print("")
            print(f"(Total elapsed time: {total_elapsed})")
        print("")
    return output_pdb_path