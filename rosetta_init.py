from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import tempfile
from typing import Iterable

import pyrosetta
from pyrosetta import PyMOLMover, init, pose_from_pdb
from pyrosetta.rosetta.core.chemical import (
    ResidueProperties,
    ResidueTypeFinder,
    VariantType,
)
from pyrosetta.rosetta.utility import vector1_core_chemical_VariantType
from pyrosetta.rosetta.core.conformation import ResidueFactory
from pyrosetta.rosetta.core.id import AtomID
from pyrosetta.rosetta.core.kinematics import FoldTree
from pyrosetta.rosetta.core.pose import (
    Pose,
    addVirtualResAsRoot,
    remove_variant_type_from_pose_residue,
)
from pyrosetta.rosetta.core.scoring import ScoreFunction

from rosetta_constants import (
    METAL_COORDINATION_CUTOFF,
    METAL_DEPROTONATE_RESIDUES,
    METAL_DONOR_ELEMENTS,
    METAL_UNPROTONATE_RESIDUES,
    POCKET_RESIDUE_DISTANCE_CUTOFF,
    WATER_HBOND_CUTOFF,
    WATER_METAL_CUTOFF,
    WATER_MIN_POLAR_RESIDUES,
    WATER_POLAR_ELEMENTS,
)
from rosetta_utilities import (
    create_base_scorefunctions,
    get_coordinating_residues,
    get_pocket_residues,
    is_chromophore,
    is_ligand,
    is_metal,
    is_ptm,
    is_water,
    windows_to_wsl_path,
)

PYROSETTA_MUTE_CHANNELS = (
    "core.scoring.etable",
    "core.scoring.P_AA",
    "core.scoring.elec.util",
    "core.pack.dunbrack.RotamerLibrary",
    "basic.io.database",
    "core.chemical.GlobalResidueTypeSet",
    "core.import_pose.import_pose",
    "core.io.pdb.file_data",
    "core.io.pose_from_sfr.PoseFromSFRBuilder",
    "core.io.pose_from_sfr.chirality_resolution",
    "core.energy_methods.CartesianBondedEnergy",
    "protocols.DsspMover",
    "core.kinematics.FoldTree",
    "core.optimization.Minimizer",
    "core.scoring.ramachandran",
    "core.pack.task",
    "core.pack.pack_rotamers",
    "core.pack.interaction_graph.interaction_graph_factory",
)

@dataclass
class PreparedPose:
    """Container holding a fully prepared PyRosetta pose and its structural metadata."""

    pose: Pose
    initial: Pose
    input_pdb_path: str
    extra_params: list[str]
    anchor_atom_id: AtomID
    virtual_root: int
    chain_starts: list[int]
    chain_ends: list[int]
    chain_ids: list[str]
    coordinating_res_indices: set[int]
    pocket_res_indices: set[int]
    chromophore_res_indices: set[int] = field(default_factory=set)
    base_scorefxn_torsion: ScoreFunction | None = None
    base_scorefxn_cartesian: ScoreFunction | None = None
    pmm: PyMOLMover | None = None

    def clone(self) -> "PreparedPose":
        """Return an independent copy suitable for branching (e.g., bound/unbound or WT/mutant)."""
        return PreparedPose(
            pose=self.pose.clone(),
            initial=self.initial.clone(),
            input_pdb_path=self.input_pdb_path,
            extra_params=list(self.extra_params),
            anchor_atom_id=AtomID(self.anchor_atom_id.atomno(), self.anchor_atom_id.rsd()),
            virtual_root=self.virtual_root,
            chain_starts=list(self.chain_starts),
            chain_ends=list(self.chain_ends),
            chain_ids=list(self.chain_ids),
            coordinating_res_indices=set(self.coordinating_res_indices),
            pocket_res_indices=set(self.pocket_res_indices),
            chromophore_res_indices=set(self.chromophore_res_indices),
            base_scorefxn_torsion=(
                self.base_scorefxn_torsion.clone()
                if self.base_scorefxn_torsion is not None
                else None
            ),
            base_scorefxn_cartesian=(
                self.base_scorefxn_cartesian.clone()
                if self.base_scorefxn_cartesian is not None
                else None
            ),
            pmm=self.pmm,
        )

    def refresh_metadata(
        self,
        pocket_cutoff: float = POCKET_RESIDUE_DISTANCE_CUTOFF,
        metal_cutoff: float = METAL_COORDINATION_CUTOFF,
        update_initial: bool = False,
    ) -> "PreparedPose":
        """Recompute chain boundaries, coordinating residues, and pocket indices after pose edits."""
        if (
            self.pose.total_residue() > 0
            and self.pose.residue(self.pose.total_residue()).is_virtual_residue()
        ):
            self.virtual_root = self.pose.total_residue()
            self.anchor_atom_id = AtomID(1, self.virtual_root)
        n_chains = self.pose.num_chains()
        self.chain_starts = [self.pose.chain_begin(i + 1) for i in range(n_chains)]
        self.chain_ends = [self.pose.chain_end(i + 1) for i in range(n_chains)]
        pdb_info = self.pose.pdb_info()
        self.chain_ids = [
            pdb_info.chain(self.pose.chain_begin(i)) if pdb_info is not None else str(i)
            for i in range(1, n_chains + 1)
        ]
        if update_initial:
            self.initial = self.pose.clone()
        self.chromophore_res_indices = {
            i
            for i in range(1, self.pose.total_residue() + 1)
            if is_chromophore(self.pose.residue(i))
            or i in self.chromophore_res_indices
        }
        self.coordinating_res_indices = get_coordinating_residues(
            self.pose, distance_cutoff=metal_cutoff
        )
        self.pocket_res_indices = get_pocket_residues(
            self.pose,
            distance_cutoff=pocket_cutoff,
            extra_target_indices=self.chromophore_res_indices,
        )
        return self

def discover_rosetta_params(input_pdb_paths: str | Iterable[str]) -> list[str]:
    """Read REMARK   3 ROSETTA_PARAMS entries from one or more input PDBs and resolve existing paths."""
    paths = [input_pdb_paths] if isinstance(input_pdb_paths, str) else list(input_pdb_paths)
    extra_params: list[str] = []

    for raw_path in paths:
        pdb_path = windows_to_wsl_path(raw_path)
        if not os.path.exists(pdb_path):
            continue
        pdb_dir = os.path.dirname(os.path.abspath(pdb_path))
        with open(pdb_path, "r") as f:
            for line in f:
                if line.startswith("REMARK   3 ROSETTA_PARAMS"):
                    pname = windows_to_wsl_path(line.split("ROSETTA_PARAMS", 1)[1].strip())
                    ppath = pname if os.path.isabs(pname) else os.path.join(pdb_dir, pname)
                    if os.path.exists(ppath) and ppath not in extra_params:
                        extra_params.append(ppath)

    return extra_params

def discover_fixed_chromophore_remarks(input_pdb_path: str) -> set[tuple[str, str, str]]:
    """Read REMARK   3 FIXED_CHROMOPHORE <chain>:<resnum> <resname> entries written by process_pdb."""
    tags: set[tuple[str, str, str]] = set()
    pdb_path = windows_to_wsl_path(input_pdb_path)
    if not os.path.exists(pdb_path):
        return tags
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("REMARK   3 FIXED_CHROMOPHORE"):
                parts = line.split("FIXED_CHROMOPHORE", 1)[1].strip().split()
                if len(parts) >= 2 and ":" in parts[0]:
                    cid, rid = parts[0].split(":", 1)
                    tags.add((cid.strip(), rid.strip(), parts[1].strip().upper()))
    return tags


def _find_builtin_fa_standard_names(target_names: set[str]) -> set[str]:
    """Check whether any requested .params NAME already exists in Rosetta's fa_standard database."""
    if not target_names:
        return set()
    found: set[str] = set()
    db_candidates = [
        os.path.join(os.path.dirname(pyrosetta.__file__), "database"),
        os.environ.get("PYROSETTA_DATABASE", ""),
    ]
    rts_dir = None
    for db_root in db_candidates:
        if not db_root:
            continue
        cand = os.path.join(db_root, "chemical", "residue_type_sets", "fa_standard")
        if os.path.isfile(os.path.join(cand, "residue_types.txt")):
            rts_dir = cand
            break

    if rts_dir is None:
        return target_names & {"CRO"}

    with open(os.path.join(rts_dir, "residue_types.txt"), "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            rel = raw.split("#", 1)[0].strip()
            if not rel or not rel.endswith(".params"):
                continue
            pfile = os.path.join(rts_dir, rel)
            if not os.path.isfile(pfile):
                continue
            with open(pfile, "r", encoding="utf-8", errors="replace") as pf:
                for pline in pf:
                    toks = pline.split("#", 1)[0].strip().split()
                    if len(toks) >= 2 and toks[0].upper() == "NAME":
                        if toks[1].upper() in target_names:
                            found.add(toks[1].upper())
                        break
    return found


def _resolve_colliding_params(extra_params: list[str]) -> list[str]:
    """
    If an auto-loaded .params file shares NAME with a built-in Rosetta fa_standard ResidueType
    (e.g. CRO), emit a temp copy with NAME <NAME>_EXT while preserving IO_STRING so
    pyrosetta.init() never crashes with a duplicate ResidueType name error.
    """
    if not extra_params:
        return []

    parsed_names: list[str | None] = []
    for ppath in extra_params:
        pname = None
        if os.path.isfile(ppath):
            with open(ppath, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    toks = line.split("#", 1)[0].strip().split()
                    if len(toks) >= 2 and toks[0].upper() == "NAME":
                        pname = toks[1].upper()
                        break
        parsed_names.append(pname)

    builtin_collisions = _find_builtin_fa_standard_names({n for n in parsed_names if n})
    seen_names: set[str] = set()
    resolved: list[str] = []

    for ppath, pname in zip(extra_params, parsed_names):
        if pname is not None and (pname in builtin_collisions or pname in seen_names):
            new_name = f"{pname}_EXT"
            suffix = 2
            while new_name in seen_names or new_name in builtin_collisions:
                new_name = f"{pname}_EXT{suffix}"
                suffix += 1
            seen_names.add(new_name)

            with open(ppath, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            out_lines = []
            replaced = False
            for line in raw_text.splitlines(keepends=True):
                toks = line.split("#", 1)[0].strip().split()
                if not replaced and len(toks) >= 2 and toks[0].upper() == "NAME":
                    out_lines.append(f"NAME {new_name}\n")
                    replaced = True
                else:
                    out_lines.append(line)

            digest = hashlib.md5(os.path.abspath(ppath).encode("utf-8")).hexdigest()[:8]
            tmp_path = os.path.join(
                tempfile.gettempdir(), f"pyrosetta_{digest}_{new_name}.params"
            )
            with open(tmp_path, "w", encoding="utf-8") as tf:
                tf.writelines(out_lines)
            resolved.append(tmp_path)
        else:
            if pname is not None:
                seen_names.add(pname)
            resolved.append(ppath)

    return resolved

def init_pyrosetta(
    extra_params: list[str] | None = None,
    *,
    threads: int = 1,
    seed: int | None = None,
    extra_flags: str = "",
    verbose: bool = True,
) -> None:
    """Initialize PyRosetta with multithreading, water retention, rotamer flags, and muted channels."""
    extra_params = _resolve_colliding_params(extra_params or [])
    extra_res_flag = (
        "-extra_res_fa " + " ".join(f'"{p}"' for p in extra_params) + " "
        if extra_params
        else ""
    )

    tail_parts: list[str] = []
    if seed is not None:
        tail_parts.append(f"-run:constant_seed -run:jran {int(seed)}")
    if extra_flags.strip():
        tail_parts.append(extra_flags.strip())
    extra_tail = (" " + " ".join(tail_parts)) if tail_parts else ""

    if verbose:
        print("")
        print("Initializing PyRosetta...")
        if extra_params:
            print("")
            print(f"Auto-loading Rosetta params: {', '.join(extra_params)}")
        print("")

    mute_flags = " ".join(PYROSETTA_MUTE_CHANNELS)
    init(
        f"-multithreading:total_threads {threads} -ignore_waters false {extra_res_flag}"
        "-ex1 -extrachi_cutoff 18 "
        "-use_input_sc -detect_disulf -no_optH true "
        f"-mute {mute_flags}{extra_tail}"
    )

    if verbose:
        print("")
        print("PyRosetta initialized.")

def init_pymol_mover(keep_history: bool = True, verbose: bool = True) -> PyMOLMover:
    """Create and configure a PyMOLMover."""
    pmm = PyMOLMover()
    pmm.keep_history(keep_history)
    if verbose:
        print("")
        print("PyMOL Mover initialized.")
    return pmm

def load_pose(input_pdb_path: str, verbose: bool = True) -> Pose:
    """Load a pose from PDB and remove any trailing virtual root residue."""
    pose = pose_from_pdb(input_pdb_path)
    if (
        pose.total_residue() > 0
        and pose.residue(pose.total_residue()).type().is_virtual_residue()
    ):
        pose.delete_residue_slow(pose.total_residue())

    if verbose:
        print("")
        print(f"Input PDB: {input_pdb_path}")
    return pose

def strip_non_interacting_waters(
    pose: Pose,
    hbond_cutoff: float = WATER_HBOND_CUTOFF,
    metal_cutoff: float = WATER_METAL_CUTOFF,
    min_polar_residues: int = WATER_MIN_POLAR_RESIDUES,
    polar_only: bool = True,
    polar_elements: tuple[str, ...] = WATER_POLAR_ELEMENTS,
    verbose: bool = True,
) -> Pose:
    """
    Retain structural waters that directly stabilize the complex:
      1. Waters coordinating any metal ion (<= metal_cutoff).
      2. Bridging/buried waters forming contacts (<= hbond_cutoff) with at least
         `min_polar_residues` distinct non-water residues (protein, DNA/RNA, or ligands).
    Singly-bound surface waters and isolated bulk waters are stripped.
    """
    pose.update_residue_neighbors()
    polar_set = {el.upper() for el in polar_elements}

    metal_xyz = []
    target_res_atoms = []
    water_indices: list[int] = []

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue():
            continue

        if is_water(res):
            water_indices.append(i)
        elif is_metal(res):
            metal_xyz.append(res.xyz(1))
        else:
            res_atoms = []
            for a in range(1, res.nheavyatoms() + 1):
                element = res.atom_type(a).element().upper()
                if not polar_only or element in polar_set:
                    res_atoms.append(res.xyz(a))
            if res_atoms:
                target_res_atoms.append(res_atoms)

    if not water_indices:
        return pose

    waters_to_delete: list[int] = []

    for wat_idx in water_indices:
        wat_res = pose.residue(wat_idx)

        wat_o_xyz = None
        for a in ("O", "OW", "V"):
            if wat_res.has(a):
                wat_o_xyz = wat_res.xyz(a)
                break
        if wat_o_xyz is None:
            wat_o_xyz = wat_res.xyz(1)

        is_interacting = False

        # 1. Always keep metal-coordinating waters
        if metal_xyz:
            for m_pos in metal_xyz:
                if (wat_o_xyz - m_pos).norm() <= metal_cutoff:
                    is_interacting = True
                    break

        # 2. Keep waters contacting at least `min_polar_residues` distinct residues
        if not is_interacting and target_res_atoms:
            contacted_residues = 0
            for res_atoms in target_res_atoms:
                for t_pos in res_atoms:
                    if (wat_o_xyz - t_pos).norm() <= hbond_cutoff:
                        contacted_residues += 1
                        break
                if contacted_residues >= min_polar_residues:
                    is_interacting = True
                    break

        if not is_interacting:
            waters_to_delete.append(wat_idx)

    if waters_to_delete:
        sorted_idx = sorted(waters_to_delete, reverse=True)
        hi = lo = sorted_idx[0]
        for idx in sorted_idx[1:]:
            if idx == lo - 1:
                lo = idx
            else:
                pose.conformation().delete_residue_range_slow(lo, hi)
                hi = lo = idx
        pose.conformation().delete_residue_range_slow(lo, hi)

    kept = len(water_indices) - len(waters_to_delete)
    if verbose:
        print("")
        print(
            f"Kept {kept} structural waters, "
            f"removed {len(waters_to_delete)} surface/bulk waters."
        )
    return pose

def build_fold_tree(pose: Pose, virtual_root: int, verbose: bool = True) -> FoldTree:
    """Build and attach a star FoldTree rooted at virtual_root for polymers, ligands, metals, and waters."""
    orig_ft = pose.fold_tree()
    chem_edges = list(orig_ft.get_chemical_edges())
    chem_targets = {edge.stop() for edge in chem_edges}

    ft = FoldTree()
    jump_id = 0

    def _flush_segment(start: int, end: int) -> None:
        nonlocal jump_id
        if start not in chem_targets:
            jump_id += 1
            ft.add_edge(virtual_root, start, jump_id)
        if end > start:
            ft.add_edge(start, end, -1)

    for c in range(1, pose.num_chains() + 1):
        b = pose.chain_begin(c)
        e = pose.chain_end(c)
        if b >= virtual_root:
            continue

        seg_start = None
        for r in range(b, e + 1):
            if r >= virtual_root:
                continue

            res = pose.residue(r)
            is_poly = (
                res.is_polymer()
                and not is_water(res)
                and not is_metal(res)
                and not is_ligand(res)
            )

            if is_poly:
                if r in chem_targets and seg_start is not None:
                    _flush_segment(seg_start, r - 1)
                    seg_start = None
                if seg_start is None:
                    seg_start = r
                if orig_ft.is_cutpoint(r):
                    _flush_segment(seg_start, r)
                    seg_start = None
            else:
                if seg_start is not None:
                    _flush_segment(seg_start, r - 1)
                    seg_start = None

        if seg_start is not None:
            _flush_segment(seg_start, min(e, virtual_root - 1))

    for r in range(1, virtual_root):
        if r in chem_targets:
            continue
        if is_ligand(pose.residue(r)) or is_metal(pose.residue(r)):
            jump_id += 1
            ft.add_edge(virtual_root, r, jump_id)

    for r in range(1, virtual_root):
        if r in chem_targets:
            continue
        if is_water(pose.residue(r)):
            jump_id += 1
            ft.add_edge(virtual_root, r, jump_id)

    for r in range(1, virtual_root):
        if r in chem_targets:
            continue
        res = pose.residue(r)
        if not (
            res.is_polymer()
            or is_ligand(res)
            or is_metal(res)
            or is_water(res)
        ):
            jump_id += 1
            ft.add_edge(virtual_root, r, jump_id)

    for edge in chem_edges:
        ft.add_edge(edge)

    ft.reorder(virtual_root)

    if not ft.check_fold_tree():
        raise RuntimeError(f"Constructed invalid FoldTree: {ft}")
    pose.fold_tree(ft)

    return ft

def deprotonate_all_coordinating_residues(
    pose: Pose,
    distance_cutoff: float = METAL_COORDINATION_CUTOFF,
    donor_elements: tuple[str, ...] = METAL_DONOR_ELEMENTS,
    unprotonate_residues: tuple[str, ...] = METAL_UNPROTONATE_RESIDUES,
    deprotonate_residues: tuple[str, ...] = METAL_DEPROTONATE_RESIDUES,
    verbose: bool = True,
) -> Pose:
    """
    Safely adjust protonation/tautomer states ONLY for protein residues that
    coordinate a metal via a sidechain donor atom:
      - Removes explicit PROTONATED variants on `unprotonate_residues` (ASP/GLU/HIS).
      - Selects HIS (ND1 unprotonated) vs HIS_D (NE2 unprotonated) for sidechain HIS donors.
      - Applies VariantType.DEPROTONATED only to non-disulfide `deprotonate_residues` (e.g., CYS).
    Backbone carbonyl/amide coordination, waters, ligands, and neutral hydroxyls
    (SER/THR/TYR unless opted in) are left untouched.
    """
    metal_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue() and is_metal(pose.residue(i))
    ]
    if not metal_indices:
        if verbose:
            print("No metal ions detected - skipping coordinating residue deprotonation.")
            print("")
        return pose

    donor_set = {el.upper() for el in donor_elements}
    unprot_set = {r.upper() for r in unprotonate_residues}
    deprot_set = {r.upper() for r in deprotonate_residues}
    eligible_set = unprot_set | deprot_set | {"HIS"}

    res_to_metal_xyz = {}
    for r_idx in range(1, pose.total_residue() + 1):
        res = pose.residue(r_idx)
        if res.is_virtual_residue() or not res.is_protein():
            continue

        name3 = res.name3().strip().upper()
        if name3 not in eligible_set:
            continue

        best_dist = float("inf")
        best_m_xyz = None
        for m_idx in metal_indices:
            m_xyz = pose.residue(m_idx).xyz(1)
            if m_xyz.distance(res.nbr_atom_xyz()) > (res.nbr_radius() + distance_cutoff + 2.0):
                continue

            for a_idx in range(1, res.nheavyatoms() + 1):
                if res.atom_is_backbone(a_idx):
                    continue
                if res.atom_type(a_idx).element().upper() not in donor_set:
                    continue

                d = (res.xyz(a_idx) - m_xyz).norm()
                if d <= distance_cutoff and d < best_dist:
                    best_dist = d
                    best_m_xyz = m_xyz

        if best_m_xyz is not None:
            res_to_metal_xyz[r_idx] = best_m_xyz

    if not res_to_metal_xyz:
        if verbose:
            print("No eligible sidechain-coordinating residues detected.")
            print("")
        return pose

    rts = pose.residue_type_set_for_pose()
    swapped: list[tuple[int, str, str]] = []

    for r_idx in sorted(res_to_metal_xyz):
        res = pose.residue(r_idx)
        res_type = res.type()
        name3 = res.name3().strip().upper()
        old_full_name = res_type.name()

        orig_chis = [res.chi(c) for c in range(1, res.nchi() + 1)]
        did_swap = False

        # 1. Remove explicit PROTONATED variant if present (e.g., protonated ASP/GLU/HIS)
        if name3 in unprot_set and res_type.has_variant_type(VariantType.PROTONATED):
            remove_variant_type_from_pose_residue(pose, VariantType.PROTONATED, r_idx)
            res = pose.residue(r_idx)
            res_type = res.type()
            did_swap = True

        # 2. Select metal-facing HIS tautomer
        if name3 == "HIS":
            m_xyz = res_to_metal_xyz[r_idx]
            if res.has("ND1") and res.has("NE2"):
                d_nd1 = (res.xyz("ND1") - m_xyz).norm()
                d_ne2 = (res.xyz("NE2") - m_xyz).norm()

                want_his_d = d_ne2 < d_nd1
                target_base = "HIS_D" if want_his_d else "HIS"

                if res_type.base_name() != target_base:
                    finder = ResidueTypeFinder(rts)
                    finder.residue_base_name(target_base)
                    variant_enums = vector1_core_chemical_VariantType()
                    for v_name in res_type.properties().get_list_of_variants():
                        v_enum = ResidueProperties.get_variant_from_string(v_name)
                        if v_enum != VariantType.NO_VARIANT:
                            variant_enums.append(v_enum)
                    finder.variants(variant_enums)
                    target_type = finder.get_representative_type()

                    if target_type is not None:
                        new_res = ResidueFactory.create_residue(
                            target_type, res, pose.conformation()
                        )
                        pose.replace_residue(r_idx, new_res, True)
                        did_swap = True

        # 3. Selective sidechain deprotonation (handles both CYZ & DEPROTONATED patches)
        elif name3 in deprot_set:
            if (
                res_type.base_name() == "CYZ"
                or res_type.has_variant_type(VariantType.DEPROTONATED)
                or res_type.has_variant_type(VariantType.DISULFIDE)
                or res_type.is_disulfide_bonded()
            ):
                continue

            existing_variants = {
                v.upper() for v in res_type.properties().get_list_of_variants()
            }

            finder = ResidueTypeFinder(rts)
            finder.name3(name3)
            possible_types = finder.get_all_possible_residue_types(True)

            target_type = None
            for cand in possible_types:
                if (
                    cand.is_disulfide_bonded()
                    or cand.has_variant_type(VariantType.DISULFIDE)
                    or cand.name3().strip().upper() == "CYD"
                ):
                    continue

                cand_variants = {
                    v.upper() for v in cand.properties().get_list_of_variants()
                }
                cand_context = cand_variants - {"DEPROTONATED"}
                if cand_context != existing_variants:
                    continue

                if cand.base_name() == "CYZ" or cand.has_variant_type(VariantType.DEPROTONATED):
                    target_type = cand
                    break

            if target_type is not None:
                new_res = ResidueFactory.create_residue(
                    target_type, res, pose.conformation()
                )
                pose.replace_residue(r_idx, new_res, True)
                did_swap = True
            elif verbose:
                print(
                    f"Warning: no DEPROTONATED/CYZ ResidueType found for residue {r_idx} "
                    f"({old_full_name}); leaving unchanged."
                )

        if did_swap:
            new_res = pose.residue(r_idx)
            for c_idx in range(1, min(len(orig_chis), new_res.nchi()) + 1):
                pose.set_chi(c_idx, r_idx, orig_chis[c_idx - 1])
            swapped.append((r_idx, old_full_name, new_res.name()))

    pose.update_residue_neighbors()
    if verbose:
        colon = ":" if swapped else ""
        print(f"Swapped {len(swapped)} sidechain-coordinating residues to unprotonated states{colon}")
        if swapped:
            print("")
            idx_w = max(len(str(idx)) for idx, _, _ in swapped)
            old_w = max(len(old_n) for _, old_n, _ in swapped)
            for idx, old_n, new_n in swapped:
                print(f"Residue {idx:>{idx_w}}: {old_n:<{old_w}} -> {new_n}")
        print("")
    return pose

def prepare_pose(
    input_pdb: str,
    *,
    init_rosetta: bool = True,
    init_scorefunctions: bool = True,
    threads: int = 1,
    seed: int | None = None,
    extra_flags: str = "",
    use_pymol: bool = True,
    strip_waters: bool = True,
    strip_all_waters: bool = False,
    hbond_cutoff: float = WATER_HBOND_CUTOFF,
    metal_cutoff: float = WATER_METAL_CUTOFF,
    min_polar_residues: int = WATER_MIN_POLAR_RESIDUES,
    polar_only: bool = True,
    deprotonate_coordinating: bool = True,
    pocket_cutoff: float = POCKET_RESIDUE_DISTANCE_CUTOFF,
    verbose: bool = True,
) -> PreparedPose:
    """
    Meta pose-preparation pipeline shared across protocol wrappers:
      1. Resolve path and auto-discover REMARK 3 ROSETTA_PARAMS.
      2. Optionally initialize PyRosetta and PyMOLMover.
      3. Load pose, prune non-interacting waters, attach virtual root, and build star FoldTree.
      4. Adjust metal-coordinating residue protonation/tautomer states.
      5. Snapshot `initial`, detect chains, coordinating residues, and ligand/metal pocket residues.
    """
    input_pdb_path = windows_to_wsl_path(input_pdb)
    extra_params = discover_rosetta_params(input_pdb_path)

    if init_rosetta:
        init_pyrosetta(
            extra_params,
            threads=threads,
            seed=seed,
            extra_flags=extra_flags,
            verbose=verbose,
        )

    pmm = init_pymol_mover(keep_history=True, verbose=verbose) if use_pymol else None
    pose = load_pose(input_pdb_path, verbose=verbose)

    if strip_all_waters:
        wat_indices = [
            i for i in range(1, pose.total_residue() + 1)
            if is_water(pose.residue(i))
        ]
        if wat_indices:
            sorted_idx = sorted(wat_indices, reverse=True)
            hi = lo = sorted_idx[0]
            for idx in sorted_idx[1:]:
                if idx == lo - 1:
                    lo = idx
                else:
                    pose.conformation().delete_residue_range_slow(lo, hi)
                    hi = lo = idx
            pose.conformation().delete_residue_range_slow(lo, hi)
            pose.update_residue_neighbors()
            if verbose:
                print("")
                print(f"Stripped all {len(wat_indices)} waters (--no-waters).")
    elif strip_waters:
        pose = strip_non_interacting_waters(
            pose,
            hbond_cutoff=hbond_cutoff,
            metal_cutoff=metal_cutoff,
            min_polar_residues=min_polar_residues,
            polar_only=polar_only,
            verbose=verbose,
        )

    addVirtualResAsRoot(pose)
    anchor_res = pose.total_residue()
    anchor_atom_id = AtomID(1, anchor_res)

    base_scorefxn_torsion = None
    base_scorefxn_cartesian = None
    if init_scorefunctions:
        base_scorefxn_torsion, base_scorefxn_cartesian = create_base_scorefunctions()

    n_chains = pose.num_chains()
    chain_starts = [pose.chain_begin(i + 1) for i in range(n_chains)]
    chain_ends = [pose.chain_end(i + 1) for i in range(n_chains)]
    virtual_root = pose.total_residue()

    if verbose:
        print("")
        print(f"Chains detected: {n_chains}")
        print("")
        print(f"Virtual root residue: {virtual_root}")
        print("")
        for i in range(n_chains):
            pdb_info = pose.pdb_info()
            chain_id = pdb_info.chain(chain_starts[i]) if pdb_info is not None else str(i + 1)
            print(f"Chain {chain_id}: {chain_starts[i]}-{chain_ends[i]}")

    build_fold_tree(pose, virtual_root, verbose=verbose)
    if verbose:
        print("")
        print("=== INPUT POSE ===")
        print("")

    if deprotonate_coordinating:
        deprotonate_all_coordinating_residues(pose, verbose=verbose)

    initial = pose.clone()

    n_chains = pose.num_chains()
    pdb_info = pose.pdb_info()
    chain_ids = [
        pdb_info.chain(pose.chain_begin(i)) if pdb_info is not None else str(i)
        for i in range(1, n_chains + 1)
    ]
    if verbose:
        print("Detected chain IDs:", chain_ids)
        print("")

    remark_chroms = discover_fixed_chromophore_remarks(input_pdb_path)
    chromophore_res_indices: set[int] = set()
    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue():
            continue
        if is_chromophore(res):
            chromophore_res_indices.add(i)
            continue
        if remark_chroms and pdb_info is not None:
            cid = pdb_info.chain(i).strip()
            rid = f"{pdb_info.number(i)}{pdb_info.icode(i).strip()}"
            if (cid, rid, res.name3().strip().upper()) in remark_chroms:
                chromophore_res_indices.add(i)

    if verbose and chromophore_res_indices:
        labels = []
        for idx in sorted(chromophore_res_indices):
            rname = pose.residue(idx).name3().strip()
            if pdb_info is not None:
                labels.append(f"{idx} ({rname} {pdb_info.chain(idx)}:{pdb_info.number(idx)})")
            else:
                labels.append(f"{idx} ({rname})")
        print(f"Fixed chromophore residue(s): {', '.join(labels)}")
        print("")

    ptm_res_indices = [
        i for i in range(1, pose.total_residue() + 1)
        if is_ptm(pose.residue(i))
    ]
    if verbose and ptm_res_indices:
        ptm_labels = []
        for idx in ptm_res_indices:
            full_name = pose.residue(idx).type().name()
            if pdb_info is not None:
                ptm_labels.append(f"{idx} ({full_name} {pdb_info.chain(idx)}:{pdb_info.number(idx)})")
            else:
                ptm_labels.append(f"{idx} ({full_name})")
        print(f"Relaxable PTM residue(s): {', '.join(ptm_labels)}")
        print("")
        
    coordinating_res_indices = get_coordinating_residues(initial)
    pocket_res_indices = get_pocket_residues(
        pose,
        distance_cutoff=pocket_cutoff,
        extra_target_indices=chromophore_res_indices,
    )

    return PreparedPose(
        pose=pose,
        initial=initial,
        input_pdb_path=input_pdb_path,
        extra_params=extra_params,
        anchor_atom_id=anchor_atom_id,
        virtual_root=virtual_root,
        chain_starts=chain_starts,
        chain_ends=chain_ends,
        chain_ids=chain_ids,
        coordinating_res_indices=coordinating_res_indices,
        pocket_res_indices=pocket_res_indices,
        chromophore_res_indices=chromophore_res_indices,
        base_scorefxn_torsion=base_scorefxn_torsion,
        base_scorefxn_cartesian=base_scorefxn_cartesian,
        pmm=pmm,
    )