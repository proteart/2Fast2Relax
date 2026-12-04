from __future__ import annotations

import argparse
import os
import time
from typing import Iterable

from pyrosetta import rosetta
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import score_type_from_name
from pyrosetta.rosetta.protocols.simple_moves import ShearMover, SmallMover

from rosetta_constants import (
    COORDINATE,
    COORDINATE_CONSTRAINT_SCALE_LIGAND,
    COORDINATE_CONSTRAINT_SCALE_POCKET,
    FA_REP,
    INTERFACE_DISTANCE_CUTOFF,
    SHEAR_MAX_ANGLE_HELIX,
    SHEAR_MAX_ANGLE_LOOP,
    SHEAR_MAX_ANGLE_SHEET,
    SHEAR_MOVE_FRACTION,
    SMALL_MAX_ANGLE_HELIX,
    SMALL_MAX_ANGLE_LOOP,
    SMALL_MAX_ANGLE_SHEET,
    SMALL_MOVE_FRACTION,
    SMALLSHEAR_KT,
)
from rosetta_constraints import (
    add_constraints,
    collect_interface_residues,
)
from rosetta_init import PreparedPose, prepare_pose
from rosetta_utilities import (
    build_movemap,
    build_packer_task,
    create_base_scorefunctions,
    dump_final_pose,
    get_jump_map,
    get_residue_sets,
    get_secondary_structure,
    reset_score_weights,
    run_minimization,
    run_repacking,
    score_and_report_dry,
    select_jumps,
    sinusoidal_ramp,
    windows_to_wsl_path,
)

# Relaxation protocol parameters
CONSTRAINED_MINIMIZER_TOLERANCE = 1e-4
CONSTRAINED_TORSION_MINIMIZER_ITERATIONS = 75
CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS = 50

CONSTRAINED_RELAXATION_CYCLES = 25
FA_REP_RAMP_CYCLES = 21
FA_REP_PLATEAU_CYCLES = 4

__all__ = [
    "define_protocol",
    "run_protocol",
]

def define_protocol(
    prepared: PreparedPose,
    *,
    num_cycles: int = CONSTRAINED_RELAXATION_CYCLES,
    fa_rep_ramp_cycles: int = FA_REP_RAMP_CYCLES,
    fa_rep_plateau_cycles: int = FA_REP_PLATEAU_CYCLES,
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    tolerance: float = CONSTRAINED_MINIMIZER_TOLERANCE,
    scale_pocket: float = COORDINATE_CONSTRAINT_SCALE_POCKET,
    scale_ligand: float = COORDINATE_CONSTRAINT_SCALE_LIGAND,
    reference: str | None = None,
    movemap_torsion: MoveMap | None = None,
    movemap_cartesian: MoveMap | None = None,
    repack_residues: Iterable[int] | None = None,
    fixed_packer_residues: Iterable[int] | None = None,
    smallshear: float = 0.0,
    verbose: bool = True,
) -> Pose:
    """25-cycle constrained relaxation in torsion and Cartesian space."""
    pose = prepared.pose
    initial = prepared.initial

    if (
        prepared.base_scorefxn_torsion is None
        or prepared.base_scorefxn_cartesian is None
    ):
        base_scorefxn_torsion, base_scorefxn_cartesian = create_base_scorefunctions()
    else:
        base_scorefxn_torsion = prepared.base_scorefxn_torsion
        base_scorefxn_cartesian = prepared.base_scorefxn_cartesian

    _, terms = score_and_report_dry(
        pose, initial, terms=None, leading_blank=False, verbose=verbose
    )

    if reference not in (None, "initial", "current"):
        raise ValueError(
            f"Invalid reference={reference!r}; expected None, 'initial', or 'current'."
        )

    initial_coordinate_ramp = sinusoidal_ramp(1.0 * COORDINATE, 0.0 * COORDINATE, num_cycles)
    current_coordinate_ramp = sinusoidal_ramp(0.0 * COORDINATE, 1.0 * COORDINATE, num_cycles)
    
    plateau_len = max(0, min(fa_rep_plateau_cycles, num_cycles))
    ramp_len = min(fa_rep_ramp_cycles, num_cycles - plateau_len)
    plateau_len = num_cycles - ramp_len

    fa_rep_ramp = (
        sinusoidal_ramp(0.05 * FA_REP, FA_REP, ramp_len)
        + [FA_REP] * plateau_len
    )
    smallshear_ramp = (
        sinusoidal_ramp(1.0, 0.0, ramp_len)
        + [0.0] * plateau_len
    )

    # Protocol-level residue and jump definitions
    res_sets = get_residue_sets(pose)
    jump_map = get_jump_map(pose, prepared.virtual_root)

    chromophore_residues = res_sets["chromophore"] | prepared.chromophore_res_indices
    het_residues = res_sets["water"] | res_sets["ligand"] | res_sets["metal"]

    if movemap_torsion is None:
        fixed_torsion_jumps = select_jumps(pose, prepared.virtual_root, chromophore_residues)
        if scale_ligand <= 0:
            fixed_torsion_jumps |= select_jumps(pose, prepared.virtual_root, res_sets["ligand"])
        movemap_torsion = build_movemap(
            default_bb=True,
            default_chi=True,
            default_jump=True,
            fixed_bb_residues=het_residues,
            fixed_chi_residues=res_sets["metal"] | res_sets["water"],
            fixed_jumps=fixed_torsion_jumps,
            fixed_all_residues=chromophore_residues,
        )

    if movemap_cartesian is None:
        cart_het_residues = (
            het_residues if scale_ligand > 0 else (het_residues - res_sets["ligand"])
        ) - chromophore_residues
        cart_het_jumps = {j for j, r in jump_map.items() if r in cart_het_residues}
        cart_het_children = {r for r in jump_map.values() if r in cart_het_residues}
        movemap_cartesian = build_movemap(
            base_movemap=movemap_torsion,
            bb_residues=cart_het_children,
            chi_residues=cart_het_children,
            mobile_jumps=cart_het_jumps,
            fixed_all_residues=chromophore_residues,
        )

    if fixed_packer_residues is None:
        fixed_packer_residues = (
            res_sets["virtual"]
            | res_sets["water"]
            | res_sets["metal"]
            | res_sets["ligand"]
            | chromophore_residues
            | prepared.coordinating_res_indices
        )

    smallshear_mult = float(smallshear)
    if smallshear_mult < 0.0:
        raise ValueError(f"smallshear must be >= 0 (got {smallshear}).")

    smallshear_residues = {
        r
        for r in (
            res_sets["protein"]
            - chromophore_residues
            - prepared.coordinating_res_indices
        )
        if movemap_torsion.get_bb(r)
    }
    movemap_smallshear = (
        build_movemap(
            default_bb=False,
            default_chi=False,
            default_jump=False,
            bb_residues=smallshear_residues,
        )
        if smallshear_mult > 0.0 and smallshear_residues
        else None
    )

    for cycle in range(num_cycles):
        if verbose:
            print(f"=== CONSTRAINED RELAXATION : CYCLE {cycle + 1}/{num_cycles} ===")
            print("")

        get_secondary_structure(pose)
        interface_residues_dict = collect_interface_residues(
            pose,
            prepared.chain_ids,
            cutoff=INTERFACE_DISTANCE_CUTOFF,
        )

        current = pose.clone()

        pose.remove_constraints()
        pose.update_residue_neighbors()

        scorefxn_torsion = reset_score_weights(base_scorefxn_torsion, is_cartesian=False)
        scorefxn_cartesian = reset_score_weights(base_scorefxn_cartesian, is_cartesian=True)

        if reference == "initial":
            alpha = 1.0
        elif reference == "current":
            alpha = 0.0
        else:
            denom = initial_coordinate_ramp[cycle] + current_coordinate_ramp[cycle]
            alpha = initial_coordinate_ramp[cycle] / denom if denom > 0 else 0.0

        add_constraints(
            pose,
            interface_residues_dict,
            anchor_atom_id=prepared.anchor_atom_id,
            add_coordinate=True,
            add_interface=True,
            add_basepair=True,
            add_metal=True,
            initial=initial,
            current=current,
            alpha=alpha,
            pocket_res_indices=prepared.pocket_res_indices,
            coordinating_res_indices=prepared.coordinating_res_indices,
            chromophore_res_indices=chromophore_residues,
            chain_starts=prepared.chain_starts,
            chain_ends=prepared.chain_ends,
            scale_pocket=scale_pocket,
            scale_ligand=scale_ligand,
            verbose=verbose,
        )

        if verbose:
            print("")

        current_fa_rep = fa_rep_ramp[cycle]
        scorefxn_torsion.set_weight(score_type_from_name("fa_rep"), current_fa_rep)
        scorefxn_cartesian.set_weight(score_type_from_name("fa_rep"), current_fa_rep)

        coordinate_ramp = initial_coordinate_ramp[cycle] + current_coordinate_ramp[cycle]
        scorefxn_torsion.set_weight(rosetta.core.scoring.coordinate_constraint, coordinate_ramp)
        scorefxn_cartesian.set_weight(rosetta.core.scoring.coordinate_constraint, coordinate_ramp)

        if movemap_smallshear is not None and smallshear_ramp[cycle] > 0.0:
            ss_scale = smallshear_ramp[cycle] * smallshear_mult
            n_ss = len(smallshear_residues)
            n_shear = max(1, int(round(n_ss * SHEAR_MOVE_FRACTION)))
            n_small = max(1, int(round(n_ss * SMALL_MOVE_FRACTION)))

            shear_mover = ShearMover(movemap_smallshear, SMALLSHEAR_KT, n_shear)
            shear_mover.angle_max("H", SHEAR_MAX_ANGLE_HELIX * ss_scale)
            shear_mover.angle_max("E", SHEAR_MAX_ANGLE_SHEET * ss_scale)
            shear_mover.angle_max("L", SHEAR_MAX_ANGLE_LOOP * ss_scale)
            shear_mover.apply(pose)

            small_mover = SmallMover(movemap_smallshear, SMALLSHEAR_KT, n_small)
            small_mover.angle_max("H", SMALL_MAX_ANGLE_HELIX * ss_scale)
            small_mover.angle_max("E", SMALL_MAX_ANGLE_SHEET * ss_scale)
            small_mover.angle_max("L", SMALL_MAX_ANGLE_LOOP * ss_scale)
            small_mover.apply(pose)

            pose.update_residue_neighbors()
            if verbose:
                print(
                    f"SmallShear ({smallshear_mult:g}x) - applied {n_shear} shear "
                    f"(H={SHEAR_MAX_ANGLE_HELIX * ss_scale:.2f}°, "
                    f"E={SHEAR_MAX_ANGLE_SHEET * ss_scale:.2f}°, "
                    f"L={SHEAR_MAX_ANGLE_LOOP * ss_scale:.2f}°) and "
                    f"{n_small} small "
                    f"(H={SMALL_MAX_ANGLE_HELIX * ss_scale:.2f}°, "
                    f"E={SMALL_MAX_ANGLE_SHEET * ss_scale:.2f}°, "
                    f"L={SMALL_MAX_ANGLE_LOOP * ss_scale:.2f}°) moves"
                )

        packer_task = build_packer_task(
            pose,
            repack_residues=repack_residues,
            fixed_residues=fixed_packer_residues,
        )
        run_repacking(pose, scorefxn_torsion, packer_task)

        run_minimization(
            pose,
            movemap_torsion,
            scorefxn_torsion,
            cartesian=False,
            min_type="dfpmin_armijo_nonmonotone",
            tolerance=tolerance,
            max_iter=torsion_max_iter,
        )

        run_minimization(
            pose,
            movemap_cartesian,
            scorefxn_cartesian,
            cartesian=True,
            min_type="lbfgs_armijo_nonmonotone",
            tolerance=tolerance,
            max_iter=cartesian_max_iter,
        )

        score_and_report_dry(
            pose, initial, terms=terms, leading_blank=True, verbose=verbose
        )

        if prepared.pmm is not None:
            prepared.pmm.apply(pose)

    pose.remove_constraints()
    pose.energies().clear()
    return pose

def run_protocol(
    input_pdb: str,
    output_pdb: str | None = None,
    *,
    prepare_kwargs: dict | None = None,
    protocol_kwargs: dict | None = None,
) -> str:
    """Execute defined protocol."""
    t_start = time.perf_counter()
    prep_kw = dict(prepare_kwargs or {})
    no_waters = bool(prep_kw.pop("no_waters", False))
    prepared = prepare_pose(input_pdb, **prep_kw)
    output_pdb_path = (
        windows_to_wsl_path(output_pdb)
        if output_pdb is not None
        else os.path.splitext(prepared.input_pdb_path)[0] + "_relaxed.pdb"
    )
    if no_waters:
        from rosetta_utilities import is_water

        wat_indices = [
            i for i in range(1, prepared.pose.total_residue() + 1)
            if is_water(prepared.pose.residue(i))
        ]
        if wat_indices:
            sorted_idx = sorted(wat_indices, reverse=True)
            hi = lo = sorted_idx[0]
            for idx in sorted_idx[1:]:
                if idx == lo - 1:
                    lo = idx
                else:
                    prepared.pose.conformation().delete_residue_range_slow(lo, hi)
                    hi = lo = idx
            prepared.pose.conformation().delete_residue_range_slow(lo, hi)
            prepared.pose.update_residue_neighbors()
            prepared.refresh_metadata(update_initial=True)

    define_protocol(prepared, **(protocol_kwargs or {}))
    verbose = (protocol_kwargs or {}).get(
        "verbose", (prepare_kwargs or {}).get("verbose", True)
    )
    return dump_final_pose(
        prepared.pose,
        output_pdb_path,
        verbose=verbose,
        start_time=t_start,
    )

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 2Fast2Relax constrained torsion + Cartesian relaxation in PyRosetta."
    )
    parser.add_argument(
        "input_pdb",
        help="Path to input PDB structure (supports Windows or POSIX/WSL paths)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output PDB path (default: <input>_relaxed.pdb)",
    )

    # PyRosetta runtime & pose preparation
    prep = parser.add_argument_group("PyRosetta & pose preparation")
    prep.add_argument(
        "--threads", type=int, default=4,
        help="Number of PyRosetta threads (default: 4)",
    )
    prep.add_argument(
        "--seed", type=int, default=None,
        help="Constant random seed for reproducible relaxation (default: None)",
    )
    prep.add_argument(
        "--extra-flags", default="",
        help="Additional raw flags passed to pyrosetta.init()",
    )
    prep.add_argument(
        "--no-pymol", action="store_true",
        help="Disable PyMOLMover streaming (recommended for headless/Colab runs)",
    )
    prep.add_argument(
        "--no-waters", action="store_true",
        help="Strip all waters before relaxation instead of keeping structural waters",
    )
    prep.add_argument(
        "--no-deprotonate-metals", action="store_true",
        help="Skip automatic deprotonation/tautomer adjustment of metal-coordinating residues",
    )
    prep.add_argument(
        "--pocket-cutoff", type=float, default=4.0,
        help="Distance cutoff (Å) around ligands/metals/chromophores for pocket detection (default: 4.0)",
    )

    # Relaxation protocol
    proto = parser.add_argument_group("Relaxation protocol")
    proto.add_argument(
        "--cycles", type=int, default=CONSTRAINED_RELAXATION_CYCLES,
        help=f"Total relaxation cycles (default: {CONSTRAINED_RELAXATION_CYCLES})",
    )
    proto.add_argument(
        "--ramp-cycles", type=int, default=FA_REP_RAMP_CYCLES,
        help=f"Cycles spent ramping fa_rep (default: {FA_REP_RAMP_CYCLES})",
    )
    proto.add_argument(
        "--plateau-cycles", type=int, default=FA_REP_PLATEAU_CYCLES,
        help=f"Final cycles at full fa_rep weight (default: {FA_REP_PLATEAU_CYCLES})",
    )
    proto.add_argument(
        "--torsion-iter", type=int, default=CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
        help=f"Max iterations per torsion minimization (default: {CONSTRAINED_TORSION_MINIMIZER_ITERATIONS})",
    )
    proto.add_argument(
        "--cart-iter", type=int, default=CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
        help=f"Max iterations per Cartesian minimization (default: {CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS})",
    )
    proto.add_argument(
        "--tolerance", type=float, default=CONSTRAINED_MINIMIZER_TOLERANCE,
        help=f"Minimizer convergence tolerance (default: {CONSTRAINED_MINIMIZER_TOLERANCE})",
    )
    proto.add_argument(
        "--scale-pocket", type=float, default=COORDINATE_CONSTRAINT_SCALE_POCKET,
        help=f"Coordinate constraint scale for pocket residues (default: {COORDINATE_CONSTRAINT_SCALE_POCKET})",
    )
    proto.add_argument(
        "--scale-ligand", type=float, default=COORDINATE_CONSTRAINT_SCALE_LIGAND,
        help=f"Coordinate constraint scale for ligands; <=0 fixes ligands in place (default: {COORDINATE_CONSTRAINT_SCALE_LIGAND})",
    )
    proto.add_argument(
        "--reference", default=None, choices=["initial", "current"],
        help="Coordinate constraint reference pose: 'initial' (input pose, alpha=1) or 'current' (current pose, alpha=0) (default: sinusoidal ramp)",
    )
    proto.add_argument(
        "--smallshear", nargs="?", const=1.0, default=0.0, type=float, metavar="SCALE",
        help="Apply sinusoidally decaying DSSP-scaled Shear/Small backbone moves during fa_rep ramping; pass optional multiplier (bare flag or 1 = 1x, e.g. --smallshear 0.5 or --smallshear 2; default: 0 = off)",
    )
    proto.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress per-cycle score/RMSD logging",
    )

    args = parser.parse_args()

    prepare_kwargs = {
        "threads": args.threads,
        "seed": args.seed,
        "extra_flags": args.extra_flags,
        "use_pymol": not args.no_pymol,
        "strip_waters": not args.no_waters,
        "deprotonate_coordinating": not args.no_deprotonate_metals,
        "pocket_cutoff": args.pocket_cutoff,
        "verbose": not args.quiet,
        "no_waters": args.no_waters,
    }
    protocol_kwargs = {
        "num_cycles": args.cycles,
        "fa_rep_ramp_cycles": args.ramp_cycles,
        "fa_rep_plateau_cycles": args.plateau_cycles,
        "torsion_max_iter": args.torsion_iter,
        "cartesian_max_iter": args.cart_iter,
        "tolerance": args.tolerance,
        "scale_pocket": args.scale_pocket,
        "scale_ligand": args.scale_ligand,
        "reference": args.reference,
        "smallshear": args.smallshear,
        "verbose": not args.quiet,
    }

    run_protocol(
        input_pdb=args.input_pdb,
        output_pdb=args.output,
        prepare_kwargs=prepare_kwargs,
        protocol_kwargs=protocol_kwargs,
    )

if __name__ == "__main__":
    main()
