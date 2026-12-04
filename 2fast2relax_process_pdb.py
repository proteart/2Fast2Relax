import os
import argparse

from generate_params import (
    fetch_ccd_template_mol,
    generate_rosetta_params,
    parse_rosetta_params,
    register_unknown_ligands,
)
from reformat_pdb import (
    consolidate_and_renumber_waters,
    prepare_cleaned_solute,
    sanitize_raw_pdb,
    standardize_solute_topology,
    windows_to_wsl_path,
)
from solvate_pdb import (
    get_metal_aware_variants,
    select_platform,
    solvate_fixed_pose,
    wrap_waters_minimum_image,
)

__all__ = [
    "sanitize_raw_pdb",
    "prepare_cleaned_solute",
    "standardize_solute_topology",
    "windows_to_wsl_path",
    "consolidate_and_renumber_waters",
    "parse_rosetta_params",
    "generate_rosetta_params",
    "fetch_ccd_template_mol",
    "register_unknown_ligands",
    "select_platform",
    "get_metal_aware_variants",
    "wrap_waters_minimum_image",
    "solvate_fixed_pose",
]

def parse_ligand_smiles(entries: list[str] | None) -> dict[str, str]:
    result = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Invalid --ligand-smiles '{entry}'. Expected format: RESNAME=SMILES")
        resname, smi = entry.split("=", 1)
        result[resname.strip().upper()] = smi.strip()
    return result

def parse_ligand_params(entries: list[str] | None) -> dict[str, str]:
    result = {}
    for entry in entries or []:
        stripped = entry.strip()
        if "=" in stripped and not os.path.exists(windows_to_wsl_path(stripped)):
            resname, path = stripped.split("=", 1)
            result[resname.strip().upper()] = windows_to_wsl_path(path.strip())
        else:
            norm_path = windows_to_wsl_path(stripped)
            pdata = parse_rosetta_params(norm_path)
            result[pdata["name3"]] = norm_path
    return result

def parse_keep_het(entries: list[str] | None) -> set[str]:
    result = set()
    for entry in entries or []:
        for code in entry.split(","):
            if code.strip():
                result.add(code.strip().upper())
    return result

def main():
    parser = argparse.ArgumentParser(
        description="Clean, standardize chains/residues, parameterize ligands, and solvate a PDB/mmCIF pose for PyRosetta."
    )
    parser.add_argument("input_pdb", help="Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz)")
    parser.add_argument("-o", "--output", default=None, help="Output PDB path (default: <input>_processed.pdb)")
    parser.add_argument("--model", type=int, default=1, help="MODEL number to extract from multi-model files (default: 1)")
    parser.add_argument("--renumber", default="per-chain", choices=["per-chain", "continuous", "keep"], help="Residue renumbering mode (default: per-chain)")
    parser.add_argument("--water-chain", default=None, help="Explicit 1-char chain ID for retained waters (default: next sequential letter)")
    parser.add_argument("--keep-buffers", action="store_true", help="Do not strip crystallization buffers/salts/cryoprotectants (SO4, GOL, EDO, PEG, etc.)")
    parser.add_argument("--strip-glycans", action="store_true", help="Strip common carbohydrate/glycan residues (NAG, MAN, BMA, FUC, etc.)")
    parser.add_argument("--keep-het", action="append", default=None, metavar="RES[,RES...]", help="Whitelist specific buffer/heterogen/ion 3-letter code(s) to keep")
    parser.add_argument("--max-loop-length", type=int, default=0, help="Rebuild missing internal loops up to this length with PDBFixer (default: 0)")
    parser.add_argument("--padding", type=float, default=1.0, help="Periodic box solvent padding in nm (default: 1.0)")
    parser.add_argument("--shell", type=float, default=0.5, help="Retained hydration shell cutoff in nm (default: 0.5)")
    parser.add_argument("--no-solvate", action="store_true", help="Skip OpenMM solvation and equilibration (clean, parameterize, protonate, and standardize only)")
    parser.add_argument("--structural-waters", action="store_true", help="Prune to metal-coordinating (<=2.8 Å) and >=2-residue polar-bridging (<=3.4 Å) waters matching 2fast2relax_relax_pose.py")
    parser.add_argument("--ionic-strength", type=float, default=0.15, help="Bulk ionic strength during equilibration in M (default: 0.15)")
    parser.add_argument("--steps", type=int, default=15000, help="Equilibration steps (default: 15000 = 30 ps at 2 fs)")
    parser.add_argument("--timestep-fs", type=float, default=2.0, help="MD integration timestep in fs (default: 2.0)")
    parser.add_argument("--quench-iter", type=int, default=1000, help="Post-MD minimization iterations (0=full convergence, -1=skip, default: 1000)")
    parser.add_argument("--platform", default="auto", choices=["auto", "CUDA", "OpenCL", "CPU", "Reference"], help="OpenMM platform (default: auto)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible Langevin equilibration")
    parser.add_argument("--keep-waters", action="store_true", help="Keep pre-existing input waters instead of stripping HOH")
    parser.add_argument("--no-addh", action="store_true", help="Skip adding hydrogens at pH 7.4")
    parser.add_argument("--strip-heterogens", action="store_true", help="Strip non-standard ligands instead of parameterizing them")
    parser.add_argument("--keep-nonstandard", action="store_true", help="Do not replace non-standard polymer residues (e.g. MSE->MET)")
    parser.add_argument("--ligand-smiles", action="append", default=None, metavar="RES=SMILES", help="Explicit SMILES for ligand bond-order assignment (repeatable)")
    parser.add_argument("--ligand-params", action="append", default=None, metavar="[RES=]PATH", help="Existing Rosetta .params file for a ligand (repeatable)")
    parser.add_argument("--no-emit-params", action="store_true", help="Skip writing Rosetta .params files alongside the solvated PDB")
    args = parser.parse_args()

    solvate_fixed_pose(
        input_pdb=args.input_pdb,
        output_pdb=args.output,
        padding_nm=args.padding,
        shell_nm=args.shell,
        ionic_strength_molar=args.ionic_strength,
        equilibration_steps=args.steps,
        timestep_fs=args.timestep_fs,
        quench_iterations=args.quench_iter,
        platform_name=args.platform,
        strip_waters=not args.keep_waters,
        add_h=not args.no_addh,
        strip_heterogens=args.strip_heterogens,
        strip_glycans=args.strip_glycans,
        replace_nonstandard=not args.keep_nonstandard,
        ligand_smiles=parse_ligand_smiles(args.ligand_smiles),
        ligand_params=parse_ligand_params(args.ligand_params),
        emit_params=not args.no_emit_params,
        target_model=args.model,
        strip_buffers=not args.keep_buffers,
        keep_het=parse_keep_het(args.keep_het),
        renumber_mode=args.renumber,
        water_chain_override=args.water_chain,
        max_loop_length=args.max_loop_length,
        seed=args.seed,
        structural_waters=args.structural_waters,
        solvate=not args.no_solvate,
    )

if __name__ == "__main__":
    main()