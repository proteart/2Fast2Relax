import io
import os
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from scipy.spatial import cKDTree

from generate_params import register_unknown_ligands
from reformat_pdb import (
    BULK_ION_RESIDUES,
    CHAIN_ID_POOL,
    METAL_RESIDUES,
    NATIVE_PTM_RESIDUES,
    STANDARD_RESIDUES,
    WATER_RESIDUES,
    consolidate_and_renumber_waters,
    prepare_cleaned_solute,
    windows_to_wsl_path,
)

def _format_elapsed(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    mins, secs = divmod(seconds, 60.0)
    if mins < 60.0:
        return f"{int(mins)}m {secs:.2f}s"
    hours, mins = divmod(mins, 60.0)
    return f"{int(hours)}h {int(mins)}m {secs:.2f}s"

def select_platform(platform_name: str = "auto") -> mm.Platform:
    """Select requested OpenMM platform or auto-detect fastest available (CUDA -> OpenCL -> CPU)."""
    if platform_name and platform_name.lower() != "auto":
        return mm.Platform.getPlatformByName(platform_name)

    available = [
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    ]
    for candidate in ("CUDA", "OpenCL", "CPU", "Reference"):
        if candidate in available:
            return mm.Platform.getPlatformByName(candidate)
    return mm.Platform.getPlatform(0)

def _create_simulation_with_fallback(
    topology: app.Topology,
    system: mm.System,
    dt_ps: float,
    friction_per_ps: float,
    platform_name: str = "auto",
    seed: int | None = None,
) -> tuple[app.Simulation, mm.Platform]:
    """Create OpenMM Simulation with automatic platform fallback when platform_name == 'auto'."""
    available = [
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    ]
    if platform_name and platform_name.lower() != "auto":
        candidates = [platform_name]
    else:
        candidates = [c for c in ("CUDA", "OpenCL", "CPU", "Reference") if c in available]
        if not candidates:
            candidates = [available[0]]

    last_exc = None
    for cand in candidates:
        try:
            plat = mm.Platform.getPlatformByName(cand)
            integrator = mm.LangevinMiddleIntegrator(
                300.0 * unit.kelvin,
                friction_per_ps / unit.picosecond,
                dt_ps * unit.picoseconds,
            )
            if seed is not None:
                integrator.setRandomNumberSeed(int(seed))
            sim = app.Simulation(topology, system, integrator, plat)
            return sim, plat
        except Exception as exc:
            last_exc = exc
            if len(candidates) > 1:
                print(f"• Warning: OpenMM platform '{cand}' failed ({exc}); trying fallback platform...")
    raise RuntimeError(f"Could not initialize any OpenMM platform: {last_exc}") from last_exc

def get_metal_aware_variants(
    topology: app.Topology,
    positions: unit.Quantity,
    cutoff_nm: float = 0.28,
) -> list[str | None]:
    """Assign CYX (for CYM thiolate) / HID / HIE / ASP / GLU variants for residues coordinating metal ions."""
    pos_nm = np.array([[p.x, p.y, p.z] for p in positions.value_in_unit(unit.nanometers)])
    coord_metal_symbols = {"Fe", "Zn", "Mg", "Ca", "Mn", "Co", "Ni", "Cu"}
    metal_indices = [
        atom.index for atom in topology.atoms()
        if atom.residue.name.strip().upper() in METAL_RESIDUES
        or (atom.element is not None and atom.element.symbol in coord_metal_symbols)
    ]
    if not metal_indices:
        return [None] * topology.getNumResidues()

    disulfide_sgs = set()
    for a1, a2 in topology.bonds():
        if a1.name == "SG" and a2.name == "SG" and a1.residue != a2.residue:
            disulfide_sgs.add(a1.index)
            disulfide_sgs.add(a2.index)

    terminal_res_indices: set[int] = set()
    for chain in topology.chains():
        chain_res = list(chain.residues())
        if chain_res:
            terminal_res_indices.add(chain_res[0].index)
            terminal_res_indices.add(chain_res[-1].index)

    metal_coords = pos_nm[metal_indices]
    variants: list[str | None] = []
    for res in topology.residues():
        rname = res.name.strip().upper()
        if rname in ("CYS", "CYM"):
            sg = [a.index for a in res.atoms() if a.name == "SG" and a.index not in disulfide_sgs]
            if sg and np.linalg.norm(metal_coords - pos_nm[sg[0]], axis=1).min() < cutoff_nm:
                if res.index in terminal_res_indices:
                    print(
                        f"• Warning: Terminal cysteine {res.chain.id}:{res.id} coordinates a metal, "
                        "but Amber14 lacks NCYM/CCYM templates; keeping default protonation."
                    )
                    variants.append(None)
                else:
                    variants.append("CYX")
                continue
        elif rname in ("HIS", "HID", "HIE", "HIP"):
            nd1 = [a.index for a in res.atoms() if a.name == "ND1"]
            ne2 = [a.index for a in res.atoms() if a.name == "NE2"]
            d_nd1 = np.linalg.norm(metal_coords - pos_nm[nd1[0]], axis=1).min() if nd1 else 999.0
            d_ne2 = np.linalg.norm(metal_coords - pos_nm[ne2[0]], axis=1).min() if ne2 else 999.0
            if d_nd1 < cutoff_nm and d_ne2 < cutoff_nm:
                print(
                    f"• Warning: Bridging histidine {res.chain.id}:{res.id} coordinates metals on both "
                    "ND1 and NE2; leaving default protonation (Amber14 lacks imidazolate)."
                )
                variants.append(None)
                continue
            if min(d_nd1, d_ne2) < cutoff_nm:
                variants.append("HIE" if d_nd1 < d_ne2 else "HID")
                continue
        elif rname in ("ASP", "ASH"):
            ods = [a.index for a in res.atoms() if a.name in ("OD1", "OD2")]
            if ods and min(np.linalg.norm(metal_coords - pos_nm[i], axis=1).min() for i in ods) < cutoff_nm:
                variants.append("ASP")
                continue
        elif rname in ("GLU", "GLH"):
            oes = [a.index for a in res.atoms() if a.name in ("OE1", "OE2")]
            if oes and min(np.linalg.norm(metal_coords - pos_nm[i], axis=1).min() for i in oes) < cutoff_nm:
                variants.append("GLU")
                continue
        variants.append(None)
    return variants

def wrap_waters_minimum_image(
    topology: app.Topology,
    positions: unit.Quantity,
    box_vectors: unit.Quantity,
    num_fixed_atoms: int,
) -> unit.Quantity:
    """
    Rigidly shift each water molecule (O and its hydrogens together) to the periodic
    image closest to the nearest fixed solute atom.
    """
    pos_nm = np.array(
        [[p.x, p.y, p.z] for p in positions.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )
    box_mat = np.array(
        [[v.x, v.y, v.z] for v in box_vectors.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )
    box_diag = np.diag(box_mat)
    if np.any(box_diag <= 0.0) or num_fixed_atoms <= 0:
        return positions

    solute_coords = pos_nm[:num_fixed_atoms]
    solute_center = 0.5 * (solute_coords.min(axis=0) + solute_coords.max(axis=0))
    solute_tree = cKDTree(solute_coords)

    for res in topology.residues():
        if res.name.strip().upper() not in WATER_RESIDUES:
            continue
        res_atoms = list(res.atoms())
        if not res_atoms or all(a.index < num_fixed_atoms for a in res_atoms):
            continue

        o_atoms = [a.index for a in res_atoms if a.element == app.element.oxygen]
        ref_idx = o_atoms[0] if o_atoms else res_atoms[0].index
        o_pos = pos_nm[ref_idx]

        coarse_shift = -np.round((o_pos - solute_center) / box_diag) * box_diag
        o_wrapped = o_pos + coarse_shift

        _, nearest_sol_idx = solute_tree.query(o_wrapped, k=1)
        sol_pos = solute_coords[nearest_sol_idx]
        fine_shift = -np.round((o_wrapped - sol_pos) / box_diag) * box_diag
        total_shift = coarse_shift + fine_shift

        for a in res_atoms:
            pos_nm[a.index] += total_shift

    return [mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pos_nm] * unit.nanometers

def _protonate_bare_waters(modeller: app.Modeller) -> app.Modeller:
    """Add TIP3P hydrogens to any kept crystal water residue that lacks hydrogens."""
    bare_waters = {
        res.index for res in modeller.topology.residues()
        if res.name.strip().upper() in WATER_RESIDUES and len(list(res.atoms())) < 3
    }
    if not bare_waters:
        return modeller

    old_top = modeller.topology
    old_pos_nm = [
        np.array([p.x, p.y, p.z], dtype=np.float64)
        for p in modeller.positions.value_in_unit(unit.nanometers)
    ]
    new_top = app.Topology()
    new_top.setPeriodicBoxVectors(old_top.getPeriodicBoxVectors())
    new_pos_nm: list[np.ndarray] = []
    old_to_new: dict[app.Atom, app.Atom] = {}
    new_bonds: list[tuple[app.Atom, app.Atom]] = []

    oh_len = 0.09572
    half_ang = np.radians(104.52 * 0.5)
    h1_off = np.array([oh_len * np.sin(half_ang), oh_len * np.cos(half_ang), 0.0])
    h2_off = np.array([-oh_len * np.sin(half_ang), oh_len * np.cos(half_ang), 0.0])

    for chain in old_top.chains():
        nc = new_top.addChain(chain.id)
        for res in chain.residues():
            nr = new_top.addResidue(res.name, nc, res.id, res.insertionCode)
            if res.index not in bare_waters:
                for a in res.atoms():
                    na = new_top.addAtom(a.name, a.element, nr)
                    old_to_new[a] = na
                    new_pos_nm.append(old_pos_nm[a.index])
            else:
                o_atom = next(
                    (a for a in res.atoms() if a.element == app.element.oxygen),
                    list(res.atoms())[0],
                )
                o_xyz = old_pos_nm[o_atom.index]
                no = new_top.addAtom("O", app.element.oxygen, nr)
                nh1 = new_top.addAtom("H1", app.element.hydrogen, nr)
                nh2 = new_top.addAtom("H2", app.element.hydrogen, nr)
                old_to_new[o_atom] = no
                new_pos_nm.extend([o_xyz, o_xyz + h1_off, o_xyz + h2_off])
                new_bonds.extend([(no, nh1), (no, nh2)])

    for a1, a2 in old_top.bonds():
        if a1 in old_to_new and a2 in old_to_new:
            new_top.addBond(old_to_new[a1], old_to_new[a2])
    for a1, a2 in new_bonds:
        new_top.addBond(a1, a2)

    print(f"• Added TIP3P hydrogens to {len(bare_waters)} bare kept water molecule(s)")
    quant_pos = [mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in new_pos_nm] * unit.nanometers
    return app.Modeller(new_top, quant_pos)

def _default_output_pdb_path(input_path: str) -> str:
    """Derive clean <stem>_processed.pdb path from .pdb, .pdb.gz, .cif, .mmcif, or .cif.gz."""
    stem = input_path
    if stem.lower().endswith(".gz"):
        stem = stem[:-3]
    base, _ = os.path.splitext(stem)
    return f"{base}_processed.pdb"

def solvate_fixed_pose(
    input_pdb: str,
    output_pdb: str | None = None,
    padding_nm: float = 1.0,
    shell_nm: float = 0.5,
    ionic_strength_molar: float = 0.15,
    equilibration_steps: int = 15000,
    timestep_fs: float = 2.0,
    quench_iterations: int = 1000,
    platform_name: str = "auto",
    strip_waters: bool = True,
    add_h: bool = True,
    strip_heterogens: bool = False,
    strip_glycans: bool = False,
    replace_nonstandard: bool = True,
    ligand_smiles: dict[str, str] | None = None,
    ligand_params: dict[str, str] | None = None,
    emit_params: bool = True,
    target_model: int = 1,
    strip_buffers: bool = True,
    keep_het: set[str] | None = None,
    renumber_mode: str = "per-chain",
    water_chain_override: str | None = None,
    max_loop_length: int = 0,
    seed: int | None = None,
    structural_waters: bool = False,
    solvate: bool = True,
) -> str:
    t_start = time.perf_counter()

    input_pdb = windows_to_wsl_path(input_pdb)
    if output_pdb is not None:
        output_pdb = windows_to_wsl_path(output_pdb)

    if not os.path.exists(input_pdb):
        raise FileNotFoundError(f"Input structure not found: {input_pdb}")
    if solvate:
        if padding_nm <= 0.0:
            raise ValueError(f"--padding must be > 0 (got {padding_nm}).")
        if shell_nm < 0.0:
            raise ValueError(f"--shell must be >= 0 (got {shell_nm}).")
        if shell_nm >= padding_nm:
            raise ValueError(
                f"--shell ({shell_nm} nm) must be smaller than --padding ({padding_nm} nm) "
                "so the retained hydration shell does not cross periodic box images."
            )
        if timestep_fs <= 0.0:
            raise ValueError(f"--timestep-fs must be > 0 (got {timestep_fs}).")
    if output_pdb is None:
        output_pdb = _default_output_pdb_path(input_pdb)
    output_dir = os.path.dirname(os.path.abspath(output_pdb))

    # 1-4. Clean raw PDB/mmCIF, patch via PDBFixer, and standardize solute topology
    modeller, _, last_global_res, mapping_entries = prepare_cleaned_solute(
        input_pdb=input_pdb,
        target_model=target_model,
        strip_buffers=strip_buffers,
        strip_waters=strip_waters,
        strip_glycans=strip_glycans,
        strip_heterogens=strip_heterogens,
        replace_nonstandard=replace_nonstandard,
        keep_het=keep_het,
        max_loop_length=max_loop_length,
        add_h=add_h,
        renumber_mode=renumber_mode,
    )

    # 5. Load Amber14 + TIP3P and parameterize non-standard ligands (GAFF2 + Tier-3 fallback + .params)
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    params_prefix = os.path.splitext(os.path.basename(output_pdb))[0]
    modeller, emitted_params = register_unknown_ligands(
        modeller=modeller,
        forcefield=forcefield,
        strip_heterogens=strip_heterogens,
        ligand_smiles=ligand_smiles,
        ligand_params=ligand_params,
        emit_params_dir=output_dir,
        emit_params=emit_params,
        params_prefix=params_prefix,
    )
    if keep_het:
        norm_keep = {h.strip().upper() for h in keep_het}
        if "CL" in norm_keep:
            print("• Warning: Kept 'CL' ion uses Amber14 without a .params file; verify your PyRosetta fa_standard build enables CL.")
        exotic_metals = norm_keep & {"CD", "HG", "PB", "SR", "BA", "RB", "CS", "LI"}
        if exotic_metals:
            print(f"• Warning: Kept ion(s) {', '.join(sorted(exotic_metals))} are emitted as TYPE LIGAND .params (not METAL) for PyRosetta.")

    # 6. Register disulfide bonds and add hydrogens at pH 7.4 with metal-aware variants
    modeller.topology.createDisulfideBonds(modeller.positions)
    if add_h:
        variants = get_metal_aware_variants(modeller.topology, modeller.positions)
        modeller.addHydrogens(forcefield, pH=7.4, variants=variants)
    elif not strip_waters:
        modeller = _protonate_bare_waters(modeller)

    num_fixed_atoms = modeller.topology.getNumAtoms()
    if num_fixed_atoms == 0:
        raise ValueError("No solute atoms remain after cleanup/filtering; cannot solvate.")
    if solvate:
        nonbonded_cutoff_nm = 1.0
        pos_arr = np.array([[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometers)])
        min_extent = float((pos_arr.max(axis=0) - pos_arr.min(axis=0)).min()) if len(pos_arr) else 0.0
        min_required_padding = max(padding_nm, 0.5 * (2.2 * nonbonded_cutoff_nm - min_extent))

        # 7. Add explicit water shell + neutralizing bulk counterions
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            padding=min_required_padding * unit.nanometers,
            ionicStrength=ionic_strength_molar * unit.molar,
            neutralize=True,
        )

        # 8. Build PME system with rigid water/H-bonds (SETTLE enabled for standard TIP3P)
        system = forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=nonbonded_cutoff_nm * unit.nanometers,
            constraints=app.HBonds,
        )

        # 9. Freeze non-water solute atoms; tether kept crystal-water O so H1/H2 optimize under SETTLE
        kept_water_o_restraint = None
        for atom in modeller.topology.atoms():
            if atom.index >= num_fixed_atoms:
                break
            if atom.residue.name.strip().upper() in WATER_RESIDUES:
                if atom.element == app.element.oxygen:
                    if kept_water_o_restraint is None:
                        kept_water_o_restraint = mm.CustomExternalForce(
                            "0.5 * k_wat * periodicdistance(x, y, z, x0, y0, z0)^2"
                        )
                        kept_water_o_restraint.addGlobalParameter(
                            "k_wat", 25000.0
                        )
                        kept_water_o_restraint.addPerParticleParameter("x0")
                        kept_water_o_restraint.addPerParticleParameter("y0")
                        kept_water_o_restraint.addPerParticleParameter("z0")
                        system.addForce(kept_water_o_restraint)
                    p = modeller.positions[atom.index].value_in_unit(unit.nanometers)
                    kept_water_o_restraint.addParticle(atom.index, [p.x, p.y, p.z])
            else:
                system.setParticleMass(atom.index, 0.0 * unit.dalton)

        dt_ps = timestep_fs * 0.001
        simulation, platform = _create_simulation_with_fallback(
            topology=modeller.topology,
            system=system,
            dt_ps=dt_ps,
            friction_per_ps=2.0,
            platform_name=platform_name,
            seed=seed,
        )
        simulation.context.setPositions(modeller.positions)

        # 10. Tight initial minimization -> 1 ps gentle 1 fs warmup -> NVT equilibration -> Post-MD quench
        print("")
        print(f"Minimizing solvent around {num_fixed_atoms} fixed solute atoms on {platform.getName()}...")
        simulation.minimizeEnergy(
            tolerance=1.0 * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=2000,
        )
        min_state = simulation.context.getState(getPositions=True)
        min_positions = min_state.getPositions()
        min_box = min_state.getPeriodicBoxVectors()

        def _set_vels(temp_k: float, salt: int = 0) -> None:
            if seed is not None:
                simulation.context.setVelocitiesToTemperature(temp_k * unit.kelvin, int(seed) + salt)
            else:
                simulation.context.setVelocitiesToTemperature(temp_k * unit.kelvin)

        def _run_thermalize_and_equilibrate(prod_dt_ps: float, prod_steps: int, prod_friction: float, salt: int = 0) -> None:
            simulation.integrator.setStepSize(0.001 * unit.picoseconds)
            simulation.integrator.setFriction(5.0 / unit.picosecond)
            simulation.integrator.setTemperature(50.0 * unit.kelvin)
            _set_vels(50.0, salt=salt)
            for temp_k, n_warm in ((50.0, 200), (150.0, 300), (300.0, 500)):
                simulation.integrator.setTemperature(temp_k * unit.kelvin)
                simulation.step(n_warm)

            simulation.integrator.setFriction(prod_friction / unit.picosecond)
            simulation.integrator.setStepSize(prod_dt_ps * unit.picoseconds)
            simulation.integrator.setTemperature(300.0 * unit.kelvin)
            simulation.step(prod_steps)

        if equilibration_steps > 0:
            sim_ps = equilibration_steps * dt_ps
            print(f"Warming (1.0 ps at 1.0 fs) & equilibrating solvent ({equilibration_steps} steps = {sim_ps:.1f} ps at {timestep_fs:.1f} fs)...")
            try:
                _run_thermalize_and_equilibrate(dt_ps, equilibration_steps, prod_friction=2.0, salt=0)
            except mm.OpenMMException as exc:
                if "nan" not in str(exc).lower():
                    raise
                safe_dt_ps = min(dt_ps, 0.001)
                safe_steps = max(equilibration_steps, int(round(sim_ps / safe_dt_ps)))
                print(f"• Warning: OpenMM NaN at {timestep_fs:.1f} fs; resetting and retrying at {safe_dt_ps * 1000:.1f} fs with stronger damping...")
                simulation.context.reinitialize(preserveState=False)
                simulation.context.setPeriodicBoxVectors(*min_box)
                simulation.context.setPositions(min_positions)
                simulation.minimizeEnergy(
                    tolerance=0.5 * unit.kilojoule_per_mole / unit.nanometer,
                    maxIterations=1000,
                )
                _run_thermalize_and_equilibrate(safe_dt_ps, safe_steps, prod_friction=5.0, salt=17)

            for cool_temp in (200.0, 100.0):
                simulation.integrator.setTemperature(cool_temp * unit.kelvin)
                simulation.step(500)

            if quench_iterations >= 0:
                print(f"Quenching thermal water collisions (maxIterations = {quench_iterations})...")
                simulation.minimizeEnergy(
                    tolerance=0.1 * unit.kilojoule_per_mole / unit.nanometer,
                    maxIterations=quench_iterations,
                )

        # 11. Wrap waters to nearest periodic solute image and strip added bulk counterions
        state = simulation.context.getState(getPositions=True)
        wrapped_positions = wrap_waters_minimum_image(
            modeller.topology,
            state.getPositions(),
            state.getPeriodicBoxVectors(),
            num_fixed_atoms,
        )
        clean_modeller = app.Modeller(modeller.topology, wrapped_positions)

        bulk_ions = [
            res for res in clean_modeller.topology.residues()
            if res.name.strip() in BULK_ION_RESIDUES
            and all(a.index >= num_fixed_atoms for a in res.atoms())
        ]
        if bulk_ions:
            clean_modeller.delete(bulk_ions)

        # 12. Prune bulk waters beyond shell_nm (or keep only metal/bridging structural waters matching 2fast2relax)
        pos_nm = np.array([
            [p.x, p.y, p.z] for p in clean_modeller.positions.value_in_unit(unit.nanometers)
        ])
        distant_waters = []

        if structural_waters:
            polar_elems = {"N", "O", "S", "P", "F", "CL"}
            metal_coords_nm = [
                pos_nm[a.index] for a in clean_modeller.topology.atoms()
                if a.index < num_fixed_atoms and a.residue.name.strip().upper() in METAL_RESIDUES
            ]
            polar_coords_nm = []
            polar_res_ids = []
            for a in clean_modeller.topology.atoms():
                if a.index >= num_fixed_atoms:
                    break
                rname = a.residue.name.strip().upper()
                if rname in WATER_RESIDUES or rname in METAL_RESIDUES:
                    continue
                if a.element is not None and a.element.symbol.upper() in polar_elems:
                    polar_coords_nm.append(pos_nm[a.index])
                    polar_res_ids.append(a.residue.index)

            metal_tree = cKDTree(np.array(metal_coords_nm)) if metal_coords_nm else None
            polar_tree = cKDTree(np.array(polar_coords_nm)) if polar_coords_nm else None

            for res in clean_modeller.topology.residues():
                if res.name.strip().upper() not in WATER_RESIDUES:
                    continue
                if all(a.index < num_fixed_atoms for a in res.atoms()):
                    continue
                o_atoms = [a.index for a in res.atoms() if a.element == app.element.oxygen]
                o_xyz = pos_nm[o_atoms[0] if o_atoms else list(res.atoms())[0].index]

                keep_wat = False
                if metal_tree is not None and metal_tree.query(o_xyz, k=1)[0] <= 0.28:
                    keep_wat = True
                elif polar_tree is not None:
                    hits = polar_tree.query_ball_point(o_xyz, r=0.34)
                    if len({polar_res_ids[h] for h in hits}) >= 2:
                        keep_wat = True
                if not keep_wat:
                    distant_waters.append(res)
        else:
            fixed_nonwater_idx = [
                a.index for a in clean_modeller.topology.atoms()
                if a.index < num_fixed_atoms and a.residue.name.strip().upper() not in WATER_RESIDUES
            ]
            solute_tree = cKDTree(pos_nm[fixed_nonwater_idx if fixed_nonwater_idx else list(range(num_fixed_atoms))])

            for res in clean_modeller.topology.residues():
                if res.name.strip().upper() in WATER_RESIDUES:
                    if all(a.index < num_fixed_atoms for a in res.atoms()):
                        continue
                    res_indices = [atom.index for atom in res.atoms()]
                    min_dist = solute_tree.query(pos_nm[res_indices], k=1)[0].min()
                    if min_dist > shell_nm:
                        distant_waters.append(res)

        clean_modeller.delete(distant_waters)
    else:
        clean_modeller = modeller
        distant_waters = []

    # 13. Consolidate all retained waters into clean sequential water chain(s)
    used_solute_cids = {
        c.id for c in clean_modeller.topology.chains()
        if any(r.name.strip().upper() not in WATER_RESIDUES for r in c.residues())
    }
    if water_chain_override and water_chain_override.strip():
        water_cid = water_chain_override.strip()[0]
        if water_cid in used_solute_cids:
            print(f"• Warning: --water-chain '{water_cid}' collides with a solute chain; selecting next free chain ID.")
    else:
        water_cid = next((c for c in CHAIN_ID_POOL if c not in used_solute_cids), "W")
    
    clean_modeller, kept_waters, water_chain_summaries = consolidate_and_renumber_waters(
        modeller=clean_modeller,
        water_chain_id=water_cid,
        renumber_mode=renumber_mode,
        start_global_res_num=last_global_res,
    )

    for actual_wat_cid, chunk_n, wat_span in water_chain_summaries:
        left_col = f"Chain {actual_wat_cid} (Water  , {chunk_n:4d} res) (HOH)"
        wat_label = "hydration shell" if solvate else "kept waters"
        mapping_entries.append((left_col, wat_label, wat_span))

    max_left = max((len(l) for l, _, _ in mapping_entries), default=0)
    max_mid = max((len(m) for _, m, _ in mapping_entries), default=0)
    mapping_lines = [
        f"{left:<{max_left}s} : {mid:<{max_mid}s} -> {right}"
        for left, mid, right in mapping_entries
    ]
    print("")
    if not solvate:
        print(f"• Skipped OpenMM solvation/equilibration (--no-solvate); kept {kept_waters} water(s)")
    elif structural_waters:
        print(f"• Pruned {len(distant_waters)} non-structural waters; kept {kept_waters} metal/bridging structural waters")
    else:
        print(f"• Pruned {len(distant_waters)} bulk waters; kept {kept_waters} shell waters within {shell_nm} nm")
    print("")
    print("=== CHAIN & RESIDUE STANDARDIZATION SUMMARY ===")
    print("")
    for mline in mapping_lines:
        print(f"• {mline}")

    # 14. Write PDB with REMARK mapping & params header for PyRosetta
    pdb_buf = io.StringIO()
    app.PDBFile.writeFile(
        clean_modeller.topology,
        clean_modeller.positions,
        pdb_buf,
        keepIds=True,
    )

    bonded_nonstd_indices = {
        a.residue.index
        for a1, a2 in clean_modeller.topology.bonds()
        if a1.residue.index != a2.residue.index
        for a in (a1, a2)
        if a.residue.name.strip().upper() not in STANDARD_RESIDUES
    }
    fixed_chromophores = [
        (res.chain.id, f"{res.id}{res.insertionCode.strip()}", res.name.strip().upper())
        for res in clean_modeller.topology.residues()
        if res.index in bonded_nonstd_indices
        and res.name.strip().upper() not in NATIVE_PTM_RESIDUES
    ]

    os.makedirs(output_dir, exist_ok=True)
    with open(output_pdb, "w", encoding="utf-8") as f:
        mode_tag = "STANDARDIZED & SOLVATED" if solvate else "STANDARDIZED"
        f.write(f"REMARK   1 {mode_tag} FOR PYROSETTA FROM {os.path.basename(input_pdb)}\n")
        for mline in mapping_lines:
            f.write(f"REMARK   2 {mline}\n")
        for p_path in emitted_params:
            abs_p = os.path.abspath(p_path)
            remark_p = os.path.basename(abs_p) if os.path.dirname(abs_p) == output_dir else abs_p
            f.write(f"REMARK   3 ROSETTA_PARAMS {remark_p}\n")
        for cid, rid, rname in fixed_chromophores:
            f.write(f"REMARK   3 FIXED_CHROMOPHORE {cid}:{rid} {rname}\n")
        f.write(pdb_buf.getvalue())

    total_elapsed = _format_elapsed(time.perf_counter() - t_start)
    print("")
    if emitted_params:
        print(f"Rosetta params ready: {', '.join(emitted_params)}")
        print("")
    print(f"Saved: {output_pdb} (Total elapsed time: {total_elapsed})")
    print("")
    return output_pdb