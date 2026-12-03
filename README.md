## 2Fast2Relax

<img src="https://i.imgur.com/YzBXupS.png" alt="2fast2relax figure" width="200" align="right">

Reformat input .pdb, generate .params file, solvate input structure using OpenMM, and relax processed structure using PyRosetta.

Handles proteins, DNA/RNA complexes, small-molecule ligands, native PTMs, covalently linked chromophores, metal coordination sites, and explicit structural hydration shells—from raw PDB/mmCIF cleanup and OpenMM solvent equilibration to constrained torsion and Cartesian relaxation in PyRosetta.

## Benchmark summary across 5 systems

<table>
  <tbody>
    <tr>
      <th align="center"><small>System</small></th>
      <th align="left"><small>Complex Type&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</small></th>
      <th align="left"><small>Score (REU)<br>Pre → Post</small></th>
      <th align="left"><small>Final Cα RMSD<br>(Min @ Cycle)</small></th>
      <th align="left"><small>Rotamer<br>Outliers</small></th>
      <th align="left"><small>Rama / Chiral /<br>Cβ Outliers</small></th>
      <th align="left"><small>Clashes<br>(Residues)</small></th>
    </tr>
    <tr>
      <td align="center"><small><b>1AAY</b></small></td>
      <td align="left"><small>Zn-finger + dsDNA + 3 Zn²⁺</small></td>
      <td align="left"><small>805.4&nbsp;→&nbsp;-184.8</small></td>
      <td align="left"><small>0.664&nbsp;Å&nbsp;(0.418&nbsp;Å&nbsp;@&nbsp;C12)</small></td>
      <td align="left"><small>2&nbsp;→&nbsp;0</small></td>
      <td align="left"><small>0/0/0&nbsp;→&nbsp;0/0/2</small></td>
      <td align="left"><small>16&nbsp;→&nbsp;2</small></td>
    </tr>
    <tr>
      <td align="center"><small><b>1ATP</b></small></td>
      <td align="left"><small>Kinase + peptide + ATP + 2 Mn²⁺ + <code>TPO</code>/<code>SEP</code></small></td>
      <td align="left"><small>9366.3&nbsp;→&nbsp;-1210.2</small></td>
      <td align="left"><small>0.577&nbsp;Å&nbsp;(0.515&nbsp;Å&nbsp;@&nbsp;C15)</small></td>
      <td align="left"><small>72&nbsp;→&nbsp;0</small></td>
      <td align="left"><small>3/5/39&nbsp;→&nbsp;0/0/0</small></td>
      <td align="left"><small>0&nbsp;→&nbsp;0</small></td>
    </tr>
    <tr>
      <td align="center"><small><b>2GAL</b></small></td>
      <td align="left"><small>Homodimer + 2 Galactose</small></td>
      <td align="left"><small>3062.4&nbsp;→&nbsp;-900.5</small></td>
      <td align="left"><small>0.478&nbsp;Å&nbsp;(0.463&nbsp;Å&nbsp;@&nbsp;C17)</small></td>
      <td align="left"><small>25&nbsp;→&nbsp;0</small></td>
      <td align="left"><small>3/0/0&nbsp;→&nbsp;0/0/0</small></td>
      <td align="left"><small>0&nbsp;→&nbsp;0</small></td>
    </tr>
    <tr>
      <td align="center"><small><b>4KW4</b></small></td>
      <td align="left"><small>GFP + covalent <code>CRO</code> chromophore</small></td>
      <td align="left"><small>4958.1&nbsp;→&nbsp;-743.7</small></td>
      <td align="left"><small>0.416&nbsp;Å&nbsp;(0.335&nbsp;Å&nbsp;@&nbsp;C14)</small></td>
      <td align="left"><small>6&nbsp;→&nbsp;0</small></td>
      <td align="left"><small>0/1/0&nbsp;→&nbsp;0/0/0</small></td>
      <td align="left"><small>0&nbsp;→&nbsp;0</small></td>
    </tr>
    <tr>
      <td align="center"><small><b>6EYY</b></small></td>
      <td align="left"><small>Homodimer + 172 waters</small></td>
      <td align="left"><small>8645.3&nbsp;→&nbsp;-1236.5</small></td>
      <td align="left"><small>0.505&nbsp;Å&nbsp;(0.439&nbsp;Å&nbsp;@&nbsp;C14)</small></td>
      <td align="left"><small>21&nbsp;→&nbsp;0</small></td>
      <td align="left"><small>0/0/1&nbsp;→&nbsp;0/0/0</small></td>
      <td align="left"><small>~40&nbsp;→&nbsp;27</small></td>
    </tr>
  </tbody>
</table>

## Installation

#### Local (macOS / Linux / WSL2)

```bash
git clone https://github.com/proteart/2Fast2Relax.git
cd 2Fast2Relax
conda env create -f env.yaml
conda activate 2fast2relax
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
```

#### Google Colab

```bash
!git clone https://github.com/proteart/2fast2relax.git /content/2fast2relax
%cd /content/2fast2relax

!pip install -q 'condacolab==0.1.*'
import condacolab
condacolab.install()

%cd /content/2fast2relax
!mamba install -y -c conda-forge --file requirements.txt
!python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
```

## Usage & CLI Flags

```bash
python 2fast2relax_process_pdb.py <input_structure> [options]

input_pdb                                    Input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz) [required]
--output PATH                                Output PDB path (default: <input>_processed.pdb)
--model INT                                  MODEL number to extract from multi-model files (default: 1)
--renumber {per-chain,continuous,keep}       Residue renumbering mode (default: per-chain)
--water-chain CHAR                           Explicit 1-char chain ID for retained waters (default: next sequential letter)
--keep-buffers                               Do not strip crystallization buffers/salts/cryoprotectants (SO4, GOL, EDO, PEG, etc.)
--strip-glycans                              Strip common carbohydrate/glycan residues (NAG, MAN, BMA, FUC, etc.)
--keep-het RES[,RES...]                      Whitelist specific buffer/heterogen/ion 3-letter code(s) to keep
--max-loop-length INT                        Rebuild missing internal loops up to this length with PDBFixer (default: 0)
--padding FLOAT                              Periodic box solvent padding in nm (default: 1.0)
--shell FLOAT                                Retained hydration shell cutoff in nm (default: 0.5)
--no-solvate                                 Skip OpenMM solvation and equilibration (clean, parameterize, protonate, and standardize only)
--structural-waters                          Prune to metal-coordinating (<=2.8 Å) and >=2-residue polar-bridging (<=3.4 Å) waters
--ionic-strength FLOAT                       Bulk ionic strength during equilibration in M (default: 0.15)
--steps INT                                  Equilibration steps (default: 15000 = 30 ps at 2 fs)
--timestep-fs FLOAT                          MD integration timestep in fs (default: 2.0)
--quench-iter INT                            Post-MD minimization iterations (0=full convergence, -1=skip, default: 1000)
--platform {auto,CUDA,OpenCL,CPU,Reference}  OpenMM platform (default: auto)
--seed INT                                   Random seed for reproducible Langevin equilibration
--keep-waters                                Keep pre-existing input waters instead of stripping HOH
--no-addh                                    Skip adding hydrogens at pH 7.4
--strip-heterogens                           Strip non-standard ligands instead of parameterizing them
--keep-nonstandard                           Do not replace non-standard polymer residues (e.g. MSE->MET)
--ligand-smiles RES=SMILES                   Explicit SMILES for ligand bond-order assignment (repeatable)
--ligand-params [RES=]PATH                   Existing Rosetta .params file for a ligand (repeatable)
--no-emit-params                             Skip writing Rosetta .params files alongside the solvated PDB

python 2fast2relax_relax_pose.py <input_structure> [options]

input_pdb                                    Input PDB structure (supports Windows or POSIX/WSL paths) [required]
--output PATH                                Output PDB path (default: <input>_relaxed.pdb)
--threads INT                                Number of PyRosetta threads (default: 4)
--seed INT                                   Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                            Additional raw flags passed to pyrosetta.init()
--no-pymol                                   Disable PyMOLMover streaming (recommended for headless/Colab runs)
--no-waters                                  Strip all waters before relaxation instead of keeping structural waters
--no-deprotonate-metals                      Skip automatic deprotonation/tautomer adjustment of metal-coordinating residues
--pocket-cutoff FLOAT                        Distance cutoff (A) around ligands/metals/chromophores for pocket detection (default: 4.0)
--cycles INT                                 Total relaxation cycles (default: 25)
--ramp-cycles INT                            Cycles spent ramping fa_rep (default: 21)
--plateau-cycles INT                         Final cycles at full fa_rep weight (default: 4)
--reference {initial,current}                Coordinate constraint reference (default: sinusoidal ramp)
--torsion-iter INT                           Max iterations per torsion minimization (default: 75)
--cart-iter INT                              Max iterations per Cartesian minimization (default: 50)
--tolerance FLOAT                            Minimizer convergence tolerance (default: 1e-4)
--scale-pocket FLOAT                         Coordinate constraint scale for pocket residues (default: 0.75)
--scale-ligand FLOAT                         Coordinate constraint scale for ligands; <=0 fixes ligands in place (default: 0.75)
--quiet                                      Suppress per-cycle score/RMSD logging
