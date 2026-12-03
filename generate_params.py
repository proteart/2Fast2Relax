import inspect
import io
import math
import os
import shutil
import urllib.request
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

from reformat_pdb import (
    GLYCAN_RESIDUES,
    NATIVE_PTM_RESIDUES,
    PROTEIN_RESIDUES,
    STANDARD_RESIDUES,
    _infer_element_symbol,
    _make_unique_pdb_atom_name,
)

if TYPE_CHECKING:
    from rdkit import Chem

ROSETTA_TYPE_TO_ELEMENT = {
    "H": "H", "HPOL": "H", "HARO": "H", "HAPO": "H", "HNBB": "H", "HS": "H", "HXL": "H",
    "C": "C", "CH0": "C", "CH1": "C", "CH2": "C", "CH3": "C", "AROC": "C", "CNH2": "C",
    "COO": "C", "CABB": "C", "COBB": "C", "CARB": "C", "C_AR": "C", "CS": "C", "CA": "C",
    "N": "N", "NLYS": "N", "NTRP": "N", "NHIS": "N", "NH2O": "N", "NARG": "N", "NPRO": "N",
    "NBB": "N", "N_AR": "N", "NPYL": "N", "NIMA": "N", "NAM": "N", "N3": "N",
    "O": "O", "OH": "O", "OARO": "O", "ONH2": "O", "OOC": "O", "OCBB": "O", "OET2": "O",
    "OET3": "O", "OS": "O", "OH2": "O", "OP": "O",
    "S": "S", "SH1": "S", "S2": "S", "SO": "S",
    "P": "P", "PHOS": "P", "P5": "P",
    "F": "F", "CL": "Cl", "BR": "Br", "I": "I",
    "B": "B", "BSP2": "B", "SI": "Si", "SE": "Se",
    "NA1P": "Na", "K1P": "K", "MG2P": "Mg", "CA2P": "Ca", "ZN2P": "Zn",
    "FE2P": "Fe", "FE3P": "Fe", "MN2P": "Mn", "CU2P": "Cu", "CU1P": "Cu",
    "CO2P": "Co", "NI2P": "Ni", "LI1P": "Li", "BA2P": "Ba", "CD2P": "Cd",
}

ROSETTA_STD_CHARGES = {
    "CNH2": 0.550, "COO": 0.620, "CH1": -0.090, "CH2": -0.180, "CH3": -0.270,
    "aroC": -0.115, "Ntrp": -0.610, "Nhis": -0.530, "NH2O": -0.470, "Nlys": -0.620,
    "Narg": -0.750, "Npro": -0.370, "OH": -0.660, "Oaro": -0.660, "ONH2": -0.550,
    "OOC": -0.760, "S": -0.160, "Phos": 1.160, "F": -0.250, "Cl": -0.150,
    "Br": -0.120, "I": -0.100, "Hpol": 0.420, "Haro": 0.115, "Hapo": 0.090,
    "Bsp2": 0.300, "Zn2p": 2.000, "Fe3p": 3.000, "Fe2p": 2.000, "Mg2p": 2.000,
    "Ca2p": 2.000, "Mn2p": 2.000, "Cu2p": 2.000, "Co2p": 2.000, "Ni2p": 2.000,
    "Na1p": 1.000, "K1p": 1.000,
}

ELEMENT_LJ_PARAMS = {
    "H":  (0.2471, 0.0657, 1.008),
    "B":  (0.3638, 0.7531, 10.811),
    "C":  (0.3400, 0.4577, 12.011),
    "N":  (0.3250, 0.7113, 14.007),
    "O":  (0.3000, 0.8786, 15.999),
    "F":  (0.3118, 0.2552, 18.998),
    "Na": (0.2439, 0.3658, 22.990),
    "Mg": (0.2126, 0.4644, 24.305),
    "Si": (0.3826, 1.6820, 28.086),
    "P":  (0.3742, 0.8368, 30.974),
    "S":  (0.3564, 1.0460, 32.060),
    "Cl": (0.3471, 1.1088, 35.450),
    "K":  (0.3038, 0.8104, 39.098),
    "Ca": (0.2850, 0.9960, 40.078),
    "Mn": (0.2638, 0.0544, 54.938),
    "Fe": (0.2594, 0.0544, 55.845),
    "Co": (0.2559, 0.0586, 58.933),
    "Ni": (0.2525, 0.0628, 58.693),
    "Cu": (0.3114, 0.0209, 63.546),
    "Zn": (0.2462, 0.5188, 65.380),
    "As": (0.3769, 1.2929, 74.922),
    "Se": (0.3746, 1.2175, 78.971),
    "Br": (0.3732, 1.0502, 79.904),
    "Mo": (0.2719, 0.2343, 95.950),
    "Ru": (0.2640, 0.2343, 101.07),
    "I":  (0.4009, 1.4184, 126.90),
    "Pt": (0.2454, 0.3347, 195.08),
    "Au": (0.2934, 0.1632, 196.97),
    "Li": (0.2126, 0.0765, 6.941),
    "Rb": (0.3526, 0.1674, 85.468),
    "Sr": (0.3103, 0.4950, 87.620),
    "Cd": (0.2538, 0.5188, 112.41),
    "Cs": (0.3910, 0.3766, 132.91),
    "Ba": (0.3782, 0.1966, 137.33),
    "Hg": (0.2410, 0.3347, 200.59),
    "Pb": (0.3297, 0.7950, 207.20),
}

def _calc_dihedral_deg(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> float:
    """Compute signed IUPAC/Rosetta dihedral angle (p1-p2-p3-p4) in degrees (-180, 180]."""
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3
    b2_norm = float(np.linalg.norm(b2))
    if b2_norm < 1e-12:
        return 0.0
    b2_hat = b2 / b2_norm
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1_norm = float(np.linalg.norm(n1))
    n2_norm = float(np.linalg.norm(n2))
    if n1_norm < 1e-12 or n2_norm < 1e-12:
        return 0.0
    x = float(np.dot(n1, n2))
    y = float(np.dot(np.cross(n1, n2), b2_hat))
    return float(math.degrees(math.atan2(y, x)))

def _calc_icoor(
    child_xyz: np.ndarray,
    s1_xyz: np.ndarray,
    s2_xyz: np.ndarray,
    s3_xyz: np.ndarray,
    is_stub_def: bool = False,
) -> tuple[float, float, float]:
    """
    Compute Rosetta ICOOR_INTERNAL (phi_deg, theta_deg, d_ang) for child given (stub1, stub2, stub3).
    Convention: theta = 180 - angle(child, stub1, stub2), phi = dihedral(child, stub1, stub2, stub3).
    """
    v_c = child_xyz - s1_xyz
    d = float(np.linalg.norm(v_c))
    if d < 1e-10:
        return 0.0, 0.0, 0.0

    v_12 = s2_xyz - s1_xyz
    n_12 = float(np.linalg.norm(v_12))
    if n_12 < 1e-10:
        return 0.0, 180.0, d

    cos_ang = float(np.clip(np.dot(v_c, v_12) / (d * n_12), -1.0, 1.0))
    bond_angle_deg = float(math.degrees(math.acos(cos_ang)))
    theta = 180.0 - bond_angle_deg

    if is_stub_def or theta < 1e-2 or theta > (180.0 - 1e-2):
        phi = 0.0
    else:
        phi = _calc_dihedral_deg(child_xyz, s1_xyz, s2_xyz, s3_xyz)
    return phi, theta, d

def _build_xyz_from_icoor(
    phi_deg: float,
    theta_deg: float,
    d_ang: float,
    s1_xyz: np.ndarray,
    s2_xyz: np.ndarray,
    s3_xyz: np.ndarray,
) -> np.ndarray:
    """Exact inverse of _calc_icoor (matches Rosetta core::kinematics::Stub::spherical)."""
    v1 = s1_xyz - s2_xyz
    n1 = float(np.linalg.norm(v1))
    if n1 < 1e-10:
        return s1_xyz + np.array([d_ang, 0.0, 0.0], dtype=np.float64)
    e1 = v1 / n1

    v3_raw = np.cross(e1, s3_xyz - s2_xyz)
    n3 = float(np.linalg.norm(v3_raw))
    if n3 < 1e-10:
        trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(e1, trial))) > 0.9:
            trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v3_raw = np.cross(e1, trial)
        n3 = float(np.linalg.norm(v3_raw))
    e3 = v3_raw / n3
    e2 = np.cross(e3, e1)

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    return s1_xyz + d_ang * (
        math.cos(th) * e1
        + math.sin(th) * math.cos(ph) * e2
        + math.sin(th) * math.sin(ph) * e3
    )

def _rosetta_type_to_element(ros_type: str, atom_name: str) -> str:
    """Map Rosetta fa_standard atom type (and atom name fallback) to element symbol."""
    key = ros_type.strip().upper()
    if key in ROSETTA_TYPE_TO_ELEMENT:
        return ROSETTA_TYPE_TO_ELEMENT[key]
    return _infer_element_symbol("LIG", atom_name, "", is_poly=False)

def parse_rosetta_params(params_path: str) -> dict:
    """
    Parse a Rosetta .params file into structured atom, bond, charge, and ICOOR data.
    Virtual atoms (VIRT) and polymer connectors (LOWER/UPPER/CONN*) are ignored for real atoms.
    """
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"Rosetta .params file not found: {params_path}")

    name3 = None
    res_type = "LIGAND"
    lower_connect = None
    upper_connect = None
    atoms = []
    virtual_names = set()
    bonds = []
    icoor = []

    with open(params_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            tag = parts[0].upper()

            if tag == "NAME" and len(parts) >= 2 and name3 is None:
                name3 = parts[1].strip().upper()[:3]
            elif tag == "IO_STRING" and len(parts) >= 2:
                name3 = parts[1].strip().upper()[:3]
            elif tag == "TYPE" and len(parts) >= 2:
                res_type = parts[1].strip().upper()
            elif tag == "LOWER_CONNECT" and len(parts) >= 2:
                lower_connect = parts[1].strip().upper()
            elif tag == "UPPER_CONNECT" and len(parts) >= 2:
                upper_connect = parts[1].strip().upper()
            elif tag == "ATOM" and len(parts) >= 5:
                aname = parts[1].strip().upper()
                rtype = parts[2].strip()
                mtype = parts[3].strip()
                try:
                    q = float(parts[4])
                except ValueError:
                    q = 0.0
                if rtype.upper() == "VIRT" or mtype.upper() == "VIRT":
                    virtual_names.add(aname)
                    continue
                elem = _rosetta_type_to_element(rtype, aname)
                atoms.append({
                    "name": aname,
                    "rosetta_type": rtype,
                    "mm_type": mtype,
                    "charge": q,
                    "element": elem,
                })
            elif tag in ("BOND", "BOND_TYPE") and len(parts) >= 3:
                a1 = parts[1].strip().upper()
                a2 = parts[2].strip().upper()
                order = parts[3].strip().upper() if (tag == "BOND_TYPE" and len(parts) >= 4) else "1"
                if a1 in virtual_names or a2 in virtual_names:
                    continue
                if any(x.startswith(("CONN", "LOWER", "UPPER")) for x in (a1, a2)):
                    continue
                bonds.append((a1, a2, order))
            elif tag == "ICOOR_INTERNAL" and len(parts) >= 8:
                child = parts[1].strip().upper()
                if child.startswith(("CONN", "LOWER", "UPPER")):
                    continue
                try:
                    phi = float(parts[2])
                    theta = float(parts[3])
                    d = float(parts[4])
                except ValueError:
                    continue
                icoor.append({
                    "child": child,
                    "phi": phi,
                    "theta": theta,
                    "d": d,
                    "stub1": parts[5].strip().upper(),
                    "stub2": parts[6].strip().upper(),
                    "stub3": parts[7].strip().upper(),
                })

    if not atoms:
        raise ValueError(f"No real ATOM entries found in Rosetta .params file: {params_path}")

    real_names = {a["name"] for a in atoms}
    clean_bonds = []
    seen_pairs = set()
    for a1, a2, order in bonds:
        if a1 in real_names and a2 in real_names and a1 != a2:
            key = (a1, a2) if a1 < a2 else (a2, a1)
            if key not in seen_pairs:
                seen_pairs.add(key)
                clean_bonds.append((a1, a2, order))

    if name3 is None:
        name3 = os.path.splitext(os.path.basename(params_path))[0].upper()[:3]

    return {
        "path": os.path.abspath(params_path),
        "name3": name3,
        "is_polymer": res_type == "POLYMER",
        "lower_connect": lower_connect,
        "upper_connect": upper_connect,
        "atoms": atoms,
        "atom_by_name": {a["name"]: a for a in atoms},
        "bonds": clean_bonds,
        "icoor": icoor,
    }

def _build_missing_atoms_from_params(
    known_xyz_ang: dict[str, np.ndarray],
    params_data: dict,
) -> dict[str, np.ndarray]:
    """
    Build any missing atoms (typically ligand hydrogens) in 3D directly from Rosetta
    ICOOR_INTERNAL records while preserving exact PDB coordinates for all known atoms.
    """
    coords = {k: v.copy() for k, v in known_xyz_ang.items()}
    icoor_list = params_data["icoor"]
    if not icoor_list:
        return coords

    for _ in range(len(icoor_list) + 2):
        progressed = False
        for rec in icoor_list:
            ch = rec["child"]
            if ch in coords:
                continue
            s1, s2, s3 = rec["stub1"], rec["stub2"], rec["stub3"]
            if s1 in coords and s2 in coords and s3 in coords and s1 != ch and s2 != ch and s3 != ch:
                coords[ch] = _build_xyz_from_icoor(
                    rec["phi"], rec["theta"], rec["d"],
                    coords[s1], coords[s2], coords[s3],
                )
                progressed = True
            elif s1 in coords and s2 in coords and s3 == ch and s1 != ch and s2 != ch:
                v1 = coords[s1] - coords[s2]
                e1 = v1 / max(float(np.linalg.norm(v1)), 1e-10)
                trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                if abs(float(np.dot(e1, trial))) > 0.9:
                    trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                e3 = np.cross(e1, trial)
                e3 /= max(float(np.linalg.norm(e3)), 1e-10)
                e2 = np.cross(e3, e1)
                th = math.radians(rec["theta"])
                coords[ch] = coords[s1] + rec["d"] * (math.cos(th) * e1 + math.sin(th) * e2)
                progressed = True
        if not progressed:
            break

    return coords

def _is_bond_in_ring(u: str, v: str, adj: dict[str, list[str]]) -> bool:
    """Return True if edge (u, v) belongs to any cycle in undirected graph adj."""
    visited = {u}
    stack = [nbr for nbr in adj.get(u, []) if nbr != v]
    while stack:
        cur = stack.pop()
        if cur == v:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        for nbr in adj.get(cur, []):
            if nbr not in visited:
                stack.append(nbr)
    return False

def _params_to_rdkit_mol(params_data: dict, coords_ang_by_name: dict[str, np.ndarray]):
    """Construct an RDKit Mol (with 3D conformer, _pdb_name, and partial charges) from parsed .params data."""
    from rdkit import Chem

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    adj: dict[str, list[str]] = {a["name"]: [] for a in params_data["atoms"]}
    for a1, a2, _ in params_data["bonds"]:
        adj[a1].append(a2)
        adj[a2].append(a1)

    for a in params_data["atoms"]:
        elem = a["element"]
        try:
            rd_atom = Chem.Atom(elem)
        except Exception:
            rd_atom = Chem.Atom(6)
        rd_atom.SetNoImplicit(True)
        rd_atom.SetNumExplicitHs(0)
        rd_atom.SetProp("_pdb_name", a["name"])
        rd_atom.SetDoubleProp("_params_charge", float(a["charge"]))
        idx = rw.AddAtom(rd_atom)
        name_to_idx[a["name"]] = idx

    deloc_nonring_groups: dict[str, list[tuple[str, str]]] = {}

    for a1, a2, order_str in params_data["bonds"]:
        i1, i2 = name_to_idx[a1], name_to_idx[a2]
        if order_str in ("2", "DOUBLE"):
            btype = Chem.BondType.DOUBLE
        elif order_str in ("3", "TRIPLE"):
            btype = Chem.BondType.TRIPLE
        elif order_str in ("4", "ARO", "AROMATIC", "DELOCALIZED", "CARBOXY"):
            if _is_bond_in_ring(a1, a2, adj):
                btype = Chem.BondType.AROMATIC
            else:
                btype = Chem.BondType.SINGLE
                center = a1 if len(adj[a1]) >= len(adj[a2]) else a2
                leaf = a2 if center == a1 else a1
                deloc_nonring_groups.setdefault(center, []).append((center, leaf))
        else:
            btype = Chem.BondType.SINGLE

        rw.AddBond(i1, i2, btype)
        if btype == Chem.BondType.AROMATIC:
            rw.GetAtomWithIdx(i1).SetIsAromatic(True)
            rw.GetAtomWithIdx(i2).SetIsAromatic(True)

    for center, pairs in deloc_nonring_groups.items():
        c_idx = name_to_idx[center]
        c_atom = rw.GetAtomWithIdx(c_idx)
        c_sym = c_atom.GetSymbol()
        if c_sym in ("C", "N", "P", "S") and pairs:
            n_double = 2 if (c_sym == "S" and len(pairs) >= 2) else 1
            for k, (_, leaf) in enumerate(pairs):
                l_idx = name_to_idx[leaf]
                bond = rw.GetBondBetweenAtoms(c_idx, l_idx)
                if k < n_double and bond is not None:
                    bond.SetBondType(Chem.BondType.DOUBLE)

    for atom in rw.GetAtoms():
        sym = atom.GetSymbol()
        if atom.GetIsAromatic():
            if sym == "N" and atom.GetDegree() == 4:
                atom.SetFormalCharge(1)
            continue

        val_sum = sum(
            2 if b.GetBondType() == Chem.BondType.DOUBLE
            else (3 if b.GetBondType() == Chem.BondType.TRIPLE else 1)
            for b in atom.GetBonds()
        )
        if sym == "N":
            if val_sum == 4:
                atom.SetFormalCharge(1)
            elif val_sum == 5:
                for b in atom.GetBonds():
                    other = b.GetOtherAtom(atom)
                    if other.GetSymbol() == "O" and b.GetBondType() == Chem.BondType.DOUBLE and other.GetDegree() == 1:
                        b.SetBondType(Chem.BondType.SINGLE)
                        other.SetFormalCharge(-1)
                        atom.SetFormalCharge(1)
                        break
        elif sym == "O":
            if val_sum == 1:
                atom.SetFormalCharge(-1)
            elif val_sum == 3:
                atom.SetFormalCharge(1)
        elif sym == "S":
            if val_sum == 1:
                atom.SetFormalCharge(-1)
        elif sym == "B":
            if val_sum == 4:
                atom.SetFormalCharge(-1)

    mol = rw.GetMol()

    missing_coords = [a["name"] for a in params_data["atoms"] if a["name"] not in coords_ang_by_name]
    if missing_coords:
        raise ValueError(
            f"Could not resolve 3D coordinates for .params atom(s) in '{params_data['name3']}': "
            f"{', '.join(missing_coords)}. Verify PDB atom names match the .params file."
        )

    conf = Chem.Conformer(mol.GetNumAtoms())
    for a in params_data["atoms"]:
        idx = name_to_idx[a["name"]]
        xyz = coords_ang_by_name[a["name"]]
        conf.SetAtomPosition(idx, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol.AddConformer(conf, assignId=True)

    try:
        Chem.SanitizeMol(mol)
        sanitized = True
    except Exception:
        sanitized = False
        # Retry after charging 6-membered-ring aromatic N with degree 3 (e.g., pyridinium)
        try:
            mol_retry = Chem.RWMol(mol)
            mol_retry.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol_retry)
            ri = mol_retry.GetRingInfo()
            rings_6 = [set(r) for r in ri.AtomRings() if len(r) == 6]
            changed = False
            for a in mol_retry.GetAtoms():
                if a.GetIsAromatic() and a.GetSymbol() == "N" and a.GetDegree() == 3 and a.GetFormalCharge() == 0:
                    if any(a.GetIdx() in r for r in rings_6):
                        a.SetFormalCharge(1)
                        changed = True
            if changed:
                cand = mol_retry.GetMol()
                Chem.SanitizeMol(cand)
                mol = cand
                sanitized = True
        except Exception:
            pass
        if not sanitized:
            try:
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)
            except Exception:
                pass

    return mol, sanitized

def _assign_rosetta_atom_type(atom, mol) -> str:
    """
    Assign classic Rosetta fa_standard full-atom type matching molfile_to_params.py
    (100% compatible with ref2015 and all PyRosetta scorefunctions).
    """
    from rdkit import Chem

    sym = atom.GetSymbol()
    nbrs = list(atom.GetNeighbors())
    bonds = list(atom.GetBonds())

    def _is_saturated(a) -> bool:
        return all(
            (b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic())
            for b in a.GetBonds()
        )

    def _is_aro_c(a) -> bool:
        if a.GetSymbol() != "C":
            return False
        if a.GetIsAromatic():
            return True
        if _is_saturated(a):
            return False
        num_dbl_non_o = sum(
            1 for b in a.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() != "O"
        )
        return num_dbl_non_o >= 1

    if sym == "H":
        if any(n.GetSymbol() in ("N", "O", "S") for n in nbrs):
            return "Hpol"
        if any(_is_aro_c(n) for n in nbrs):
            return "Haro"
        return "Hapo"

    if sym == "C":
        if _is_saturated(atom):
            n_h = sum(1 for n in nbrs if n.GetSymbol() == "H")
            if n_h >= 3:
                return "CH3"
            if n_h == 2:
                return "CH2"
            if n_h == 1:
                return "CH1"
            return "CH0"
        num_dbl_non_o = 0
        num_aro_non_o = 0
        num_aro_n = 0
        for b in bonds:
            other_sym = b.GetOtherAtom(atom).GetSymbol()
            if b.GetIsAromatic() or b.GetBondType() == Chem.BondType.AROMATIC:
                if other_sym != "O":
                    num_aro_non_o += 1
                if other_sym == "N":
                    num_aro_n += 1
            elif b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
                if other_sym != "O":
                    num_dbl_non_o += 1
        if num_aro_non_o >= 2 or num_dbl_non_o >= 1:
            return "aroC"
        if num_aro_n >= 1 or any(n.GetSymbol() == "N" for n in nbrs):
            return "CNH2"
        return "COO"

    if sym == "N":
        n_h = sum(1 for n in nbrs if n.GetSymbol() == "H")
        heavy = sum(1 for n in nbrs if n.GetSymbol() != "H")
        if n_h >= 3:
            return "Nlys"
        if n_h == 2:
            return "NH2O"
        if n_h == 1:
            return "Ntrp"
        if heavy <= 2:
            return "Nhis"
        if heavy == 3 and _is_saturated(atom):
            return "Nhis"
        return "Npro"

    if sym == "O":
        n_h = sum(1 for n in nbrs if n.GetSymbol() == "H")
        heavy = sum(1 for n in nbrs if n.GetSymbol() != "H")
        if _is_saturated(atom):
            if n_h >= 1:
                return "OH"
            if heavy >= 2:
                return "Oaro"
            return "OOC"
        if n_h >= 1:
            return "OH"
        if any(n.GetSymbol() == "N" for n in nbrs):
            return "ONH2"
        for n in nbrs:
            if n.GetSymbol() == "C" and any(nn.GetSymbol() == "N" for nn in n.GetNeighbors()):
                return "ONH2"
        return "OOC"

    direct = {
        "S": "S", "P": "Phos", "F": "F", "Cl": "Cl", "Br": "Br", "I": "I",
        "B": "Bsp2", "Se": "S", "Si": "CH1",
        "Na": "Na1p", "K": "K1p", "Mg": "Mg2p", "Ca": "Ca2p", "Zn": "Zn2p",
        "Fe": "Fe3p", "Mn": "Mn2p", "Co": "Co2p", "Cu": "Cu2p", "Ni": "Ni2p",
    }
    return direct.get(sym, "CH1")

def _kabsch_proper_max_error(p_ref: np.ndarray, q_test: np.ndarray) -> float:
    """Compute max atomic deviation (Angstrom) after optimal PROPER (det=+1) Kabsch superposition."""
    if len(p_ref) <= 1:
        return 0.0
    p_c = p_ref - p_ref.mean(axis=0)
    q_c = q_test - q_test.mean(axis=0)
    H = q_c.T @ p_c
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if float(np.linalg.det(Vt.T @ U.T)) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    q_aligned = q_c @ R.T
    return float(np.linalg.norm(p_c - q_aligned, axis=1).max())

def _verify_icoor_roundtrip(
    icoor_rows: list[dict],
    coords_ang: dict[str, np.ndarray],
) -> float:
    """
    Reconstruct all 3D coordinates strictly from ICOOR_INTERNAL rows using Rosetta's
    stub geometry and return the max atomic error (Angstrom) after proper Kabsch alignment.
    """
    if not icoor_rows:
        return float("inf")

    rebuilt: dict[str, np.ndarray] = {}

    for idx, rec in enumerate(icoor_rows):
        ch = rec["child"]
        s1, s2, s3 = rec["stub1"], rec["stub2"], rec["stub3"]

        if idx == 0:
            rebuilt[ch] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        elif idx == 1:
            rebuilt[ch] = np.array([rec["d"], 0.0, 0.0], dtype=np.float64)
        elif idx == 2 and s1 in rebuilt and s2 in rebuilt:
            v1 = rebuilt[s1] - rebuilt[s2]
            n1 = float(np.linalg.norm(v1))
            e1 = v1 / max(n1, 1e-10)
            trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(e1, trial))) > 0.9:
                trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            e3 = np.cross(e1, trial)
            e3 /= max(float(np.linalg.norm(e3)), 1e-10)
            e2 = np.cross(e3, e1)
            th = math.radians(rec["theta"])
            rebuilt[ch] = rebuilt[s1] + rec["d"] * (math.cos(th) * e1 + math.sin(th) * e2)
        elif s1 in rebuilt and s2 in rebuilt and s3 in rebuilt:
            rebuilt[ch] = _build_xyz_from_icoor(
                rec["phi"], rec["theta"], rec["d"],
                rebuilt[s1], rebuilt[s2], rebuilt[s3],
            )
        else:
            return float("inf")

    common = [name for name in coords_ang if name in rebuilt]
    if len(common) != len(coords_ang):
        return float("inf")
    if len(common) <= 1:
        return 0.0
    if len(common) == 2:
        d_ref = float(np.linalg.norm(coords_ang[common[0]] - coords_ang[common[1]]))
        d_reb = float(np.linalg.norm(rebuilt[common[0]] - rebuilt[common[1]]))
        return abs(d_ref - d_reb)

    p_ref = np.array([coords_ang[n] for n in common], dtype=np.float64)
    q_reb = np.array([rebuilt[n] for n in common], dtype=np.float64)
    return _kabsch_proper_max_error(p_ref, q_reb)

def _compute_ligand_partial_charges(
    mol,
    preferred_charges: dict[int, float] | None = None,
) -> list[float]:
    """
    Compute clean per-atom partial charges summing to the integer net formal charge:
      1. Preferred charges (e.g. GAFF2 AM1-BCC or input .params)
      2. Stored _params_charge atom properties
      3. RDKit Gasteiger partial charges
      4. ROSETTA_STD_CHARGES fallback by Rosetta fa_standard atom type
    """
    from rdkit.Chem import AllChem

    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return []

    net_formal = float(sum(a.GetFormalCharge() for a in mol.GetAtoms()))
    charges: list[float] | None = None
    from_external = False

    if preferred_charges and len(preferred_charges) == n_atoms:
        cand = [float(preferred_charges[i]) for i in range(n_atoms)]
        if all(math.isfinite(q) for q in cand):
            charges = cand
            from_external = True

    if charges is None and all(mol.GetAtomWithIdx(i).HasProp("_params_charge") for i in range(n_atoms)):
        cand = [float(mol.GetAtomWithIdx(i).GetDoubleProp("_params_charge")) for i in range(n_atoms)]
        if all(math.isfinite(q) for q in cand):
            charges = cand
            from_external = True

    if charges is None:
        try:
            mol_copy = type(mol)(mol)
            AllChem.ComputeGasteigerCharges(mol_copy)
            cand = [float(mol_copy.GetAtomWithIdx(i).GetDoubleProp("_GasteigerCharge")) for i in range(n_atoms)]
            if all(math.isfinite(q) for q in cand):
                charges = cand
        except Exception:
            charges = None

    if charges is None:
        charges = [
            float(ROSETTA_STD_CHARGES.get(_assign_rosetta_atom_type(mol.GetAtomWithIdx(i), mol), 0.0))
            for i in range(n_atoms)
        ]

    target_net = float(round(sum(charges))) if from_external else float(round(net_formal))
    drift = target_net - sum(charges)
    if abs(drift) > 1e-6:
        corr = drift / n_atoms
        charges = [q + corr for q in charges]

    return charges

def _is_collinear(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, tol_deg: float = 10.0) -> bool:
    """Return True if angle(p1-p2-p3) is within tol_deg of 0 or 180 degrees."""
    v1 = p1 - p2
    v2 = p3 - p2
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return True
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    ang = math.degrees(math.acos(cos_a))
    return ang < tol_deg or ang > (180.0 - tol_deg)

def _find_rotatable_chis(
    mol,
    parent_map: dict[int, int] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Identify heavy-atom rotatable single bonds (a-b-c-d) oriented along the ICOOR spanning tree."""
    from rdkit import Chem

    chis: list[tuple[int, int, int, int]] = []
    conf = mol.GetConformer() if mol.GetNumConformers() > 0 else None

    def _is_valid_chi(a_i: int, b_i: int, c_i: int, d_i: int) -> bool:
        if conf is None:
            return True
        pts = [
            np.array([p.x, p.y, p.z], dtype=np.float64)
            for p in (conf.GetAtomPosition(k) for k in (a_i, b_i, c_i, d_i))
        ]
        return not (
            _is_collinear(pts[0], pts[1], pts[2], tol_deg=5.0)
            or _is_collinear(pts[1], pts[2], pts[3], tol_deg=5.0)
        )

    def _is_amide_bond(a1, a2) -> bool:
        for c_at, n_at in ((a1, a2), (a2, a1)):
            if c_at.GetSymbol() == "C" and n_at.GetSymbol() == "N":
                for b in c_at.GetBonds():
                    if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c_at).GetSymbol() == "O":
                        return True
        return False

    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetIsAromatic() or bond.IsInRing():
            continue
        u = bond.GetBeginAtom()
        v = bond.GetEndAtom()
        if u.GetSymbol() == "H" or v.GetSymbol() == "H":
            continue
        if _is_amide_bond(u, v):
            continue

        u_idx, v_idx = u.GetIdx(), v.GetIdx()
        if parent_map is not None:
            if parent_map.get(v_idx) == u_idx:
                b_idx, c_idx = u_idx, v_idx
            elif parent_map.get(u_idx) == v_idx:
                b_idx, c_idx = v_idx, u_idx
            else:
                continue

            a_idx = parent_map.get(b_idx)
            if a_idx is None or mol.GetBondBetweenAtoms(a_idx, b_idx) is None:
                continue

            d_cands = [
                n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors()
                if parent_map.get(n.GetIdx()) == c_idx and n.GetSymbol() != "H"
            ]
            chosen_d = next((d_i for d_i in d_cands if _is_valid_chi(a_idx, b_idx, c_idx, d_i)), None)
            if chosen_d is not None:
                chis.append((a_idx, b_idx, c_idx, chosen_d))
        else:
            u_heavy = [n.GetIdx() for n in u.GetNeighbors() if n.GetIdx() != v_idx and n.GetSymbol() != "H"]
            v_heavy = [n.GetIdx() for n in v.GetNeighbors() if n.GetIdx() != u_idx and n.GetSymbol() != "H"]
            chosen = next(
                ((a_i, u_idx, v_idx, d_i) for a_i in u_heavy for d_i in v_heavy if _is_valid_chi(a_i, u_idx, v_idx, d_i)),
                None,
            )
            if chosen is not None:
                chis.append(chosen)
    return chis

def generate_rosetta_params(
    mol,
    resname: str,
    output_path: str,
    charges_by_idx: dict[int, float] | None = None,
    polymer_connects: dict | None = None,
) -> tuple[str, float]:
    """
    Generate a self-contained, ref2015-compatible Rosetta .params file from a 3D protonated
    RDKit Mol (with _pdb_name properties on all atoms) and verify ICOOR geometry round-trip.
    """
    from rdkit import Chem

    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        raise ValueError(f"Cannot generate .params for empty ligand '{resname}'.")

    conf = mol.GetConformer()
    atom_names: list[str] = []
    coords_by_idx: dict[int, np.ndarray] = {}
    coords_by_name: dict[str, np.ndarray] = {}
    used_names: set[str] = set()

    for i in range(n_atoms):
        atom = mol.GetAtomWithIdx(i)
        if atom.HasProp("_pdb_name"):
            aname = atom.GetProp("_pdb_name").strip().upper()[:4]
        else:
            aname = _make_unique_pdb_atom_name(atom.GetSymbol(), used_names)
        if aname in used_names:
            aname = _make_unique_pdb_atom_name(atom.GetSymbol(), used_names)
        used_names.add(aname)
        atom_names.append(aname)

        pt = conf.GetAtomPosition(i)
        xyz = np.array([pt.x, pt.y, pt.z], dtype=np.float64)
        coords_by_idx[i] = xyz
        coords_by_name[aname] = xyz

    ros_types = [_assign_rosetta_atom_type(mol.GetAtomWithIdx(i), mol) for i in range(n_atoms)]
    charges = _compute_ligand_partial_charges(mol, preferred_charges=charges_by_idx)

    heavy_indices = [i for i in range(n_atoms) if mol.GetAtomWithIdx(i).GetSymbol() != "H"]
    cand_nbrs = heavy_indices if heavy_indices else list(range(n_atoms))
    all_xyz = np.array([coords_by_idx[i] for i in range(n_atoms)], dtype=np.float64)
    nbr_idx = min(
        cand_nbrs,
        key=lambda idx: float(np.linalg.norm(all_xyz - coords_by_idx[idx], axis=1).max()),
    )
    nbr_radius = float(np.linalg.norm(all_xyz - coords_by_idx[nbr_idx], axis=1).max())

    adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)
    for i in adj:
        adj[i].sort(key=lambda j: (1 if mol.GetAtomWithIdx(j).GetSymbol() == "H" else 0, j))

    root_triple: tuple[int, int, int] | None = None
    center_order = sorted(
        cand_nbrs,
        key=lambda i: float(np.linalg.norm(coords_by_idx[i] - coords_by_idx[nbr_idx])),
    )
    for r1 in center_order:
        nbrs_r1 = adj[r1]
        for r0 in nbrs_r1:
            for r2 in nbrs_r1:
                if r2 == r0:
                    continue
                if not _is_collinear(coords_by_idx[r0], coords_by_idx[r1], coords_by_idx[r2], tol_deg=15.0):
                    if mol.GetAtomWithIdx(r0).GetSymbol() != "H" and mol.GetAtomWithIdx(r2).GetSymbol() != "H":
                        root_triple = (r0, r1, r2)
                        break
            if root_triple is not None:
                break
        if root_triple is not None:
            break

    if root_triple is None and n_atoms >= 3:
        for r1 in range(n_atoms):
            for r0 in adj[r1]:
                for r2 in adj[r1]:
                    if r2 != r0 and not _is_collinear(coords_by_idx[r0], coords_by_idx[r1], coords_by_idx[r2], tol_deg=5.0):
                        root_triple = (r0, r1, r2)
                        break
                if root_triple is not None:
                    break
            if root_triple is not None:
                break

    if root_triple is None and n_atoms >= 3:
        r0 = center_order[0]
        r1 = adj[r0][0] if adj[r0] else (1 if r0 == 0 else 0)
        rest = [i for i in range(n_atoms) if i not in (r0, r1)]
        r2 = max(
            rest,
            key=lambda i: float(np.linalg.norm(
                np.cross(coords_by_idx[r1] - coords_by_idx[r0], coords_by_idx[i] - coords_by_idx[r1])
            )),
        )
        root_triple = (r0, r1, r2)

    icoor_rows: list[dict] = []
    placed: list[int] = []
    placed_set: set[int] = set()
    parent_map: dict[int, int] = {}
    bridge_bonds: list[tuple[int, int]] = []

    if n_atoms == 1:
        n0 = atom_names[0]
        icoor_rows.append({"child": n0, "phi": 0.0, "theta": 0.0, "d": 0.0, "stub1": n0, "stub2": n0, "stub3": n0})
        placed = [0]
        placed_set = {0}
    elif n_atoms == 2:
        n0, n1 = atom_names[0], atom_names[1]
        d01 = float(np.linalg.norm(coords_by_idx[1] - coords_by_idx[0]))
        icoor_rows.append({"child": n0, "phi": 0.0, "theta": 0.0, "d": 0.0, "stub1": n0, "stub2": n1, "stub3": n1})
        icoor_rows.append({"child": n1, "phi": 0.0, "theta": 180.0, "d": d01, "stub1": n0, "stub2": n1, "stub3": n1})
        placed = [0, 1]
        placed_set = {0, 1}
    else:
        assert root_triple is not None
        r0, r1, r2 = root_triple
        n0, n1, n2 = atom_names[r0], atom_names[r1], atom_names[r2]
        d01 = float(np.linalg.norm(coords_by_idx[r1] - coords_by_idx[r0]))
        _, th2, d12 = _calc_icoor(coords_by_idx[r2], coords_by_idx[r1], coords_by_idx[r0], coords_by_idx[r2], is_stub_def=True)

        icoor_rows.append({"child": n0, "phi": 0.0, "theta": 0.0, "d": 0.0, "stub1": n0, "stub2": n1, "stub3": n2})
        icoor_rows.append({"child": n1, "phi": 0.0, "theta": 180.0, "d": d01, "stub1": n0, "stub2": n1, "stub3": n2})
        icoor_rows.append({"child": n2, "phi": 0.0, "theta": th2, "d": d12, "stub1": n1, "stub2": n0, "stub3": n2})

        placed = [r0, r1, r2]
        placed_set = {r0, r1, r2}
        parent_map[r1] = r0
        parent_map[r2] = r1

        queue = [r0, r1, r2]
        while len(placed_set) < n_atoms:
            if not queue:
                unplaced = [i for i in range(n_atoms) if i not in placed_set]
                best_u, best_p = min(
                    ((u, p) for u in unplaced for p in placed),
                    key=lambda up: float(np.linalg.norm(coords_by_idx[up[0]] - coords_by_idx[up[1]])),
                )
                parent_map[best_u] = best_p
                bridge_bonds.append((best_u, best_p))
                queue.append(best_u)
                s1 = best_p
                placed_nbrs_s1 = [x for x in adj[s1] if x in placed_set and x != s1]
                s2 = parent_map.get(s1) if parent_map.get(s1) in placed_set else (placed_nbrs_s1[0] if placed_nbrs_s1 else next(x for x in placed if x != s1))
                s3_cands = [x for x in placed if x not in (s1, s2)]
                s3 = max(
                    s3_cands,
                    key=lambda x: float(np.linalg.norm(np.cross(coords_by_idx[s1] - coords_by_idx[s2], coords_by_idx[x] - coords_by_idx[s2]))),
                )
                phi, th, d = _calc_icoor(coords_by_idx[best_u], coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[s3])
                icoor_rows.append({
                    "child": atom_names[best_u],
                    "phi": phi, "theta": th, "d": d,
                    "stub1": atom_names[s1], "stub2": atom_names[s2], "stub3": atom_names[s3],
                })
                placed.append(best_u)
                placed_set.add(best_u)
                continue

            cur = queue.pop(0)
            for child in adj[cur]:
                if child in placed_set:
                    continue
                s1 = cur
                parent_map[child] = s1

                s2_cands: list[int] = []
                if s1 in parent_map and parent_map[s1] in placed_set and parent_map[s1] != s1:
                    s2_cands.append(parent_map[s1])
                for nb in adj[s1]:
                    if nb in placed_set and nb != s1 and nb not in s2_cands:
                        s2_cands.append(nb)
                for p in placed:
                    if p != s1 and p not in s2_cands:
                        s2_cands.append(p)
                s2 = s2_cands[0]

                s3_cands: list[int] = []
                if s2 in parent_map and parent_map[s2] in placed_set and parent_map[s2] not in (s1, s2):
                    s3_cands.append(parent_map[s2])
                for nb in adj[s2]:
                    if nb in placed_set and nb not in (s1, s2) and nb not in s3_cands:
                        s3_cands.append(nb)
                for nb in adj[s1]:
                    if nb in placed_set and nb not in (s1, s2) and nb not in s3_cands:
                        s3_cands.append(nb)
                for p in placed:
                    if p not in (s1, s2) and p not in s3_cands:
                        s3_cands.append(p)

                s3 = next(
                    (c for c in s3_cands if not _is_collinear(coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[c], tol_deg=5.0)),
                    max(
                        s3_cands,
                        key=lambda c: float(np.linalg.norm(
                            np.cross(coords_by_idx[s1] - coords_by_idx[s2], coords_by_idx[c] - coords_by_idx[s2])
                        )),
                    ),
                )

                phi, th, d = _calc_icoor(coords_by_idx[child], coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[s3])
                icoor_rows.append({
                    "child": atom_names[child],
                    "phi": phi, "theta": th, "d": d,
                    "stub1": atom_names[s1], "stub2": atom_names[s2], "stub3": atom_names[s3],
                })
                placed.append(child)
                placed_set.add(child)
                queue.append(child)

    roundtrip_err = _verify_icoor_roundtrip(icoor_rows, coords_by_name)
    is_polymer = bool(polymer_connects)
    # Omit CHI torsions for fixed polymer chromophores so PyRosetta packer/rotamers never disturb them
    chis = [] if is_polymer else _find_rotatable_chis(mol, parent_map=parent_map)

    name_to_idx = {aname: i for i, aname in enumerate(atom_names)}

    def _append_polymer_stub_icoor(tag_name: str, anchor_name: str | None, ext_xyz: np.ndarray | None) -> None:
        if not anchor_name or ext_xyz is None or anchor_name not in name_to_idx:
            return
        s1 = name_to_idx[anchor_name]
        s2_cands = [nb for nb in adj[s1] if mol.GetAtomWithIdx(nb).GetSymbol() != "H"] + [
            nb for nb in adj[s1] if mol.GetAtomWithIdx(nb).GetSymbol() == "H"
        ]
        if not s2_cands:
            s2_cands = [p for p in placed if p != s1]
        if not s2_cands:
            return
        s2 = s2_cands[0]
        s3_cands = [nb for nb in adj[s2] if nb not in (s1, s2)] + [
            nb for nb in adj[s1] if nb not in (s1, s2)
        ] + [p for p in placed if p not in (s1, s2)]
        if not s3_cands:
            return
        s3 = next(
            (c for c in s3_cands if not _is_collinear(coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[c], tol_deg=5.0)),
            max(
                s3_cands,
                key=lambda c: float(np.linalg.norm(
                    np.cross(coords_by_idx[s1] - coords_by_idx[s2], coords_by_idx[c] - coords_by_idx[s2])
                )),
            ),
        )
        phi, th, d = _calc_icoor(ext_xyz, coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[s3])
        icoor_rows.append({
            "child": tag_name,
            "phi": phi, "theta": th, "d": d,
            "stub1": atom_names[s1], "stub2": atom_names[s2], "stub3": atom_names[s3],
        })

    if is_polymer and polymer_connects:
        _append_polymer_stub_icoor("LOWER", polymer_connects.get("lower_atom"), polymer_connects.get("lower_xyz"))
        _append_polymer_stub_icoor("UPPER", polymer_connects.get("upper_atom"), polymer_connects.get("upper_xyz"))

    lines = [
        f"NAME {resname}",
        f"IO_STRING {resname:>3s} {'X' if is_polymer else 'Z'}",
        f"TYPE {'POLYMER' if is_polymer else 'LIGAND'}",
        "AA UNK",
    ]
    for i in range(n_atoms):
        aname = atom_names[i]
        rtype = ros_types[i]
        q = charges[i]
        lines.append(f"ATOM {aname:<4s} {rtype:<5s} X    {q:8.4f}")

    for b in mol.GetBonds():
        n_u = atom_names[b.GetBeginAtomIdx()]
        n_v = atom_names[b.GetEndAtomIdx()]
        if b.GetIsAromatic() or b.GetBondType() == Chem.BondType.AROMATIC:
            order = "4"
        elif b.GetBondType() == Chem.BondType.DOUBLE:
            order = "2"
        elif b.GetBondType() == Chem.BondType.TRIPLE:
            order = "3"
        else:
            order = "1"
        lines.append(f"BOND_TYPE {n_u:<4s} {n_v:<4s} {order}")

    for u_idx, v_idx in bridge_bonds:
        lines.append(f"BOND_TYPE {atom_names[u_idx]:<4s} {atom_names[v_idx]:<4s} 1")

    if is_polymer and polymer_connects:
        low_a = polymer_connects.get("lower_atom")
        up_a = polymer_connects.get("upper_atom")
        if low_a in name_to_idx:
            lines.append(f"LOWER_CONNECT {low_a}")
        if up_a in name_to_idx:
            lines.append(f"UPPER_CONNECT {up_a}")
        lines.append("PROPERTIES POLYMER ACHIRAL_BACKBONE")
        if low_a in name_to_idx and up_a in name_to_idx:
            from collections import deque

            q = deque([[name_to_idx[low_a]]])
            seen_mc = {name_to_idx[low_a]}
            mc_path = None
            target_idx = name_to_idx[up_a]
            while q:
                path = q.popleft()
                if path[-1] == target_idx:
                    mc_path = path
                    break
                for nb in adj[path[-1]]:
                    if nb not in seen_mc and mol.GetAtomWithIdx(nb).GetSymbol() != "H":
                        seen_mc.add(nb)
                        q.append(path + [nb])
            if mc_path:
                lines.append("MAINCHAIN_ATOMS " + " ".join(atom_names[idx] for idx in mc_path))

    for chi_i, (a, b, c, d) in enumerate(chis, start=1):
        lines.append(
            f"CHI {chi_i:d} {atom_names[a]:<4s} {atom_names[b]:<4s} {atom_names[c]:<4s} {atom_names[d]:<4s}"
        )

    lines.append(f"NBR_ATOM {atom_names[nbr_idx]}")
    lines.append(f"NBR_RADIUS {nbr_radius:.6f}")

    for rec in icoor_rows:
        lines.append(
            f"ICOOR_INTERNAL {rec['child']:<6s} "
            f"{rec['phi']:11.6f} {rec['theta']:11.6f} {rec['d']:10.6f} "
            f"{rec['stub1']:<4s} {rec['stub2']:<4s} {rec['stub3']:<4s}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return output_path, roundtrip_err

def fetch_ccd_template_mol(resname: str):
    """Fetch official RCSB CCD ideal SDF template for a 3-letter ligand code (returns RDKit Mol or None)."""
    from rdkit import Chem

    url = f"https://files.rcsb.org/ligands/download/{resname.upper()}_ideal.sdf"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "OpenMM-Solvate/4.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            sdf_text = resp.read().decode("utf-8")
        return Chem.MolFromMolBlock(sdf_text, removeHs=True, sanitize=True)
    except Exception:
        return None

def _sync_ligand_topology_from_mols(
    modeller: app.Modeller,
    resolved_mols_by_res_index: dict[int, "Chem.Mol"],
) -> tuple[app.Modeller, int, int]:
    """
    Synchronize ligand residues in an OpenMM Modeller against resolved 3D RDKit Mols:
      1. Inject any missing ligand hydrogens (or .params-built atoms) with exact 3D coordinates.
      2. Ensure intra-ligand covalent bonds in OpenMM Topology match the RDKit molecular graph.
    """
    if not resolved_mols_by_res_index:
        return modeller, 0, 0

    old_top = modeller.topology
    old_pos_nm = [
        np.array([p.x, p.y, p.z], dtype=np.float64)
        for p in modeller.positions.value_in_unit(unit.nanometers)
    ]

    new_top = app.Topology()
    new_top.setPeriodicBoxVectors(old_top.getPeriodicBoxVectors())
    new_pos_nm: list[np.ndarray] = []
    old_to_new_atom: dict[app.Atom, app.Atom] = {}
    extra_bonds: list[tuple[app.Atom, app.Atom]] = []
    replaced_res_indices = set(resolved_mols_by_res_index.keys())
    added_atoms_count = 0
    added_bonds_count = 0

    for chain in old_top.chains():
        new_chain = new_top.addChain(chain.id)
        for res in chain.residues():
            new_res = new_top.addResidue(res.name, new_chain, res.id, res.insertionCode)
            if res.index not in resolved_mols_by_res_index:
                for atom in res.atoms():
                    new_atom = new_top.addAtom(atom.name, atom.element, new_res)
                    old_to_new_atom[atom] = new_atom
                    new_pos_nm.append(old_pos_nm[atom.index])
                continue

            mol = resolved_mols_by_res_index[res.index]
            conf = mol.GetConformer()
            old_atoms_by_name = {a.name.strip().upper(): a for a in res.atoms()}
            rd_idx_to_new_atom: dict[int, app.Atom] = {}
            used_names = set(old_atoms_by_name.keys())

            for rd_idx in range(mol.GetNumAtoms()):
                rd_atom = mol.GetAtomWithIdx(rd_idx)
                sym = rd_atom.GetSymbol()
                if rd_atom.HasProp("_pdb_name"):
                    aname = rd_atom.GetProp("_pdb_name").strip().upper()[:4]
                else:
                    aname = _make_unique_pdb_atom_name(sym, used_names)
                    rd_atom.SetProp("_pdb_name", aname)

                is_new_h = rd_atom.HasProp("_newly_added_h") and rd_atom.GetBoolProp("_newly_added_h")
                if aname in old_atoms_by_name and not is_new_h:
                    old_a = old_atoms_by_name[aname]
                    elem = old_a.element if old_a.element is not None else app.Element.getBySymbol(sym)
                    new_a = new_top.addAtom(aname, elem, new_res)
                    old_to_new_atom[old_a] = new_a
                    new_pos_nm.append(old_pos_nm[old_a.index])
                else:
                    try:
                        elem = app.Element.getBySymbol(sym)
                    except Exception:
                        elem = app.element.hydrogen if sym == "H" else app.element.carbon
                    new_a = new_top.addAtom(aname, elem, new_res)
                    pt = conf.GetAtomPosition(rd_idx)
                    new_pos_nm.append(np.array([pt.x, pt.y, pt.z], dtype=np.float64) * 0.1)
                    added_atoms_count += 1
                rd_idx_to_new_atom[rd_idx] = new_a

            for b in mol.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                extra_bonds.append((rd_idx_to_new_atom[u], rd_idx_to_new_atom[v]))
                added_bonds_count += 1

    for a1, a2 in old_top.bonds():
        if a1.residue.index in replaced_res_indices and a2.residue.index == a1.residue.index:
            continue
        if a1 in old_to_new_atom and a2 in old_to_new_atom:
            new_top.addBond(old_to_new_atom[a1], old_to_new_atom[a2])

    for a1, a2 in extra_bonds:
        new_top.addBond(a1, a2)

    quant_pos = [mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in new_pos_nm] * unit.nanometers
    return app.Modeller(new_top, quant_pos), added_atoms_count, added_bonds_count

def _extract_charges_from_ffxml(ffxml_str: str, atom_names: list[str]) -> dict[int, float] | None:
    """Parse per-atom partial charges from a GAFFTemplateGenerator XML string (by name or order)."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(ffxml_str)
    except Exception:
        return None

    name_to_q: dict[str, float] = {}
    ordered_q: list[float] = []
    type_to_q: dict[str, float] = {}

    nb = root.find("NonbondedForce")
    if nb is not None:
        for atom_el in nb.findall("Atom"):
            t = atom_el.attrib.get("type")
            q = atom_el.attrib.get("charge")
            if t and q is not None:
                try:
                    type_to_q[t] = float(q)
                except ValueError:
                    pass

    residues_el = root.find("Residues")
    if residues_el is not None:
        res_el = residues_el.find("Residue")
        if res_el is not None:
            for atom_el in res_el.findall("Atom"):
                aname = atom_el.attrib.get("name", "").strip().upper()
                q_str = atom_el.attrib.get("charge")
                t_str = atom_el.attrib.get("type", "")
                q_val = None
                if q_str is not None:
                    try:
                        q_val = float(q_str)
                    except ValueError:
                        q_val = None
                elif t_str in type_to_q:
                    q_val = type_to_q[t_str]
                if q_val is not None:
                    name_to_q[aname] = q_val
                    ordered_q.append(q_val)

    if all(aname in name_to_q for aname in atom_names):
        return {i: name_to_q[aname] for i, aname in enumerate(atom_names)}

    if len(ordered_q) == len(atom_names):
        return {i: ordered_q[i] for i in range(len(atom_names))}

    return None

def _get_nonbonded_14_scales(forcefield: app.ForceField) -> tuple[float, float]:
    """Read exact coulomb14scale and lj14scale from the already-loaded OpenMM ForceField."""
    for gen in forcefield.getGenerators():
        if hasattr(gen, "coulomb14scale") and hasattr(gen, "lj14scale"):
            return float(gen.coulomb14scale), float(gen.lj14scale)
    return 0.8333333333333334, 0.5

def _assign_bond_orders_polymer_aware(tmpl, heavy_mol, is_polymer: bool):
    """Assign bond orders from CCD/SMILES template; auto-strip leaving carboxylic OXT for backbone chromophores."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    try:
        return AllChem.AssignBondOrdersFromTemplate(tmpl, heavy_mol)
    except Exception:
        if not is_polymer or tmpl.GetNumHeavyAtoms() != heavy_mol.GetNumHeavyAtoms() + 1:
            raise

    oxt_candidates = []
    for atom in tmpl.GetAtoms():
        if atom.GetSymbol() != "O" or atom.GetDegree() != 1:
            continue
        b = atom.GetBonds()[0]
        if b.GetBondType() != Chem.BondType.SINGLE:
            continue
        nbr = b.GetOtherAtom(atom)
        if nbr.GetSymbol() != "C":
            continue
        has_carbonyl_o = any(
            nb.GetIdx() != atom.GetIdx()
            and nb.GetSymbol() == "O"
            and tmpl.GetBondBetweenAtoms(nbr.GetIdx(), nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
            for nb in nbr.GetNeighbors()
        )
        if has_carbonyl_o:
            oxt_candidates.append(atom.GetIdx())

    last_exc = None
    for oxt_idx in oxt_candidates:
        rw = Chem.RWMol(tmpl)
        rw.RemoveAtom(oxt_idx)
        cand = rw.GetMol()
        try:
            Chem.SanitizeMol(cand)
            return AllChem.AssignBondOrdersFromTemplate(cand, heavy_mol)
        except Exception as exc:
            last_exc = exc
    raise ValueError(f"Template match failed after stripping leaving OXT ({last_exc})")


def _adjust_ptm_protonation_ph74(mol, resname: str, poly_conn: dict | None):
    """Apply physiological pH 7.4 formal charges to native PTM sidechains (and free termini) before AddHs."""
    from rdkit import Chem

    rw = Chem.RWMol(mol)
    changed = False

    if resname in ("SEP", "TPO", "PTR"):
        for atom in rw.GetAtoms():
            if atom.GetSymbol() == "O" and atom.GetDegree() == 1 and atom.GetFormalCharge() == 0:
                b = atom.GetBonds()[0]
                if b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtom(atom).GetSymbol() == "P":
                    atom.SetFormalCharge(-1)
                    changed = True
    elif resname in ("MLZ", "MLY", "M3L"):
        for atom in rw.GetAtoms():
            if (
                atom.GetSymbol() == "N"
                and atom.HasProp("_pdb_name")
                and atom.GetProp("_pdb_name") == "NZ"
                and atom.GetFormalCharge() == 0
            ):
                atom.SetFormalCharge(1)
                changed = True

    if poly_conn is not None:
        if poly_conn.get("lower_atom") is None:
            for atom in rw.GetAtoms():
                if (
                    atom.GetSymbol() == "N"
                    and atom.HasProp("_pdb_name")
                    and atom.GetProp("_pdb_name") == "N"
                    and atom.GetFormalCharge() == 0
                ):
                    atom.SetFormalCharge(1)
                    changed = True
        if poly_conn.get("upper_atom") is None:
            for atom in rw.GetAtoms():
                if (
                    atom.GetSymbol() == "O"
                    and atom.GetDegree() == 1
                    and atom.HasProp("_pdb_name")
                    and atom.GetProp("_pdb_name") == "OXT"
                    and atom.GetFormalCharge() == 0
                ):
                    b = atom.GetBonds()[0]
                    if b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtom(atom).GetSymbol() == "C":
                        atom.SetFormalCharge(-1)
                        changed = True

    if not changed:
        return mol
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return mol
    
def _add_hs_with_polymer_caps(mol, polymer_connects: dict):
    """
    Temporarily cap LOWER_CONNECT (C at prev.C) and UPPER_CONNECT (N at next.N) during AddHs
    and Gasteiger charge calculation so amide/acylimine connectors get exact valence and clash-free H's.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    rw = Chem.RWMol(mol)
    conf = rw.GetConformer()
    name_to_idx = {
        rw.GetAtomWithIdx(i).GetProp("_pdb_name"): i
        for i in range(rw.GetNumAtoms())
        if rw.GetAtomWithIdx(i).HasProp("_pdb_name")
    }

    lower_name = polymer_connects.get("lower_atom")
    lower_xyz = polymer_connects.get("lower_xyz")
    if lower_name in name_to_idx and lower_xyz is not None:
        cap_c = Chem.Atom(6)
        cap_c.SetBoolProp("_temp_poly_cap", True)
        c_idx = rw.AddAtom(cap_c)
        conf.SetAtomPosition(c_idx, (float(lower_xyz[0]), float(lower_xyz[1]), float(lower_xyz[2])))
        rw.AddBond(name_to_idx[lower_name], c_idx, Chem.BondType.SINGLE)

    upper_name = polymer_connects.get("upper_atom")
    upper_xyz = polymer_connects.get("upper_xyz")
    if upper_name in name_to_idx and upper_xyz is not None:
        cap_n = Chem.Atom(7)
        cap_n.SetBoolProp("_temp_poly_cap", True)
        n_idx = rw.AddAtom(cap_n)
        conf.SetAtomPosition(n_idx, (float(upper_xyz[0]), float(upper_xyz[1]), float(upper_xyz[2])))
        rw.AddBond(name_to_idx[upper_name], n_idx, Chem.BondType.SINGLE)

    capped = rw.GetMol()
    try:
        Chem.SanitizeMol(capped)
    except Exception:
        capped.UpdatePropertyCache(strict=False)
    capped_h = Chem.AddHs(capped, addCoords=True)

    to_remove = set()
    for i in range(capped_h.GetNumAtoms()):
        a = capped_h.GetAtomWithIdx(i)
        if a.HasProp("_temp_poly_cap") and a.GetBoolProp("_temp_poly_cap"):
            to_remove.add(i)
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "H":
                    to_remove.add(nb.GetIdx())

    real_indices = [i for i in range(capped_h.GetNumAtoms()) if i not in to_remove]
    try:
        AllChem.ComputeGasteigerCharges(capped_h)
        raw_q = [float(capped_h.GetAtomWithIdx(i).GetDoubleProp("_GasteigerCharge")) for i in real_indices]
        if raw_q and all(math.isfinite(q) for q in raw_q):
            target_net = float(sum(capped_h.GetAtomWithIdx(i).GetFormalCharge() for i in real_indices))
            corr = (target_net - sum(raw_q)) / len(real_indices)
            for idx_a, q in zip(real_indices, raw_q):
                capped_h.GetAtomWithIdx(idx_a).SetDoubleProp("_params_charge", q + corr)
    except Exception:
        pass

    rw_out = Chem.RWMol(capped_h)
    for idx_rm in sorted(to_remove, reverse=True):
        rw_out.RemoveAtom(idx_rm)
    out_mol = rw_out.GetMol()
    try:
        out_mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    return out_mol


def _collect_external_neighbor_classes(
    forcefield: app.ForceField,
    links: list[tuple[app.Atom, app.Atom]],
) -> dict[str, set[str]]:
    """Map external protein connector classes (e.g. protein-C/N) to their template neighbor classes."""
    nbr_map: dict[str, set[str]] = {}
    res_variants = {
        "HIS": ("HID", "HIE", "HIP"),
        "CYS": ("CYS", "CYX", "CYM"),
        "ASP": ("ASP", "ASH"),
        "GLU": ("GLU", "GLH"),
        "LYS": ("LYS", "LYN"),
    }
    templates = getattr(forcefield, "_templates", {})
    atom_types = getattr(forcefield, "_atomTypes", {})

    for _, p_atom in links:
        p_res_name = p_atom.residue.name.strip().upper()
        p_aname = p_atom.name.strip().upper()
        if p_res_name not in STANDARD_RESIDUES:
            ext_hvy = f"T3_{p_res_name}_HVY"
            ext_h = f"T3_{p_res_name}_H"
            nbr_map.setdefault(ext_hvy, set()).update({ext_hvy, ext_h})
            continue
        base_names = res_variants.get(p_res_name, (p_res_name,))
        cand_names = [prefix + bn for bn in base_names for prefix in ("", "N", "C")]

        matched_any = False
        for tname in cand_names:
            tmpl = templates.get(tname)
            if tmpl is None:
                continue
            name_to_idx = {a.name.strip().upper(): idx for idx, a in enumerate(tmpl.atoms)}
            if p_aname not in name_to_idx:
                continue
            p_idx = name_to_idx[p_aname]
            p_type_obj = atom_types.get(tmpl.atoms[p_idx].type)
            if p_type_obj is None:
                continue
            c1 = p_type_obj.atomClass
            matched_any = True
            c2_set = nbr_map.setdefault(c1, set())
            for b1, b2 in tmpl.bonds:
                other_idx = b2 if b1 == p_idx else (b1 if b2 == p_idx else None)
                if other_idx is not None:
                    o_type_obj = atom_types.get(tmpl.atoms[other_idx].type)
                    if o_type_obj is not None:
                        c2_set.add(o_type_obj.atomClass)

        if not matched_any:
            if p_aname == "C":
                nbr_map.setdefault("protein-C", set()).update({"protein-O", "protein-CX", "protein-2C", "protein-CT"})
            elif p_aname == "N":
                nbr_map.setdefault("protein-N", set()).update({"protein-H", "protein-CX", "protein-2C", "protein-CT", "protein-C8"})
    return nbr_map


def _build_tier3_frozen_ligand_xml(
    resname: str,
    res_atoms: list[tuple[str, str]],
    res_bonds: list[tuple[str, str]],
    charges: list[float],
    coulomb14scale: float,
    lj14scale: float,
    external_bond_atoms: list[str] | None = None,
    external_neighbor_classes: dict[str, set[str]] | None = None,
    seen_bonds: set[tuple[str, str]] | None = None,
    seen_angles: set[tuple[str, str, str]] | None = None,
    deferred_bonds: list[str] | None = None,
    deferred_angles: list[str] | None = None,
) -> str:
    """
    Build a Tier-3 OpenMM ForceField XML for an exotic ligand or fixed polymer chromophore.
    Physically sound for fixed-solute solvation (mass = 0) because solvent waters interact
    exclusively with the residue's nonbonded LJ (sigma, epsilon) and partial charges.
    """
    _xesc = lambda s: xml_escape(s, {'"': "&quot;"})
    r_esc = _xesc(resname)
    cls_hvy_raw = f"T3_{resname}_HVY"
    cls_h_raw = f"T3_{resname}_H"
    cls_hvy = _xesc(cls_hvy_raw)
    cls_h = _xesc(cls_h_raw)

    atom_types_lines: list[str] = []
    residue_atom_lines: list[str] = []
    nb_atom_lines: list[str] = []

    for i, ((aname, elem), q) in enumerate(zip(res_atoms, charges)):
        elem_norm = elem.strip().capitalize() if elem else "C"
        sigma, eps, mass = ELEMENT_LJ_PARAMS.get(elem_norm, ELEMENT_LJ_PARAMS["C"])
        tname = _xesc(f"T3_{resname}_{i}")
        cname = cls_h if elem_norm == "H" else cls_hvy
        a_esc = _xesc(aname)
        e_esc = _xesc(elem_norm)

        atom_types_lines.append(
            f'    <Type name="{tname}" class="{cname}" element="{e_esc}" mass="{mass:.4f}"/>'
        )
        residue_atom_lines.append(
            f'      <Atom name="{a_esc}" type="{tname}" charge="{q:.6f}"/>'
        )
        nb_atom_lines.append(
            f'    <Atom type="{tname}" sigma="{sigma:.6f}" epsilon="{eps:.6f}"/>'
        )

    bond_lines = [
        f'      <Bond atomName1="{_xesc(a1)}" atomName2="{_xesc(a2)}"/>'
        for a1, a2 in res_bonds
    ]
    ext_bond_lines = [
        f'      <ExternalBond atomName="{_xesc(aname)}"/>'
        for aname in (external_bond_atoms or [])
    ]

    extra_bond_lines: list[str] = []
    extra_angle_lines: list[str] = []

    if seen_bonds is None:
        seen_bonds = set()
    if seen_angles is None:
        seen_angles = set()

    for b_pair in ((cls_hvy_raw, cls_hvy_raw), (cls_hvy_raw, cls_h_raw), (cls_h_raw, cls_h_raw)):
        seen_bonds.add(b_pair if b_pair[0] <= b_pair[1] else (b_pair[1], b_pair[0]))
    for a_trip in (
        (cls_hvy_raw, cls_hvy_raw, cls_hvy_raw),
        (cls_hvy_raw, cls_hvy_raw, cls_h_raw),
        (cls_h_raw, cls_hvy_raw, cls_h_raw),
        (cls_hvy_raw, cls_h_raw, cls_hvy_raw),
        (cls_hvy_raw, cls_h_raw, cls_h_raw),
        (cls_h_raw, cls_h_raw, cls_h_raw),
    ):
        seen_angles.add(a_trip if a_trip[0] <= a_trip[2] else (a_trip[2], a_trip[1], a_trip[0]))

    def _add_ext_bond(c1: str, c2: str) -> None:
        key = (c1, c2) if c1 <= c2 else (c2, c1)
        if key not in seen_bonds:
            seen_bonds.add(key)
            extra_bond_lines.append(
                f'    <Bond class1="{_xesc(c1)}" class2="{_xesc(c2)}" length="0.1335" k="100000.0"/>'
            )

    def _add_ext_angle(c1: str, c2: str, c3: str) -> None:
        key = (c1, c2, c3) if c1 <= c3 else (c3, c2, c1)
        if key not in seen_angles:
            seen_angles.add(key)
            extra_angle_lines.append(
                f'    <Angle class1="{_xesc(c1)}" class2="{_xesc(c2)}" class3="{_xesc(c3)}" angle="2.0944" k="100.0"/>'
            )

    for ext_c1, ext_c2_set in (external_neighbor_classes or {}).items():
        _add_ext_bond(ext_c1, cls_hvy_raw)
        _add_ext_bond(ext_c1, cls_h_raw)
        _add_ext_angle(ext_c1, cls_hvy_raw, cls_hvy_raw)
        _add_ext_angle(ext_c1, cls_hvy_raw, cls_h_raw)
        _add_ext_angle(ext_c1, cls_h_raw, cls_hvy_raw)
        _add_ext_angle(ext_c1, cls_h_raw, cls_h_raw)
        for ext_c2 in sorted(ext_c2_set):
            _add_ext_angle(ext_c2, ext_c1, cls_hvy_raw)
            _add_ext_angle(ext_c2, ext_c1, cls_h_raw)

    if deferred_bonds is not None:
        deferred_bonds.extend(extra_bond_lines)
        extra_bond_lines = []
    if deferred_angles is not None:
        deferred_angles.extend(extra_angle_lines)
        extra_angle_lines = []

    xml_parts = [
        "<ForceField>",
        "  <AtomTypes>",
        *atom_types_lines,
        "  </AtomTypes>",
        "  <Residues>",
        f'    <Residue name="{r_esc}">',
        *residue_atom_lines,
        *bond_lines,
        *ext_bond_lines,
        "    </Residue>",
        "  </Residues>",
        "  <HarmonicBondForce>",
        f'    <Bond class1="{cls_hvy}" class2="{cls_hvy}" length="0.1500" k="100000.0"/>',
        f'    <Bond class1="{cls_hvy}" class2="{cls_h}" length="0.1090" k="100000.0"/>',
        f'    <Bond class1="{cls_h}" class2="{cls_h}" length="0.0740" k="100000.0"/>',
        *extra_bond_lines,
        "  </HarmonicBondForce>",
        "  <HarmonicAngleForce>",
        f'    <Angle class1="{cls_hvy}" class2="{cls_hvy}" class3="{cls_hvy}" angle="1.9111" k="100.0"/>',
        f'    <Angle class1="{cls_hvy}" class2="{cls_hvy}" class3="{cls_h}" angle="1.9111" k="100.0"/>',
        f'    <Angle class1="{cls_h}" class2="{cls_hvy}" class3="{cls_h}" angle="1.9111" k="100.0"/>',
        f'    <Angle class1="{cls_hvy}" class2="{cls_h}" class3="{cls_hvy}" angle="1.9111" k="100.0"/>',
        f'    <Angle class1="{cls_hvy}" class2="{cls_h}" class3="{cls_h}" angle="1.9111" k="100.0"/>',
        f'    <Angle class1="{cls_h}" class2="{cls_h}" class3="{cls_h}" angle="1.9111" k="100.0"/>',
        *extra_angle_lines,
        "  </HarmonicAngleForce>",
        f'  <NonbondedForce coulomb14scale="{coulomb14scale}" lj14scale="{lj14scale}">',
        '    <UseAttributeFromResidue name="charge"/>',
        *nb_atom_lines,
        "  </NonbondedForce>",
        "</ForceField>",
    ]
    return "\n".join(xml_parts)

def register_unknown_ligands(
    modeller: app.Modeller,
    forcefield: app.ForceField,
    strip_heterogens: bool = False,
    ligand_smiles: dict[str, str] | None = None,
    ligand_params: dict[str, str] | None = None,
    emit_params_dir: str | None = None,
    emit_params: bool = True,
    params_prefix: str | None = None,
) -> tuple[app.Modeller, list[str]]:
    """
    3-Tier non-standard ligand engine:
      - Tier 1: User-supplied Rosetta .params (--ligand-params) -> exact atom names/bonds/charges + GAFF2
      - Tier 2: --ligand-smiles / RCSB CCD SDF -> RDKit bond orders & 3D H's + GAFF2
      - Tier 3: Frozen-solute OpenMM XML fallback (ELEMENT_LJ_PARAMS + partial charges) when GAFF2 fails
    Also auto-emits PyRosetta-ready .params files alongside the output PDB when emit_params=True.
    """
    unknown_residues = [
        res for res in modeller.topology.residues()
        if res.name.strip().upper() not in STANDARD_RESIDUES
    ]
    if not unknown_residues:
        return modeller, []

    unknown_names = sorted({res.name.strip().upper() for res in unknown_residues})
    if strip_heterogens:
        modeller.delete(unknown_residues)
        print(f"• Stripped unrecognized heterogens: {', '.join(unknown_names)}")
        return modeller, []

    atom_to_res = {a: a.residue for a in modeller.topology.atoms()}
    pos_nm_pre = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )
    ext_bonds_by_res_index: dict[int, list[tuple[app.Atom, app.Atom]]] = {}
    covalent_unknowns = set()
    covalent_glycans = False

    for a1, a2 in modeller.topology.bonds():
        r1, r2 = atom_to_res[a1], atom_to_res[a2]
        if r1 == r2:
            continue
        for u_atom, p_atom in ((a1, a2), (a2, a1)):
            u_res, p_res = atom_to_res[u_atom], atom_to_res[p_atom]
            if u_res not in unknown_residues:
                continue
            u_name = u_res.name.strip().upper()
            p_name = p_res.name.strip().upper()
            is_inline_peptide_link = (
                u_name not in GLYCAN_RESIDUES
                and u_res.chain == p_res.chain
                and p_name in (PROTEIN_RESIDUES | NATIVE_PTM_RESIDUES)
                and p_atom.name.strip().upper() in ("C", "N")
                and abs(u_res.index - p_res.index) == 1
            )
            if is_inline_peptide_link:
                ext_bonds_by_res_index.setdefault(u_res.index, []).append((u_atom, p_atom))
            else:
                covalent_unknowns.add(f"{u_res.name}({u_res.chain.id}:{u_res.id})")
                if u_name in GLYCAN_RESIDUES:
                    covalent_glycans = True

    polymer_connects_by_res_index: dict[int, dict] = {}
    polymer_connects_by_resname: dict[str, dict] = {}
    poly_ext_classes_by_resname: dict[str, dict[str, set[str]]] = {}
    for res_idx, links in ext_bonds_by_res_index.items():
        rname_u = links[0][0].residue.name.strip().upper()
        dest_cls = poly_ext_classes_by_resname.setdefault(rname_u, {})
        for c1, c2s in _collect_external_neighbor_classes(forcefield, links).items():
            dest_cls.setdefault(c1, set()).update(c2s)
        pconn: dict = {"external_atoms": []}
        for u_atom, p_atom in links:
            u_aname = u_atom.name.strip().upper()
            p_aname = p_atom.name.strip().upper()
            if u_aname not in pconn["external_atoms"]:
                pconn["external_atoms"].append(u_aname)
            if p_atom.residue.index < res_idx and p_aname == "C":
                pconn["lower_atom"] = u_aname
                pconn["lower_xyz"] = pos_nm_pre[p_atom.index] * 10.0
            elif p_atom.residue.index > res_idx and p_aname == "N":
                pconn["upper_atom"] = u_aname
                pconn["upper_xyz"] = pos_nm_pre[p_atom.index] * 10.0
        polymer_connects_by_res_index[res_idx] = pconn
    if covalent_unknowns:
        hint = " --strip-glycans or" if covalent_glycans else ""
        raise ValueError(
            f"Non-standard residue(s) {', '.join(sorted(covalent_unknowns))} are covalently bonded "
            f"to another residue and cannot be parameterized as standalone ligands. "
            f"Re-run with{hint} --strip-heterogens (or without --keep-nonstandard)."
        )

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
        RDLogger.DisableLog("rdApp.warning")
    except ImportError as exc:
        raise ImportError(
            f"Found non-standard ligand(s) ({', '.join(unknown_names)}), which require rdkit. "
            "Install with:\n  conda install -n openmm -c conda-forge rdkit openmmforcefields\n"
            "or re-run with --strip-heterogens."
        ) from exc

    has_gaff2 = True
    try:
        from openff.toolkit import Molecule
        from openmmforcefields.generators import GAFFTemplateGenerator
    except ImportError:
        has_gaff2 = False
        Molecule = None
        GAFFTemplateGenerator = None

    ligand_smiles = {k.upper(): v for k, v in (ligand_smiles or {}).items()}
    parsed_user_params: dict[str, dict] = {}
    for key_res, p_path in (ligand_params or {}).items():
        pdata = parse_rosetta_params(p_path)
        res_key = key_res.strip().upper() if key_res and key_res != "*" else pdata["name3"]
        parsed_user_params[res_key] = pdata

    pos_nm = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )

    ccd_cache: dict[str, object] = {}
    resolved_mols_by_res_index: dict[int, object] = {}
    rep_mol_by_resname: dict[str, object] = {}
    sanitized_by_resname: dict[str, bool] = {}

    for res in unknown_residues:
        resname = res.name.strip().upper()
        res_atoms = list(res.atoms())
        poly_conn = polymer_connects_by_res_index.get(res.index)
        if poly_conn is not None and resname not in polymer_connects_by_resname:
            polymer_connects_by_resname[resname] = poly_conn

        if resname in parsed_user_params:
            pdata = parsed_user_params[resname]
            known_xyz_ang = {
                a.name.strip().upper(): pos_nm[a.index] * 10.0
                for a in res_atoms
            }
            if poly_conn is not None:
                if poly_conn.get("lower_xyz") is not None:
                    known_xyz_ang["LOWER"] = poly_conn["lower_xyz"]
                if poly_conn.get("upper_xyz") is not None:
                    known_xyz_ang["UPPER"] = poly_conn["upper_xyz"]
            full_xyz_ang = _build_missing_atoms_from_params(known_xyz_ang, pdata)
            full_xyz_ang.pop("LOWER", None)
            full_xyz_ang.pop("UPPER", None)
            mol, is_sanitized = _params_to_rdkit_mol(pdata, full_xyz_ang)
        else:
            sub_mod = app.Modeller(modeller.topology, modeller.positions)
            to_del = [r for r in sub_mod.topology.residues() if r.index != res.index]
            sub_mod.delete(to_del)

            pdb_buf = io.StringIO()
            app.PDBFile.writeFile(sub_mod.topology, sub_mod.positions, pdb_buf)
            pdb_block = pdb_buf.getvalue()

            has_input_hs = any(a.element == app.element.hydrogen for a in res_atoms)
            mol = Chem.MolFromPDBBlock(pdb_block, removeHs=False, sanitize=True)
            is_sanitized = mol is not None
            if mol is None:
                mol = Chem.MolFromPDBBlock(pdb_block, removeHs=True, sanitize=False)
                has_input_hs = False
                is_sanitized = False
            if mol is None:
                raise ValueError(f"RDKit could not parse ligand residue {resname} from PDB block.")

            used_names: set[str] = set()
            for idx_a in range(mol.GetNumAtoms()):
                rd_a = mol.GetAtomWithIdx(idx_a)
                pdb_info = rd_a.GetPDBResidueInfo()
                if pdb_info is not None and pdb_info.GetName().strip():
                    aname = pdb_info.GetName().strip().upper()[:4]
                elif idx_a < len(res_atoms):
                    aname = res_atoms[idx_a].name.strip().upper()[:4]
                else:
                    aname = _make_unique_pdb_atom_name(rd_a.GetSymbol(), used_names)
                if aname in used_names:
                    aname = _make_unique_pdb_atom_name(rd_a.GetSymbol(), used_names)
                used_names.add(aname)
                rd_a.SetProp("_pdb_name", aname)

            tmpl = None
            template_applied = False
            if resname in ligand_smiles:
                tmpl = Chem.MolFromSmiles(ligand_smiles[resname])
                if tmpl is None:
                    raise ValueError(
                        f"Invalid --ligand-smiles for {resname}: {ligand_smiles[resname]!r}"
                    )
            else:
                if resname not in ccd_cache:
                    ccd_cache[resname] = fetch_ccd_template_mol(resname)
                tmpl = ccd_cache[resname]

            if tmpl is not None:
                try:
                    heavy_mol = Chem.RemoveHs(mol, sanitize=False) if has_input_hs else mol
                    assigned = _assign_bond_orders_polymer_aware(
                        tmpl, heavy_mol, is_polymer=(poly_conn is not None)
                    )
                    Chem.SanitizeMol(assigned)
                    is_sanitized = True
                    template_applied = True
                    for i_h in range(heavy_mol.GetNumAtoms()):
                        if heavy_mol.GetAtomWithIdx(i_h).HasProp("_pdb_name"):
                            assigned.GetAtomWithIdx(i_h).SetProp(
                                "_pdb_name", heavy_mol.GetAtomWithIdx(i_h).GetProp("_pdb_name")
                            )
                    if poly_conn is not None and resname in NATIVE_PTM_RESIDUES:
                        assigned = _adjust_ptm_protonation_ph74(assigned, resname, poly_conn)
                    mol = (
                        _add_hs_with_polymer_caps(assigned, poly_conn)
                        if poly_conn is not None
                        else Chem.AddHs(assigned, addCoords=True)
                    )
                except Exception as exc:
                    print(
                        f"• Warning: Template bond-order assignment failed for {resname} ({exc}); "
                        "falling back without template."
                    )

            if not template_applied:
                # Detect likely unsaturated/aromatic ligands parsed from PDB without bond orders
                conf_chk = mol.GetConformer()
                has_short_bond = False
                for b in mol.GetBonds():
                    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                    if a1.GetSymbol() != "H" and a2.GetSymbol() != "H":
                        p1 = conf_chk.GetAtomPosition(a1.GetIdx())
                        p2 = conf_chk.GetAtomPosition(a2.GetIdx())
                        if p1.Distance(p2) < 1.43:
                            has_short_bond = True
                            break
                if not has_input_hs and has_short_bond:
                    print(
                        f"• Warning: Ligand {resname} has short heavy-atom bonds (<1.43 Å) but no bond-order "
                        "template (CCD/SMILES/.params). Skipping AddHs to avoid saturating unsaturated rings; "
                        "pass --ligand-smiles or --ligand-params for full GAFF2 parameterization."
                    )
                    mol.UpdatePropertyCache(strict=False)
                    is_sanitized = False
                else:
                    try:
                        Chem.SanitizeMol(mol)
                        is_sanitized = True
                    except Exception:
                        mol.UpdatePropertyCache(strict=False)
                        is_sanitized = False
                    if not has_input_hs and is_sanitized:
                        mol = (
                            _add_hs_with_polymer_caps(mol, poly_conn)
                            if poly_conn is not None
                            else Chem.AddHs(mol, addCoords=True)
                        )

            used_after = {
                mol.GetAtomWithIdx(i).GetProp("_pdb_name")
                for i in range(mol.GetNumAtoms())
                if mol.GetAtomWithIdx(i).HasProp("_pdb_name")
            }
            for i in range(mol.GetNumAtoms()):
                rd_a = mol.GetAtomWithIdx(i)
                if not rd_a.HasProp("_pdb_name"):
                    rd_a.SetProp("_pdb_name", _make_unique_pdb_atom_name(rd_a.GetSymbol(), used_after))
                    rd_a.SetBoolProp("_newly_added_h", True)

        if resname not in rep_mol_by_resname:
            rep_mol_by_resname[resname] = mol
            sanitized_by_resname[resname] = is_sanitized
        else:
            rep_mol = rep_mol_by_resname[resname]
            sanitized_by_resname[resname] &= is_sanitized
            if mol.GetNumAtoms() != rep_mol.GetNumAtoms():
                raise ValueError(
                    f"Multiple copies of ligand {resname} have different atom counts "
                    f"({rep_mol.GetNumAtoms()} vs {mol.GetNumAtoms()} at {res.chain.id}:{res.id}). "
                    "Supply --ligand-params or fix missing heavy atoms before solvating."
                )
            # Harmonize copy 2+ atom names (especially auto-named H's) with copy 1
            rep_heavy_names = {
                rep_mol.GetAtomWithIdx(i).GetProp("_pdb_name")
                for i in range(rep_mol.GetNumAtoms())
                if rep_mol.GetAtomWithIdx(i).GetSymbol() != "H"
            }
            cur_heavy_names = {
                mol.GetAtomWithIdx(i).GetProp("_pdb_name")
                for i in range(mol.GetNumAtoms())
                if mol.GetAtomWithIdx(i).GetSymbol() != "H"
            }
            if rep_heavy_names == cur_heavy_names:
                rep_h_by_parent: dict[str, list[str]] = {}
                for i in range(rep_mol.GetNumAtoms()):
                    a_r = rep_mol.GetAtomWithIdx(i)
                    if a_r.GetSymbol() == "H" and a_r.GetNeighbors():
                        p_name = a_r.GetNeighbors()[0].GetProp("_pdb_name")
                        rep_h_by_parent.setdefault(p_name, []).append(a_r.GetProp("_pdb_name"))
                parent_h_cursor: dict[str, int] = {}
                for i in range(mol.GetNumAtoms()):
                    a_c = mol.GetAtomWithIdx(i)
                    if a_c.GetSymbol() == "H" and a_c.GetNeighbors():
                        p_name = a_c.GetNeighbors()[0].GetProp("_pdb_name")
                        h_list = rep_h_by_parent.get(p_name, [])
                        k = parent_h_cursor.get(p_name, 0)
                        if k < len(h_list):
                            if a_c.GetProp("_pdb_name") != h_list[k]:
                                a_c.SetProp("_pdb_name", h_list[k])
                                a_c.SetBoolProp("_newly_added_h", True)
                            parent_h_cursor[p_name] = k + 1
            else:
                match = mol.GetSubstructMatch(rep_mol)
                if len(match) == rep_mol.GetNumAtoms():
                    for rep_idx, cur_idx in enumerate(match):
                        target_name = rep_mol.GetAtomWithIdx(rep_idx).GetProp("_pdb_name")
                        a_c = mol.GetAtomWithIdx(cur_idx)
                        if a_c.GetProp("_pdb_name") != target_name:
                            a_c.SetProp("_pdb_name", target_name)
                            a_c.SetBoolProp("_newly_added_h", True)

        resolved_mols_by_res_index[res.index] = mol

    modeller, added_atoms, added_bonds = _sync_ligand_topology_from_mols(
        modeller, resolved_mols_by_res_index
    )
    if added_atoms > 0:
        print(f"• Injected {added_atoms} missing ligand atom(s)/hydrogen(s) into topology")
    if added_bonds > 0:
        print(f"• Synchronized {added_bonds} intra-ligand covalent bond(s) across {len(resolved_mols_by_res_index)} ligand instance(s)")

    coulomb14, lj14 = _get_nonbonded_14_scales(forcefield)
    gaff_registered: list[str] = []
    tier3_registered: list[str] = []
    emitted_params_paths: list[str] = []

    shared_gaff = None
    _gaff_ffxml_cache: dict[tuple[tuple[str, ...], str], str] = {}
    if has_gaff2 and GAFFTemplateGenerator is not None:
        gaff_init_kwargs = {"molecules": [], "forcefield": "gaff-2.11"}
        sig = inspect.signature(GAFFTemplateGenerator.__init__)
        shared_gaff = GAFFTemplateGenerator(**{k: v for k, v in gaff_init_kwargs.items() if k in sig.parameters})
        _orig_gen_tmpl = getattr(shared_gaff, "generate_residue_template", None)
        if _orig_gen_tmpl is not None:
            def _cached_gen_tmpl(molecule, *args, **kwargs):
                cache_key = (tuple(a.name for a in molecule.atoms), molecule.to_smiles())
                if cache_key in _gaff_ffxml_cache:
                    return _gaff_ffxml_cache[cache_key]
                xml_out = _orig_gen_tmpl(molecule, *args, **kwargs)
                _gaff_ffxml_cache[cache_key] = xml_out
                return xml_out
            shared_gaff.generate_residue_template = _cached_gen_tmpl
        forcefield.registerTemplateGenerator(shared_gaff.generator)

    t3_seen_bonds: set[tuple[str, str]] = set()
    t3_seen_angles: set[tuple[str, str, str]] = set()
    t3_deferred_bonds: list[str] = []
    t3_deferred_angles: list[str] = []
    for resname in sorted(rep_mol_by_resname.keys()):
        mol = rep_mol_by_resname[resname]
        is_sanitized = sanitized_by_resname[resname]
        atom_names = [mol.GetAtomWithIdx(i).GetProp("_pdb_name") for i in range(mol.GetNumAtoms())]
        gaff_charges: dict[int, float] | None = None
        used_gaff2 = False

        poly_conn_res = polymer_connects_by_resname.get(resname)

        if poly_conn_res is None and shared_gaff is not None and is_sanitized and Molecule is not None:
            try:
                off_mol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
                off_mol.name = resname
                for idx_o, off_atom in enumerate(off_mol.atoms):
                    off_atom.name = atom_names[idx_o]
                if hasattr(shared_gaff, "generate_residue_template"):
                    ffxml_str = shared_gaff.generate_residue_template(off_mol)
                    if isinstance(ffxml_str, str):
                        gaff_charges = _extract_charges_from_ffxml(ffxml_str, atom_names)
                if hasattr(shared_gaff, "add_molecules"):
                    shared_gaff.add_molecules(off_mol)
                else:
                    shared_gaff._molecules.append(off_mol)
                gaff_registered.append(resname)
                used_gaff2 = True
            except Exception as exc:
                print(f"• Warning: GAFF2 failed for {resname} ({exc}); falling back to Tier-3 frozen-solute XML")

        if not used_gaff2:
            charges = _compute_ligand_partial_charges(mol)
            res_atoms_spec = [
                (atom_names[i], mol.GetAtomWithIdx(i).GetSymbol())
                for i in range(mol.GetNumAtoms())
            ]
            res_bonds_spec = [
                (atom_names[b.GetBeginAtomIdx()], atom_names[b.GetEndAtomIdx()])
                for b in mol.GetBonds()
            ]
            t3_xml = _build_tier3_frozen_ligand_xml(
                resname=resname,
                res_atoms=res_atoms_spec,
                res_bonds=res_bonds_spec,
                charges=charges,
                coulomb14scale=coulomb14,
                lj14scale=lj14,
                external_bond_atoms=poly_conn_res["external_atoms"] if poly_conn_res else None,
                external_neighbor_classes=poly_ext_classes_by_resname.get(resname),
                seen_bonds=t3_seen_bonds,
                seen_angles=t3_seen_angles,
                deferred_bonds=t3_deferred_bonds,
                deferred_angles=t3_deferred_angles,
            )
            forcefield.loadFile(io.StringIO(t3_xml))
            tier3_registered.append(resname)

        if (
            poly_conn_res is not None
            and resname in NATIVE_PTM_RESIDUES
            and resname not in parsed_user_params
        ):
            print(
                f"• Skipping .params emission for native PyRosetta PTM {resname} "
                "(handled natively by fa_standard patch)"
            )
        elif emit_params and emit_params_dir:
            params_filename = f"{params_prefix}_{resname}.params" if params_prefix else f"{resname}.params"
            dest_params = os.path.join(emit_params_dir, params_filename)
            if resname in parsed_user_params:
                src_params = parsed_user_params[resname]["path"]
                if os.path.abspath(src_params) != os.path.abspath(dest_params):
                    os.makedirs(emit_params_dir, exist_ok=True)
                    shutil.copy2(src_params, dest_params)
                emitted_params_paths.append(dest_params)
                print(f"• Using user-supplied Rosetta params for {resname}: {dest_params}")
            else:
                out_p, rt_err = generate_rosetta_params(
                    mol=mol,
                    resname=resname,
                    output_path=dest_params,
                    charges_by_idx=gaff_charges,
                    polymer_connects=poly_conn_res,
                )
                emitted_params_paths.append(out_p)
                q_src = "AM1-BCC" if gaff_charges is not None else "Gasteiger/fallback"
                print(
                    f"• Emitted Rosetta params for {resname}: {out_p} "
                    f"(charges: {q_src}, ICOOR round-trip max err: {rt_err:.4f} Å)"
                )
        elif resname in parsed_user_params:
            emitted_params_paths.append(parsed_user_params[resname]["path"])

    if t3_deferred_bonds or t3_deferred_angles:
        link_xml_parts = ["<ForceField>"]
        if t3_deferred_bonds:
            link_xml_parts += ["  <HarmonicBondForce>", *t3_deferred_bonds, "  </HarmonicBondForce>"]
        if t3_deferred_angles:
            link_xml_parts += ["  <HarmonicAngleForce>", *t3_deferred_angles, "  </HarmonicAngleForce>"]
        link_xml_parts.append("</ForceField>")
        forcefield.loadFile(io.StringIO("\n".join(link_xml_parts)))
    if gaff_registered:
        print(f"• Registered GAFF2 templates for: {', '.join(gaff_registered)}")
    if tier3_registered:
        print(f"• Registered Tier-3 frozen-solute XML templates for: {', '.join(tier3_registered)}")

    return modeller, emitted_params_paths
