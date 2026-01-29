import argparse
import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import SaltRemover, DataStructs, Draw
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from rdkit.Chem import PandasTools


# ----------------------------
# Config (match training)
# ----------------------------
FP_SIZE = 2048
MORGAN_RADIUS = 6  # <-- change to 3 if you trained "ECFP6 diameter" fingerprints

DESCRIPTORS = [
    # size
    "MolWt",
    "HeavyAtomCount",
    "MolMR",
    "LabuteASA",
    # flexibility / shape
    "NumRotatableBonds",
    "FractionCSP3",
    "BertzCT",
    "HallKierAlpha",
    # rings
    "RingCount",
    "NumAromaticRings",
    "NumSaturatedRings",
    # polarity / electronics
    "TPSA",
    "MolLogP",
    "NumHAcceptors",
    "NumHDonors",
    "MaxPartialCharge",
    "MinPartialCharge",
]


# ----------------------------
# Feature pipeline (same logic as yours, but with a fixed fp_to_array)
# ----------------------------
def remove_salts(smiles: str) -> str:
    if smiles is None or not isinstance(smiles, str) or len(smiles.strip()) == 0:
        return smiles
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles

        remover = SaltRemover.SaltRemover()
        mol_desalted = remover.StripMol(mol)

        frags = Chem.GetMolFrags(mol_desalted, asMols=True)
        if len(frags) > 1:
            largest_frag = max(frags, key=lambda m: m.GetNumAtoms())
            return Chem.MolToSmiles(largest_frag)
        else:
            return Chem.MolToSmiles(mol_desalted)
    except Exception:
        return smiles


def get_2d_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    calc = MolecularDescriptorCalculator(DESCRIPTORS)
    props = df["Molecule"].apply(calc.CalcDescriptors)
    return pd.DataFrame(props.tolist(), columns=DESCRIPTORS)


def fp_to_array_count(fp, fp_size: int = FP_SIZE) -> np.ndarray:
    """Convert RDKit count fingerprint (SparseIntVect) to dense numpy array."""
    arr = np.zeros((fp_size,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def get_fingerprints(
    mols: pd.Series, radius: int = MORGAN_RADIUS, fp_size: int = FP_SIZE
) -> pd.DataFrame:
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=fp_size, countSimulation=True
    )
    fps = [fp_to_array_count(gen.GetCountFingerprint(m), fp_size=fp_size) for m in mols]
    return pd.DataFrame(fps, columns=[f"ecfp6_{i}" for i in range(fp_size)])


def featurize_smiles(
    smiles: str, radius: int = MORGAN_RADIUS
) -> tuple[pd.DataFrame, Chem.Mol]:
    s = remove_salts(smiles)
    df = pd.DataFrame([s], columns=["smiles"])
    PandasTools.AddMoleculeColumnToFrame(df, smilesCol="smiles", molCol="Molecule")
    mol = df.loc[0, "Molecule"]
    if mol is None:
        raise ValueError("SMILES не парситься RDKit")
    desc = get_2d_descriptors(df)
    fps = get_fingerprints(df["Molecule"], radius=radius)
    feats = pd.concat([desc, fps], axis=1)
    return feats, mol


# ----------------------------
# SHAP helpers (robust for different outputs)
# ----------------------------
def shap_values_class1(model, x_vec: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Returns:
      shap_1d: (n_features,)
      base_value_for_class1: float
    """
    import shap

    # TreeExplainer is ideal for tree models; fallback if needed
    try:
        expl = shap.TreeExplainer(model)
        out = expl.shap_values(x_vec.reshape(1, -1))
        base = expl.expected_value
    except Exception:
        expl = shap.Explainer(model, x_vec.reshape(1, -1))
        out = expl(x_vec.reshape(1, -1))
        base = getattr(out, "base_values", None)

    # normalize SHAP output
    if hasattr(out, "values"):
        out_vals = out.values
        base_vals = getattr(out, "base_values", None)
    else:
        out_vals = out
        base_vals = base

    # base value for class1
    base_v = None
    if base_vals is None:
        base_v = float("nan")
    else:
        base_arr = np.asarray(base_vals)
        if base_arr.ndim == 0:
            base_v = float(base_arr)
        elif base_arr.ndim == 1:
            # could be (n_classes,) or (n_samples,)
            if base_arr.shape[0] == 2:
                base_v = float(base_arr[1])
            else:
                base_v = float(base_arr[0])
        elif base_arr.ndim == 2:
            # (n_samples, n_classes)
            if base_arr.shape[1] >= 2:
                base_v = float(base_arr[0, 1])
            else:
                base_v = float(base_arr[0, 0])
        else:
            base_v = float("nan")

    # shap for class 1
    if isinstance(out_vals, list):
        shap_1d = np.asarray(out_vals[1][0], dtype=np.float32)
        return shap_1d, base_v

    out_arr = np.asarray(out_vals)

    if out_arr.ndim == 2:  # (n_samples, n_features)
        return out_arr[0].astype(np.float32), base_v

    if out_arr.ndim == 3:  # (n_samples, n_features, n_classes)
        return out_arr[0, :, 1].astype(np.float32), base_v

    if out_arr.ndim == 1:  # already 1D
        return out_arr.astype(np.float32), base_v

    raise ValueError(f"Unexpected SHAP output shape: {out_arr.shape}")


# ----------------------------
# BitInfo + drawing (RDKit blog style)
# ----------------------------
def morgan_bitvect_with_bitinfo(mol: Chem.Mol, radius: int, n_bits: int = FP_SIZE):
    bi = {}
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        mol, radius=radius, nBits=n_bits, bitInfo=bi
    )
    return fp, bi


def draw_top_morgan_bits(
    smiles: str,
    model,
    top_k: int = 12,
    positive_only: bool = True,
    mols_per_row: int = 4,
    radius: int = MORGAN_RADIUS,
    fp_size: int = FP_SIZE,
):
    feats, mol = featurize_smiles(smiles, radius=radius)
    x = feats.iloc[0].astype(float).to_numpy()

    # Predict probability for class 1
    proba = float(model.predict_proba(feats)[0, 1])

    shap_1d, base_v = shap_values_class1(model, x)

    # fingerprint segment comes after descriptors
    fp_start = len(DESCRIPTORS)
    fp_end = fp_start + fp_size
    shap_fp = shap_1d[fp_start:fp_end]
    fp_vals = x[fp_start:fp_end]

    # Identify "on" bits for visualization using a binary bitvect (for bitInfo)
    bitvect, bitinfo = morgan_bitvect_with_bitinfo(mol, radius=radius, n_bits=fp_size)
    on_bits = list(bitvect.GetOnBits())

    # Score only bits that exist in the molecule; use SHAP of the corresponding fp feature
    scored = [(b, float(shap_fp[b]), float(fp_vals[b])) for b in on_bits]

    if positive_only:
        scored = [(b, s, v) for (b, s, v) in scored if s > 0]

    # sort
    if positive_only:
        scored.sort(key=lambda t: t[1], reverse=True)
    else:
        scored.sort(key=lambda t: abs(t[1]), reverse=True)

    top = scored[:top_k]
    if not top:
        return None, [], {"p_toxic": proba, "base_value_class1": base_v}

    tpls = [(mol, bit_id, bitinfo) for (bit_id, _, _) in top]
    legends = [
        f"{bit_id}\nSHAP={sh:+.3f}\ncount={val:.0f}" for (bit_id, sh, val) in top
    ]

    img = Draw.DrawMorganBits(
        tpls, molsPerRow=mols_per_row, legends=legends, useSVG=False
    )
    meta = {"p_toxic": proba, "base_value_class1": base_v}
    return img, top, meta


def draw_structure_with_top_bits(
    smiles: str,
    model,
    top_k: int = 3,
    radius: int = MORGAN_RADIUS,
    fp_size: int = FP_SIZE,
):
    feats, mol = featurize_smiles(smiles, radius=radius)
    x = feats.iloc[0].astype(float).to_numpy()

    # Predict probability
    proba = float(model.predict_proba(feats)[0, 1])

    shap_1d, base_v = shap_values_class1(model, x)

    fp_start = len(DESCRIPTORS)
    fp_end = fp_start + fp_size
    shap_fp = shap_1d[fp_start:fp_end]

    bitvect, bitinfo = morgan_bitvect_with_bitinfo(mol, radius=radius, n_bits=fp_size)
    on_bits = list(bitvect.GetOnBits())

    # filter positive SHAP only (toxic drivers)
    scored = [(b, float(shap_fp[b])) for b in on_bits if float(shap_fp[b]) > 0]
    scored.sort(key=lambda t: t[1], reverse=True)

    # -----------------------------
    # Overlap Filtering Strategy
    # -----------------------------
    accepted_bits = []  # list of (bit_id, shap_val, atom_set)
    OVERLAP_THRESHOLD = 0.6

    for bit_id, shap_val in scored:
        if len(accepted_bits) >= top_k:
            break

        occ = bitinfo.get(bit_id, [])
        # Identify atoms for this bit (using radius 2 for consistent visual comparison)
        current_atoms = set()
        for center_atom, rad in occ:
            # Use the actual radius for overlap check to be safe, or visualization radius
            # Let's use visualization radius (min 2) since that's what we draw
            vis_rad = min(int(rad), 2)
            env_bonds = Chem.FindAtomEnvironmentOfRadiusN(
                mol, vis_rad, int(center_atom)
            )
            current_atoms.add(int(center_atom))
            for bidx in env_bonds:
                bond = mol.GetBondWithIdx(int(bidx))
                current_atoms.add(int(bond.GetBeginAtomIdx()))
                current_atoms.add(int(bond.GetEndAtomIdx()))

        is_distinct = True

        # Check if candidate has overlap with previous
        if len(current_atoms) > 0:
            # Check overlap with already accepted
            for _, _, existing_atoms in accepted_bits:
                intersection = len(current_atoms.intersection(existing_atoms))
                union = len(current_atoms.union(existing_atoms))

                # 1. Jaccard check
                if union > 0:
                    jaccard = intersection / union
                    if jaccard > OVERLAP_THRESHOLD:
                        is_distinct = False
                        break

                # 2. Containment check (Fix for "Only seeing one color")
                if len(current_atoms) > 0:
                    coverage = intersection / len(current_atoms)
                    if (
                        coverage > 0.5
                    ):  # Strict: if half of it is already covered, don't show
                        is_distinct = False
                        break

        if is_distinct and len(current_atoms) > 0:
            accepted_bits.append((bit_id, shap_val, current_atoms))

    top = [(b, s) for (b, s, _) in accepted_bits]

    highlight_atoms = set()
    highlight_bonds = set()
    atom_cols = {}
    bond_cols = {}

    # Rank colors: 1=Red, 2=Orange, 3=Yellow
    rank_colors = [
        (1.0, 0.5, 0.5),  # Rank 1 Red
        (1.0, 0.7, 0.2),  # Rank 2 Orange
        (1.0, 0.9, 0.4),  # Rank 3 Yellow
    ]

    # Track which bits got which color for the legend
    legend_items = []

    for rank, (bit_id, shap_val) in enumerate(top):
        if rank >= len(rank_colors):
            break
        col = rank_colors[rank]
        legend_items.append((rank + 1, col, shap_val))

        occ = bitinfo.get(bit_id, [])
        for center_atom, rad in occ:
            # Flatten radius to max 2 for clearer visualization "spots"
            vis_rad = min(int(rad), 2)
            env_bonds = Chem.FindAtomEnvironmentOfRadiusN(
                mol, vis_rad, int(center_atom)
            )

            c_idx = int(center_atom)
            highlight_atoms.add(c_idx)
            # Only set color if not already set (higher rank/importance takes precedence because we iterate 0..k)
            if c_idx not in atom_cols:
                atom_cols[c_idx] = col

            for bidx in env_bonds:
                b_idx = int(bidx)
                highlight_bonds.add(b_idx)
                if b_idx not in bond_cols:
                    bond_cols[b_idx] = col

                bond = mol.GetBondWithIdx(b_idx)
                begin_idx = int(bond.GetBeginAtomIdx())
                end_idx = int(bond.GetEndAtomIdx())

                highlight_atoms.add(begin_idx)
                highlight_atoms.add(end_idx)

                if begin_idx not in atom_cols:
                    atom_cols[begin_idx] = col
                if end_idx not in atom_cols:
                    atom_cols[end_idx] = col

    if not highlight_atoms and not top:
        meta = {"p_toxic": proba, "message": "No toxic fragments found"}
        img = Draw.MolToImage(mol, size=(600, 450))  # slightly taller for legend
        return img, top, meta

    # Draw molecule
    img = Draw.MolToImage(
        mol,
        size=(600, 450),
        highlightAtoms=list(highlight_atoms),
        highlightBonds=list(highlight_bonds),
        highlightAtomColors=atom_cols,
        highlightBondColors=bond_cols,
    )

    meta = {"p_toxic": proba, "base_value_class1": base_v}
    return img, top, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--model", default="gb_model.pkl")
    ap.add_argument("--top_k", type=int, default=12)
    ap.add_argument(
        "--positive_only",
        type=int,
        default=1,
        help="1=True (only push toxic), 0=False (abs)",
    )
    ap.add_argument("--mols_per_row", type=int, default=4)
    ap.add_argument("--radius", type=int, default=MORGAN_RADIUS)
    ap.add_argument("--out", default="top_bits.png")
    args = ap.parse_args()

    model = joblib.load(args.model)

    img, top, meta = draw_top_morgan_bits(
        args.smiles,
        model,
        top_k=args.top_k,
        positive_only=bool(args.positive_only),
        mols_per_row=args.mols_per_row,
        radius=args.radius,
    )

    if img is None:
        print(
            "No bits found that match selection. Try --positive_only 0 or larger --top_k."
        )
        print("Model p(class1)=%.4f" % meta.get("p_toxic", float("nan")))
        return

    img.save(args.out)
    print(f"Saved: {args.out}")
    print(
        "Model p(class1)=%.4f | base_value(class1)=%s"
        % (meta["p_toxic"], str(meta["base_value_class1"]))
    )

    print("\nTop bits:")
    for bit_id, shap_v, cnt in top:
        print(f"  bit {bit_id:4d}  SHAP={shap_v:+.6f}  count={cnt:.0f}")


if __name__ == "__main__":
    main()
