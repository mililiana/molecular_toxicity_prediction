import argparse
import json
import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import SaltRemover, DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from rdkit.Chem import PandasTools


FP_SIZE = 2048
MORGAN_RADIUS = 6  # <-- change if needed

DESCRIPTORS = [
    "MolWt",
    "HeavyAtomCount",
    "MolMR",
    "LabuteASA",
    "NumRotatableBonds",
    "FractionCSP3",
    "BertzCT",
    "HallKierAlpha",
    "RingCount",
    "NumAromaticRings",
    "NumSaturatedRings",
    "TPSA",
    "MolLogP",
    "NumHAcceptors",
    "NumHDonors",
    "MaxPartialCharge",
    "MinPartialCharge",
]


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


def shap_values_class1(model, x_vec: np.ndarray) -> tuple[np.ndarray, float]:
    import shap

    try:
        expl = shap.TreeExplainer(model)
        out = expl.shap_values(x_vec.reshape(1, -1))
        base = expl.expected_value
    except Exception:
        expl = shap.Explainer(model, x_vec.reshape(1, -1))
        out = expl(x_vec.reshape(1, -1))
        base = getattr(out, "base_values", None)

    if hasattr(out, "values"):
        out_vals = out.values
        base_vals = getattr(out, "base_values", None)
    else:
        out_vals = out
        base_vals = base

    # base for class1
    base_v = None
    if base_vals is None:
        base_v = float("nan")
    else:
        base_arr = np.asarray(base_vals)
        if base_arr.ndim == 0:
            base_v = float(base_arr)
        elif base_arr.ndim == 1:
            base_v = (
                float(base_arr[1]) if base_arr.shape[0] == 2 else float(base_arr[0])
            )
        elif base_arr.ndim == 2:
            base_v = (
                float(base_arr[0, 1])
                if base_arr.shape[1] >= 2
                else float(base_arr[0, 0])
            )
        else:
            base_v = float("nan")

    if isinstance(out_vals, list):
        return np.asarray(out_vals[1][0], dtype=np.float32), base_v

    out_arr = np.asarray(out_vals)
    if out_arr.ndim == 2:
        return out_arr[0].astype(np.float32), base_v
    if out_arr.ndim == 3:
        return out_arr[0, :, 1].astype(np.float32), base_v
    if out_arr.ndim == 1:
        return out_arr.astype(np.float32), base_v

    raise ValueError(f"Unexpected SHAP output shape: {out_arr.shape}")


def morgan_bitvect_with_bitinfo(mol: Chem.Mol, radius: int, n_bits: int = FP_SIZE):
    """Binary bitvect + bitInfo to map bit->(atom, radius) occurrences."""
    bi = {}
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        mol, radius=radius, nBits=n_bits, bitInfo=bi
    )
    return fp, bi


def bit_fragment_smiles(mol: Chem.Mol, atom_id: int, radius: int) -> str | None:
    """
    Attempt to extract a fragment SMILES for a Morgan environment (center atom_id, radius).
    Returns a compact fragment SMILES; can be None if something fails.
    """
    try:
        env_bonds = rdMolDescriptors.FindAtomEnvironmentOfRadiusN(mol, radius, atom_id)
        if not env_bonds:
            # radius 0 case -> just the atom
            return Chem.MolFragmentToSmiles(
                mol, atomsToUse=[atom_id], isomericSmiles=True
            )
        atoms = set([atom_id])
        for bidx in env_bonds:
            b = mol.GetBondWithIdx(bidx)
            atoms.add(b.GetBeginAtomIdx())
            atoms.add(b.GetEndAtomIdx())
        atoms = sorted(atoms)
        return Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, isomericSmiles=True)
    except Exception:
        return None


def explain_smiles_bits_for_llm(
    smiles: str,
    model_path: str = "gb_model.pkl",
    top_k: int = 15,
    as_prompt: bool = True,
    save_json_path: str | None = None,
    include_descriptors: bool = False,
    feature_value_precision: int = 6,
    shap_precision: int = 6,
    radius: int = MORGAN_RADIUS,
):
    """
    Returns:
      payload: dict (JSON-serializable)
      prompt_block: str | None
    """
    model = joblib.load(model_path)

    feats, mol = featurize_smiles(smiles, radius=radius)
    proba = float(model.predict_proba(feats)[0, 1])

    x = feats.iloc[0].astype(float).to_numpy()
    shap_1d, base_v = shap_values_class1(model, x)

    fp_start = len(DESCRIPTORS)
    fp_end = fp_start + FP_SIZE

    # Focus on bit features
    shap_fp = shap_1d[fp_start:fp_end]
    val_fp = x[fp_start:fp_end]

    # Only consider bits present in molecule for structure explanation
    bitvect, bitinfo = morgan_bitvect_with_bitinfo(mol, radius=radius, n_bits=FP_SIZE)
    on_bits = list(bitvect.GetOnBits())

    rows = []
    for b in on_bits:
        rows.append(
            {
                "bit_id": int(b),
                "value": round(float(val_fp[b]), feature_value_precision),
                "shap": round(float(shap_fp[b]), shap_precision),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        payload = {
            "task": "toxicity_explanation_from_morgan_bits",
            "input_smiles": smiles,
            "model_output": {"p_toxic_class1": proba, "base_value": base_v},
            "top_contributors": {"push_toxic": [], "push_non_toxic": []},
            "notes": [
                "No fingerprint bits were detected for this molecule (unexpected)."
            ],
        }
        return payload, None

    df_pos = df[df["shap"] > 0].sort_values("shap", ascending=False).head(top_k).copy()
    df_neg = df[df["shap"] < 0].sort_values("shap", ascending=True).head(top_k).copy()

    def _enrich(df_part, direction: str):
        out = []
        for _, r in df_part.iterrows():
            bit_id = int(r["bit_id"])
            occ = bitinfo.get(bit_id, [])
            # choose first occurrence for a representative fragment
            frag_smiles = None
            center_atom = None
            rad = None
            n_occ = len(occ)
            if n_occ > 0:
                center_atom, rad = occ[0]
                frag_smiles = bit_fragment_smiles(mol, int(center_atom), int(rad))
            out.append(
                {
                    "type": "morgan_bit",
                    "bit_id": bit_id,
                    "value": r["value"],
                    "shap": r["shap"],
                    "direction": direction,
                    "n_occurrences": int(n_occ),
                    "example_center_atom": (
                        None if center_atom is None else int(center_atom)
                    ),
                    "example_radius": None if rad is None else int(rad),
                    "example_fragment_smiles": frag_smiles,
                }
            )
        return out

    payload = {
        "task": "toxicity_explanation_from_morgan_bits",
        "input_smiles": smiles,
        "fingerprint": {
            "kind": "morgan_count_fp_hashed",
            "radius": int(radius),
            "fp_size": int(FP_SIZE),
        },
        "model_output": {"p_toxic_class1": proba, "base_value": base_v},
        "top_contributors": {
            "push_toxic": _enrich(df_pos, "push_toxic"),
            "push_non_toxic": _enrich(df_neg, "push_non_toxic"),
        },
        "notes": [
            "Positive SHAP -> increases predicted toxicity probability; negative SHAP -> decreases it.",
            "Bit IDs are hashed; a single bit can correspond to multiple substructures (see n_occurrences).",
            "example_fragment_smiles is one representative environment (first occurrence) extracted from RDKit bitInfo.",
        ],
    }

    if include_descriptors:
        # attach descriptor-level SHAP too (not atom-level)
        desc_names = DESCRIPTORS
        desc_vals = x[: len(DESCRIPTORS)]
        desc_shap = shap_1d[: len(DESCRIPTORS)]
        desc_rows = []
        for name, v, s in zip(desc_names, desc_vals, desc_shap):
            desc_rows.append(
                {
                    "type": "rdkit2d_descriptor",
                    "name": str(name),
                    "value": (
                        None if pd.isna(v) else round(float(v), feature_value_precision)
                    ),
                    "shap": round(float(s), shap_precision),
                    "direction": "push_toxic" if float(s) > 0 else "push_non_toxic",
                }
            )
        payload["descriptor_contributors"] = desc_rows

    if save_json_path is not None:
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    prompt_block = None
    if as_prompt:
        compact = dict(payload)
        # keep it prompt-friendly
        if "descriptor_contributors" in compact and not include_descriptors:
            compact.pop("descriptor_contributors", None)
        prompt_block = (
            "You are given a model explanation payload.\n"
            "Explain in clear chemistry terms which STRUCTURAL motifs (fingerprint fragments) push the model toward toxic vs non-toxic.\n"
            "Use only the provided fragments; do not invent mechanisms.\n\n"
            "PAYLOAD:\n" + json.dumps(compact, ensure_ascii=False, indent=2)
        )

    return payload, prompt_block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--model", default="gb_model.pkl")
    ap.add_argument("--top_k", type=int, default=15)
    ap.add_argument("--radius", type=int, default=MORGAN_RADIUS)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--include_descriptors", type=int, default=0)
    args = ap.parse_args()

    payload, prompt = explain_smiles_bits_for_llm(
        args.smiles,
        model_path=args.model,
        top_k=args.top_k,
        as_prompt=True,
        save_json_path=args.out_json,
        include_descriptors=bool(args.include_descriptors),
        radius=args.radius,
    )

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if prompt:
        print("\n\n---PROMPT BLOCK (copy/paste)---\n")
        print(prompt)


if __name__ == "__main__":
    main()
