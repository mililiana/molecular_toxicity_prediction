import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import SaltRemover, AllChem
from sklearn.metrics import roc_auc_score
import joblib
import os
import warnings

warnings.filterwarnings("ignore")


def remove_salts(smiles):
    if pd.isna(smiles) or not isinstance(smiles, str) or len(smiles.strip()) == 0:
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
    except:
        return smiles


def canonicalize_smiles(smiles):
    if pd.isna(smiles) or not isinstance(smiles, str) or len(smiles.strip()) == 0:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except:
        return None


def generate_ecfp4(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            from rdkit.Chem import rdFingerprintGenerator

            mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            fp = mfpgen.GetFingerprint(mol)
            return np.array(fp)
    except:
        pass
    return np.zeros(2048)


def main():
    print("Loading data...")
    if not os.path.exists("data/training_data.csv"):
        print(
            "Error: data/training_data.csv not found. Please ensure it is in the data/ folder."
        )
        return None

    df = pd.read_csv("data/training_data.csv")
    print(f"Initial rows: {len(df)}")

    print("Cleaning data (removing salts)...")
    df["smiles_desalted"] = df["smiles"].apply(remove_salts)

    print("Canonicalizing SMILES...")
    df["smiles_canonical"] = df["smiles_desalted"].apply(canonicalize_smiles)

    df_clean = df.dropna(subset=["smiles_canonical"])
    print(f"Rows after cleaning: {len(df_clean)}")

    print("Generating ECFP4 fingerprints...")
    X_fps = np.array([generate_ecfp4(s) for s in df_clean["smiles_canonical"]])

    model_path = "data/model.pkl"
    reducer_path = "data/umap_reducer.pkl"

    if not os.path.exists(model_path):
        print(
            f"Error: Model not found at {model_path}. Please place the trained model in the data/ directory."
        )
        return

    if not os.path.exists(reducer_path):
        print(
            f"Error: UMAP Reducer not found at {reducer_path}. Please place the reducer in the data/ directory."
        )
        return

    print("Loading existing models...")
    clf = joblib.load(model_path)
    reducer = joblib.load(reducer_path)

    if "ACTIVITY" in df_clean.columns:
        if df_clean["ACTIVITY"].dtype == "object":
            y = df_clean["ACTIVITY"].apply(lambda x: 1 if x == "Toxic" else 0).values
        else:
            y = df_clean["ACTIVITY"].values

        y_pred_proba = clf.predict_proba(X_fps)[:, 1]
        auc = roc_auc_score(y, y_pred_proba)
        print(f"Model Verification ROC-AUC (Full Set): {auc:.4f}")

    print("Generating 3D Coordinates...")
    embedding_transformed = reducer.transform(X_fps)

    df_clean["umap_x"] = embedding_transformed[:, 0]
    df_clean["umap_y"] = embedding_transformed[:, 1]
    df_clean["umap_z"] = embedding_transformed[:, 2]

    print("Saving artifacts...")
    df_clean.to_csv("data/clean_data.csv", index=False)

    print("Data preparation complete.")


if __name__ == "__main__":
    main()
