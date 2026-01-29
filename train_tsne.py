import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import joblib
import os
from openTSNE import TSNE


def generate_ecfp4(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            fp = mfpgen.GetFingerprint(mol)
            return np.array(fp)
    except:
        pass
    return np.zeros(2048)


def main():
    print("Loading clean data...")
    if not os.path.exists("data/clean_data.csv"):
        print("Error: data/clean_data.csv not found.")
        return

    df = pd.read_csv("data/clean_data.csv")
    print(f"Loaded {len(df)} rows.")

    df = df.dropna(subset=["smiles_canonical"])

    print("Generating Fingerprints...")
    X_fps = np.array([generate_ecfp4(s) for s in df["smiles_canonical"]])

    print("Training t-SNE (3D)...")
    tsne = TSNE(
        n_components=3,
        perplexity=30,
        metric="euclidean",
        n_jobs=4,
        random_state=42,
        verbose=True,
        negative_gradient_method="bh",
    )

    embedding = tsne.fit(X_fps)

    df["tsne_x"] = embedding[:, 0]
    df["tsne_y"] = embedding[:, 1]
    df["tsne_z"] = embedding[:, 2]

    print(f"Saving updated data to data/clean_data.csv...")
    df.to_csv("data/clean_data.csv", index=False)

    output_path = "data/tsne_reducer.pkl"
    print(f"Saving t-SNE embedding to {output_path}...")
    joblib.dump(embedding, output_path)
    print("Done.")


if __name__ == "__main__":
    main()
