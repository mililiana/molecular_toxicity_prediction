import joblib
from rdkit.Chem import rdFingerprintGenerator
import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
import numpy as np
from rdkit.Chem import DataStructs
from rdkit.Chem import PandasTools

gb_loaded = joblib.load("gb_model.pkl")
ecfp6gen = rdFingerprintGenerator.GetMorganGenerator(
    radius=6, fpSize=2048, countSimulation=True
)


def remove_salts(smiles):
    if pd.isna(smiles) or not isinstance(smiles, str) or len(smiles.strip()) == 0:
        return smiles

    try:
        # create RDKit molecule
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles

        # use RDKit's salt remover
        remover = SaltRemover.SaltRemover()
        mol_desalted = remover.StripMol(mol)

        # If there are still multiple fragments, keep the largest
        frags = Chem.GetMolFrags(mol_desalted, asMols=True)
        if len(frags) > 1:
            # get the largest fragment by number of atoms
            largest_frag = max(frags, key=lambda m: m.GetNumAtoms())

            # return the largest fragment (parent molecule).
            return Chem.MolToSmiles(largest_frag)
        else:
            return Chem.MolToSmiles(mol_desalted)
    except:
        return smiles


def get_2d_descriptors(df):
    descriptors = [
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

    # create a descriptor calculator containing the descriptors specified in the list
    calculator = MolecularDescriptorCalculator(descriptors)

    # Compute descriptors for each molecule in the df by using apply() and the calculator object
    properties = df["Molecule"].apply(calculator.CalcDescriptors)

    # create a dataframe containing the computed descriptors
    return pd.DataFrame(properties.tolist(), columns=descriptors)


def fp_to_array(fp):
    arr = np.zeros((1,))
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def get_fingerprints(df):

    ecfp6_fps = [fp_to_array(ecfp6gen.GetCountFingerprint(m)) for m in df]

    return pd.DataFrame(
        ecfp6_fps, columns=[f"ecfp6_{i}" for i in range(len(ecfp6_fps[0]))]
    )


def prediction(smiles):
    smiles = [remove_salts(x) for x in smiles]
    df = pd.DataFrame(smiles, columns=["smiles"])
    PandasTools.AddMoleculeColumnToFrame(df, smilesCol="smiles", molCol="Molecule")
    descriptors = get_2d_descriptors(df)
    fingerprints = get_fingerprints(df["Molecule"])

    features = pd.concat(
        [
            descriptors,
            fingerprints,
        ],
        axis=1,
    )

    prediction = gb_loaded.predict_proba(features)[:, 1]

    return prediction
