from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, AllChem, Draw
import uvicorn
import os

app = FastAPI(title="Molecule Optimization API")

model = None
reducer = None
df_clean = None


class MoleculeInput(BaseModel):
    smiles: str


@app.on_event("startup")
def load_artifacts():
    global model, reducer, df_clean
    if os.path.exists("data/gb_model.pkl"):
        model = joblib.load("data/gb_model.pkl")
        print("GB Model loaded successfully.")
    elif os.path.exists("data/model.pkl"):
        model = joblib.load("data/model.pkl")
        print("Model loaded successfully.")
    else:
        print("ERROR: data/gb_model.pkl (or model.pkl) not found!")

    if os.path.exists("data/tsne_reducer.pkl"):
        reducer = joblib.load("data/tsne_reducer.pkl")
        print("t-SNE Reducer loaded successfully.")
    elif os.path.exists("data/umap_reducer.pkl"):
        # Fallback
        reducer = joblib.load("data/umap_reducer.pkl")
        print("UMAP Reducer loaded successfully.")
    else:
        print("ERROR: data/tsne_reducer.pkl (and umap variant) not found!")

    if os.path.exists("data/clean_data.csv"):
        df_clean = pd.read_csv("data/clean_data.csv")
        print("Data loaded successfully.")
    else:
        print("ERROR: data/clean_data.csv not found!")


def remove_salts(smiles):
    from rdkit.Chem import SaltRemover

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


def generate_features(mol):
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
    from rdkit.Chem import DataStructs

    # 1. Calculate 2D Descriptors
    descriptors_list = [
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
    calculator = MolecularDescriptorCalculator(descriptors_list)
    desc_vals = list(calculator.CalcDescriptors(mol))

    # 2. Calculate ECFP6 Counts
    ecfp6gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=6, fpSize=2048, countSimulation=True
    )
    fp = ecfp6gen.GetCountFingerprint(mol)
    arr = np.zeros((1,))
    DataStructs.ConvertToNumpyArray(fp, arr)
    fp_vals = arr.tolist()

    # 3. Concatenate
    return np.array([desc_vals + fp_vals])


# Keeping get_ecfp4 for backward naming compatibility if needed, but it's now legacy
def get_ecfp4(mol):
    # This was the old one, but we are moving to new features.
    # We'll leave it simple or redirect if necessary.
    from rdkit.Chem import rdFingerprintGenerator

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = mfpgen.GetFingerprint(mol)
    return np.array(fp).reshape(1, -1)


@app.post("/predict")
def predict_toxicity(input: MoleculeInput):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Remove salts first
    clean_smiles = remove_salts(input.smiles)
    mol = Chem.MolFromSmiles(clean_smiles)

    if not mol:
        print(f"Failed to parse cleaned SMILES: {clean_smiles}")
        # Fallback to original if cleaning failed somehow to produce valid mol
        mol = Chem.MolFromSmiles(input.smiles)

    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES")

    # Use new feature generation
    features = generate_features(mol)

    if hasattr(model, "feature_names_in_"):
        try:
            df_features = pd.DataFrame(features, columns=model.feature_names_in_)
            prob = model.predict_proba(df_features)[0][1]
        except:
            prob = model.predict_proba(features)[0][1]
    else:
        prob = model.predict_proba(features)[0][1]
    prediction = int(prob > 0.5)

    return {"is_toxic": bool(prediction), "toxicity_probability": float(prob)}


@app.post("/properties")
def calculate_properties(input: MoleculeInput):
    clean_smiles = remove_salts(input.smiles)
    mol = Chem.MolFromSmiles(clean_smiles)
    if not mol:
        # Fallback
        mol = Chem.MolFromSmiles(input.smiles)

    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES")

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)

    # Lipinski Rules
    violations = 0
    violations_list = []

    if hbd > 5:
        violations += 1
        violations_list.append(f"Donors({hbd} > 5)")
    if hba > 10:
        violations += 1
        violations_list.append(f"Acceptors ({hba} > 10)")
    if mw >= 500:
        violations += 1
        violations_list.append(f"Molecular weight({mw:.2f} >= 500)")
    if logp > 5:
        violations += 1
        violations_list.append(f"LogP ({logp:.2f} > 5)")

    return {
        "MW": mw,
        "LogP": logp,
        "HBD": hbd,
        "HBA": hba,
        "Lipinski_Violations": violations,
        "Violations_Details": violations_list,
    }


@app.post("/visualize")
def visualize_chemical_space(input: MoleculeInput):
    if reducer is None:
        raise HTTPException(status_code=503, detail="Reductor not loaded")

    clean_smiles = remove_salts(input.smiles)
    mol = Chem.MolFromSmiles(clean_smiles)
    if not mol:
        mol = Chem.MolFromSmiles(input.smiles)

    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES")

    fp = get_ecfp4(mol)
    embedding = reducer.transform(fp)

    return {
        "x": float(embedding[0][0]),
        "y": float(embedding[0][1]),
        "z": float(embedding[0][2]),
    }


class ExplainInput(BaseModel):
    smiles: str
    api_key: str


@app.post("/explain_toxicity_gemini")
@app.post("/explain_toxicity_gemini")
def explain_toxicity_with_gemini(input: ExplainInput):
    from google import genai
    from rdkit.Chem import Descriptors, Lipinski
    from rdkit.Chem.Draw import SimilarityMaps
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    if not input.api_key:
        return {"explanation": "Please provide a Google Gemini API Key."}

    try:
        client = genai.Client(api_key=input.api_key)

        clean_smiles = remove_salts(input.smiles)
        mol = Chem.MolFromSmiles(clean_smiles)
        if not mol:
            mol = Chem.MolFromSmiles(input.smiles)

        if not mol:
            return {"explanation": "Invalid SMILES structure."}

        props = {
            "LogP": Descriptors.MolLogP(mol),
            "TPSA": Descriptors.TPSA(mol),
            "MW": Descriptors.MolWt(mol),
            "HBD": Lipinski.NumHDonors(mol),
            "HBA": Lipinski.NumHAcceptors(mol),
        }

        high_risk_zones = "N/A"
        prob = 0.0

        if model:
            # 1. Main Prediction
            full_features = generate_features(mol)

            # Predict
            if hasattr(model, "feature_names_in_"):
                try:
                    df_features = pd.DataFrame(
                        full_features, columns=model.feature_names_in_
                    )
                    prob = float(model.predict_proba(df_features)[0][1])
                except:
                    prob = float(model.predict_proba(full_features)[0][1])
            else:
                prob = float(model.predict_proba(full_features)[0][1])

            # 2. Visual Attribution (Similarity Map) logic for context
            current_descriptors = full_features[0, :17]

            def fp_func(m, i=-1):
                gen = rdFingerprintGenerator.GetMorganGenerator(
                    radius=6, fpSize=2048, countSimulation=True
                )
                return gen.GetCountFingerprint(m, fromAtoms=[i] if i != -1 else [])

            def pred_func(fp):
                arr = np.zeros((2048,), dtype=np.float64)
                DataStructs.ConvertToNumpyArray(fp, arr)
                full_vec = np.concatenate([current_descriptors, arr]).reshape(1, -1)
                if hasattr(model, "feature_names_in_"):
                    try:
                        df_vec = pd.DataFrame(full_vec, columns=model.feature_names_in_)
                        return float(model.predict_proba(df_vec)[0][1])
                    except Exception:
                        pass
                try:
                    return float(model.predict_proba(full_vec)[0][1])
                except Exception:
                    return 0.0

            try:
                weights = SimilarityMaps.GetAtomicWeightsForModel(
                    mol, fp_func, pred_func
                )
                atom_risks = []
                indexed_weights = sorted(
                    enumerate(weights), key=lambda x: x[1], reverse=True
                )
                for idx, w in indexed_weights[:5]:
                    if w > 0.05:
                        symbol = mol.GetAtomWithIdx(idx).GetSymbol()
                        atom_risks.append(f"{symbol}{idx} (Weight: {w:.2f})")

                if atom_risks:
                    high_risk_zones = ", ".join(atom_risks)
                else:
                    high_risk_zones = "No specific atoms highlighted strongly."
            except Exception:
                high_risk_zones = "Visual attribution unavailable."

        prompt_path = "prompts/toxicity_explanation.txt"
        prompt_template = ""
        if os.path.exists(prompt_path):
            with open(prompt_path, "r") as f:
                prompt_template = f.read()

        pred_class = "Toxic" if prob > 0.5 else "Safe"

        try:
            prompt = prompt_template.format(
                smiles=input.smiles,
                high_risk_zones=high_risk_zones,
                logp=f"{props['LogP']:.2f}",
                tpsa=f"{props['TPSA']:.2f}",
                prediction_class=f"{pred_class} (Probability: {prob:.1%})",
            )
        except Exception:
            prompt = f"Explain toxicity for {input.smiles}. Pred: {pred_class}. Evidence: {high_risk_zones}."

        # Use retry helper
        explanation = call_gemini_with_retry(client, "gemini-3-flash-preview", prompt)

        return {"explanation": explanation}
    except Exception as e:
        return {"explanation": f"Error calling Gemini API: {str(e)}"}


class ValidateInput(BaseModel):
    smiles: str
    api_key: str


@app.post("/validate_smiles")
def validate_smiles(input: ValidateInput):
    from google import genai
    import base64
    from io import BytesIO

    from rdkit import rdBase

    # Block RDKit logs to avoid flooding stderr with specific validation errors
    # found during the "try sanitize" step
    block = rdBase.BlockLogs()

    # 1. try default sanitize
    mol = Chem.MolFromSmiles(input.smiles)
    if mol:
        del block
        return {"valid": True, "explanation": "Valid Structure", "image": None}

    # 2. If invalid, try parsing without sanitization to find the specific error
    mol_unsanitized = Chem.MolFromSmiles(input.smiles, sanitize=False)
    del block  # Restore logs

    if not mol_unsanitized:
        # If even raw parsing fails
        return {
            "valid": False,
            "explanation": "Critical Error: Unable to parse string format.",
            "image": None,
        }

    problems = Chem.DetectChemistryProblems(mol_unsanitized)

    if not problems:
        return {
            "valid": False,
            "explanation": "Unknown Error during sanitization",
            "image": None,
        }

    # Get first problem details
    problem = problems[0]
    error_msg = problem.Message()
    atom_idx = -1
    if hasattr(problem, "GetAtomIdx"):
        atom_idx = problem.GetAtomIdx()

    # Generate highlighted image
    import matplotlib.pyplot as plt

    img = Draw.MolToImage(
        mol_unsanitized,
        size=(400, 400),
        highlightAtoms=[atom_idx] if atom_idx != -1 else [],
    )

    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    # 3. Ask Gemini for explanation
    bot_response = f"RDKit Error: {error_msg}"
    if input.api_key:
        try:
            client = genai.Client(api_key=input.api_key)

            prompt_path = "prompts/validation_error.txt"
            if os.path.exists(prompt_path):
                with open(prompt_path, "r") as f:
                    prompt_template = f.read()

                prompt = prompt_template.format(
                    smiles=input.smiles, error_msg=error_msg, atom_idx=atom_idx
                )
            else:
                prompt = (
                    f"Explain chemistry error '{error_msg}' for SMILES {input.smiles}"
                )

            # Use retry helper
            bot_response = call_gemini_with_retry(
                client, "gemini-3-flash-preview", prompt
            )

        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                bot_response += "\n\n(Note: The AI expert is currently overloaded. Please try again in a minute.)"
            else:
                bot_response += f"\n(AI Error: {str(e)})"

    return {"valid": False, "explanation": bot_response, "image": img_str}


def call_gemini_with_retry(client, model, prompt, max_retries=5):
    import time
    import random

    for i in range(max_retries):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text
        except Exception as e:
            # Check for rate limit (429) or overloaded (503)
            # The error string usually contains the code or status
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "503" in err_str:
                if i == max_retries - 1:
                    raise e  # Give up after last try

                # Exponential backoff + jitter:
                # i=0: 6s
                # i=1: 12s
                # i=2: 24s
                # i=3: 48s
                # i=4: 96s
                # This easily covers a 60s quota block.
                wait_time = (2**i) * 6 + random.uniform(0, 1)
                print(f"Gemini Rate Limit hit. Retrying in {wait_time:.1f}s...")
                time.sleep(wait_time)
            else:
                raise e  # Not a temporary error, raise immediately
    return "Error: Failed to generate response after retries."


@app.post("/explain_visual")
def explain_visual_attribution(input: MoleculeInput):
    from rdkit.Chem.Draw import SimilarityMaps
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from io import BytesIO
    import base64

    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    clean_smiles = remove_salts(input.smiles)
    mol = Chem.MolFromSmiles(clean_smiles)
    if not mol:
        mol = Chem.MolFromSmiles(input.smiles)

    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES")

    # wrapper for SimilarityMaps
    full_features = generate_features(mol)
    current_descriptors = full_features[0, :17]

    def fp_func(m, i=-1):
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=6, fpSize=2048, countSimulation=True
        )
        return gen.GetCountFingerprint(m, fromAtoms=[i] if i != -1 else [])

    def pred_func(fp):
        arr = np.zeros((2048,), dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fp, arr)
        full_vec = np.concatenate([current_descriptors, arr]).reshape(1, -1)

        if hasattr(model, "feature_names_in_"):
            try:
                df_vec = pd.DataFrame(full_vec, columns=model.feature_names_in_)
                return float(model.predict_proba(df_vec)[0][1])
            except Exception:
                pass

        try:
            return float(model.predict_proba(full_vec)[0][1])
        except Exception:
            return 0.0

    d = Draw.MolDraw2DCairo(500, 500)
    SimilarityMaps.GetSimilarityMapForModel(
        mol, fp_func, pred_func, draw2d=d, colorMap="RdYlGn_r"
    )
    d.FinishDrawing()
    png_data = d.GetDrawingText()

    img_str = base64.b64encode(png_data).decode("utf-8")

    return {"image": img_str}


@app.post("/visualize_bits")
def visualize_important_bits(input: MoleculeInput):
    from viz_ecfp_bits import draw_structure_with_top_bits
    from io import BytesIO
    import base64

    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    clean_smiles = remove_salts(input.smiles)
    if not clean_smiles:
        clean_smiles = input.smiles

    try:
        # Generate the single highlighted structure
        img, top_bits, meta = draw_structure_with_top_bits(
            clean_smiles, model, top_k=3, radius=6  # Max 3 as requested
        )

        if img is None:
            return {"image": None, "message": "No significant toxic fragments found."}

        # Check if img is already bytes (e.g. PNG data)
        if isinstance(img, bytes):
            img_str = base64.b64encode(img).decode("utf-8")
        else:
            # Assume it is a PIL Image
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

        return {"image": img_str}
    except Exception as e:
        print(f"Bit viz error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
