# Molecule Optimization Resource

This project provides a web-based tool for medicinal chemists to optimize molecules, predict cardiotoxicity, and visualize chemical space.

## Components

- **Backend**: FastAPI (`backend.py`) - Handles prediction, property calculation, and UMAP projection.
- **Frontend**: Streamlit (`app.py`) - User interface for input and visualization.
- **Data Prep**: (`prepare_data.py`) - Cleans data and trains models.

## Setup

1.  **Environment**: A virtual environment `venv` has been created and dependencies installed.
    ```bash
    source venv/bin/activate
    ```

2.  **Data & Models**: The `prepare_data.py` script has already run and generated:
    -   `clean_data.csv`
    -   `model.pkl` (Random Forest Classifier)
    -   `umap_reducer.pkl` (UMAP Reducer)

    If you need to regenerate them:
    ```bash
    python prepare_data.py
    ```

## Running the Demo

You need to run the Backend and Frontend in separate terminals.

### 1. Start the Backend
```bash
./venv/bin/uvicorn backend:app --host 0.0.0.0 --port 8000
```
Wait for "Application startup complete".

### 2. Start the Frontend
Open a new terminal:
```bash
./venv/bin/streamlit run app.py
```

The Streamlit app should open in your browser automatically (usually at `http://localhost:8501`).

## Features

- **SMILES Input**: Enter a SMILES string (e.g., Aspirin: `CC(=O)Oc1ccccc1C(=O)O`).
- **Structure**: 2D visualization of the molecule.
- **Toxicity**: Probability of cardiotoxicity based on the trained Random Forest model.
- **Properties**: Molecular Weight, LogP, H-Bond descriptors, and Lipinski Rule checks.
- **Chemical Space**: Interactive Scatter plot showing where your molecule lies relative to the training dataset (colored by toxicity).
