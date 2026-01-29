from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski


def check_lipinski_rule(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return "not valid"

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)

    violations = []

    if hbd > 5:
        violations.append(f"Donors({hbd} > 5)")
    if hba > 10:
        violations.append(f"Acceptors ({hba} > 10)")
    if mw >= 500:
        violations.append(f"Molecular weight({mw:.2f} >= 500)")
    if logp > 5:
        violations.append(f"LogP ({logp:.2f} > 5)")
    is_compliant = len(violations) <= 1

    result = {
        "Valid": is_compliant,
        "Violations": len(violations),
        "Violations list": violations,
        "Details": {
            "MW": round(mw, 2),
            "LogP": round(logp, 2),
            "H-Donors": hbd,
            "H-Acceptors": hba,
        },
    }

    return result


caffeine_smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

print(check_lipinski_rule(caffeine_smiles))

print("\n")

cyclosporine_smiles = "CC[C@H]1C(=O)N(CC(=O)N([C@H](C(=O)N[C@H](C(=O)N([C@H](C(=O)N[C@H](C(=O)N[C@@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N1)[C@@H]([C@H](C)C/C=C/C)O)C)C(C)C)C)CC(C)C)C)CC(C)C)C)C)C)CC(C)C)C)C(C)C)CC(C)C)C)C"
print(check_lipinski_rule(cyclosporine_smiles))
