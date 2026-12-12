# Molecular Intelligence

An educational AI-assisted molecular research prototype combining cheminformatics, supervised machine learning, and interactive model evaluation.

## V1 — academic prototype

The application uses the BACE benchmark, RDKit, Morgan fingerprints (radius 2, 2,048 bits), a Random Forest classifier, and Streamlit.

Features in the recovered application source:
- SMILES parsing and 2D molecular visualization
- Molecular descriptors and optional computed conformer
- Dataset exploration and class distribution
- Predicted dataset classes and model scores
- Random-split and scaffold-split evaluation displays

## Repository status

This is a partial archive of the completed academic prototype. The Streamlit source was recovered from a previously uploaded copy; the original training scripts, dataset, trained model, model metadata, and evaluation artifacts have not yet been imported. The application cannot run end-to-end without its required artifacts. No evaluation has been independently rerun for this repository.

## Local setup

Python 3.11 is the original development environment. Create a virtual environment and install the inferred application dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Restore the original project artifacts from a trusted local copy:

```text
data/bace.csv
models/randomforest_morgan.joblib
models/morgan_model_metadata.json
results/morgan_model_summary.json
results/scaffold_evaluation.json
results/randomforest_confusion_matrix.png
results/scaffold_confusion_matrix.png
```

Verify dataset redistribution rights and use only trusted serialized model artifacts. The first three files are required by the application; evaluation files are optional for startup.

```powershell
python -m streamlit run app.py
```

## Scientific scope

Model outputs are predictions of benchmark labels, not proof of protein binding, therapeutic efficacy, toxicity, safety, or clinical benefit. Model scores are not necessarily calibrated probabilities. Scaffold separation alone does not establish robust generalization.

## Future direction

V2 is planned as an integrated molecular research platform with reproducible data ingestion, model comparisons, graph neural networks, validated property prediction, evidence retrieval, experiment tracking, and production-oriented engineering. These are proposed capabilities, not completed features.

## References

- Wu et al. (2018), MoleculeNet, DOI: 10.1039/C7SC02664A.
- Rogers and Hahn (2010), Extended-Connectivity Fingerprints, DOI: 10.1021/ci100050t.
- Breiman (2001), Random Forests, DOI: 10.1023/A:1010933404324.
- RDKit: https://www.rdkit.org/
- scikit-learn: https://scikit-learn.org/
