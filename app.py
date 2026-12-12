from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, Descriptors, Lipinski
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bace.csv"
MODEL = ROOT / "models" / "randomforest_morgan.joblib"
META = ROOT / "models" / "morgan_model_metadata.json"
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Molecular Intelligence | Prasad Moogi",
    page_icon="⚗️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
 background: radial-gradient(ellipse at top left,#19383d,#0b1419 58%,#080d11);
 color:#edf5f5;
}
section[data-testid="stSidebar"] {
 background:#0d171c;
 border-right:1px solid #294047;
}
.block-container {max-width:1320px;padding-top:2rem}
.hero {
 padding:1.8rem;border:1px solid #315057;border-radius:24px;
 background:linear-gradient(120deg,#173b40,#101d23);
 margin-bottom:1.2rem;
}
.eyebrow {color:#65e3c5;font-weight:800;letter-spacing:.16em;font-size:.8rem}
.hero h1 {font-size:clamp(2.2rem,4vw,3.8rem);margin:.5rem 0}
.hero p {color:#b6c9cd;font-size:1.05rem;max-width:780px}
div[data-testid="stMetric"] {
 background:#122127;border:1px solid #2a4248;
 padding:1rem;border-radius:16px;
}
.stButton button[kind="primary"] {
 background:#65e3c5;color:#071313;border:0;font-weight:750;
}
</style>
""", unsafe_allow_html=True)

missing = [str(p) for p in (DATA, MODEL, META) if not p.exists()]
if missing:
    st.error("Required project files are missing. Keep data/, models/, and results/ beside app.py.")
    for item in missing:
        st.code(item)
    st.stop()

@st.cache_resource
def load_model():
    with open(META, encoding="utf-8") as f:
        metadata = json.load(f)
    return joblib.load(MODEL), metadata

@st.cache_data
def load_data():
    return pd.read_csv(DATA)

model, metadata = load_model()
df = load_data()
radius = int(metadata.get("fingerprint_radius", 2))
bits = int(metadata.get("fingerprint_bits", 2048))

@st.cache_resource
def make_generator():
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=bits
    )

def parse_smiles(smiles):
    if not smiles or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())

def fingerprint(mol):
    fp = make_generator().GetFingerprint(mol)
    arr = np.zeros((bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.reshape(1, -1)

def predict_molecule(mol):
    features = fingerprint(mol)
    predicted = int(model.predict(features)[0])
    scores = model.predict_proba(features)[0]
    classes = list(model.named_steps["classifier"].classes_)
    return predicted, {
        int(label): float(score)
        for label, score in zip(classes, scores)
    }

def draw_molecule(mol):
    drawer = rdMolDraw2D.MolDraw2DCairo(850, 520)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()

def read_json(path):
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

with st.sidebar:
    st.markdown("## ⚗ MOOGI")
    st.caption("MOLECULAR INTELLIGENCE")
    page = st.radio("Navigate", [
        "Overview",
        "Molecule Explorer",
        "Dataset & Chemistry",
        "Model Evaluation",
        "How It Works",
        "Limitations & Roadmap"
    ])
    st.divider()
    st.caption("PERSONAL RESEARCH PROJECT")
    st.caption("BACE benchmark · RDKit · Random Forest")
    st.caption(f"Morgan radius {radius} · {bits:,} bits")

st.markdown("""
<div class="hero">
<div class="eyebrow">PRASAD MOOGI · AI FOR MOLECULAR RESEARCH</div>
<h1>Molecular Intelligence</h1>
<p>An inspectable cheminformatics and machine-learning prototype,
from molecular structure to benchmark evaluation.</p>
<span style="color:#8fe8d5">
RDKit chemistry &nbsp; • &nbsp; Morgan fingerprints &nbsp; • &nbsp;
Random Forest &nbsp; • &nbsp; Scaffold evaluation
</span>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Educational research prototype. Predicted classes and model scores "
    "are not proof of binding, drug efficacy, safety, or clinical benefit."
)

if page == "Overview":
    st.subheader("A molecular workflow, made inspectable")
    a, b, c, d = st.columns(4)
    a.metric("Dataset records", f"{len(df):,}")
    b.metric("Dataset columns", f"{df.shape[1]:,}")
    c.metric("Classifier", "Random Forest")
    d.metric("Fingerprint", f"{bits:,} bits")

    st.markdown("### From molecule to model output")
    cols = st.columns(4)
    stages = [
        ("01 · Molecule", "Enter a SMILES string and parse its structure."),
        ("02 · Representation", "Encode local molecular environments."),
        ("03 · Classifier", "Estimate a dataset class using the trained model."),
        ("04 · Evaluation", "Inspect held-out metrics and scaffold results.")
    ]
    for col, (title, detail) in zip(cols, stages):
        with col:
            st.markdown(f"**{title}**")
            st.write(detail)

    st.info(
        "This demonstrates cheminformatics and supervised learning. "
        "It is not an automated drug-design or clinical decision system."
    )

elif page == "Molecule Explorer":
    st.subheader("Explore a molecule")
    st.write(
        "Aspirin is a SMILES-format example, not a BACE candidate recommendation."
    )
    smiles = st.text_area(
        "Molecular SMILES", "CC(=O)Oc1ccccc1C(=O)O", height=90
    )

    if st.button("Analyze molecule", type="primary", use_container_width=True):
        mol = parse_smiles(smiles)
        if mol is None:
            st.error("RDKit could not parse this SMILES. Check its syntax.")
        else:
            predicted, scores = predict_molecule(mol)
            left, right = st.columns([1.1, 1])

            with left:
                st.markdown("#### 2D chemical structure")
                st.image(
                    draw_molecule(mol),
                    use_container_width=True,
                    caption="2D depiction generated by RDKit"
                )
                st.code(Chem.MolToSmiles(mol))

            with right:
                st.markdown("#### Model output")
                st.metric("Predicted dataset class", str(predicted))
                st.metric("Model score · class 1", f"{scores.get(1, 0):.1%}")
                st.bar_chart(pd.DataFrame(
                    {"Model score": [scores.get(0, 0), scores.get(1, 0)]},
                    index=["Class 0", "Class 1"]
                ))
                st.caption(
                    "These are scores for dataset labels, not calibrated "
                    "clinical probabilities."
                )

            st.markdown("#### Molecular properties")
            properties = {
                "Molecular weight (Da)": round(Descriptors.MolWt(mol), 2),
                "LogP estimate": round(Descriptors.MolLogP(mol), 2),
                "H-bond donors": int(Lipinski.NumHDonors(mol)),
                "H-bond acceptors": int(Lipinski.NumHAcceptors(mol)),
                "Rotatable bonds": int(Lipinski.NumRotatableBonds(mol)),
                "Heavy atoms": int(mol.GetNumHeavyAtoms()),
                "Morgan bits set": int(fingerprint(mol).sum())
            }
            st.dataframe(
                pd.DataFrame(properties.items(), columns=["Property", "Value"]),
                hide_index=True,
                use_container_width=True
            )

            try:
                from rdkit.Chem import AllChem
                with st.expander("Optional 3D conformer"):
                    if st.button("Generate computational conformer"):
                        mol3d = Chem.AddHs(mol)
                        status = AllChem.EmbedMolecule(mol3d, randomSeed=42)
                        if status == 0:
                            AllChem.MMFFOptimizeMolecule(mol3d)
                            st.caption(
                                "This is a computed conformer, not an "
                                "experimental structure or binding pose."
                            )
                            st.code(Chem.MolToMolBlock(mol3d))
                        else:
                            st.warning("RDKit could not generate a conformer.")
            except ImportError:
                pass

elif page == "Dataset & Chemistry":
    st.subheader("BACE benchmark dataset")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", f"{df.shape[1]:,}")
    c.metric(
        "Target classes",
        str(df["Class"].nunique()) if "Class" in df else "N/A"
    )

    if "Class" in df:
        counts = df["Class"].value_counts().sort_index()
        left, right = st.columns(2)
        with left:
            st.markdown("#### Class distribution")
            st.bar_chart(counts)
        with right:
            st.dataframe(pd.DataFrame({
                "Count": counts,
                "Share (%)": (counts / len(df) * 100).round(2)
            }), use_container_width=True)

    columns = [
        col for col in ["mol", "Class", "CID", "pIC50", "Model"]
        if col in df.columns
    ]
    st.markdown("#### Sample molecular records")
    st.dataframe(df[columns].head(30), hide_index=True, use_container_width=True)
    st.caption(
        "Confirm the original dataset's label definition before "
        "assigning biological interpretation."
    )

elif page == "Model Evaluation":
    st.subheader("Evidence before interpretation")
    random = read_json(RESULTS / "morgan_model_summary.json")
    scaffold = read_json(RESULTS / "scaffold_evaluation.json")

    if random:
        st.markdown("#### Stratified random split")
        st.caption("80/20 split · Morgan radius 2 · 2,048 bits")
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [
            ("Accuracy", "accuracy"), ("Precision", "precision"),
            ("Recall", "recall"), ("F1-score", "f1")
        ]):
            col.metric(label, f"{random[key]:.1%}")
        st.caption(
            f"Train: {random.get('train_rows', '—')} · "
            f"Test: {random.get('test_rows', '—')}"
        )

    if scaffold:
        st.markdown("#### Scaffold-split evaluation")
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [
            ("Accuracy", "accuracy"), ("Precision", "precision"),
            ("Recall", "recall"), ("F1-score", "f1"), ("ROC-AUC", "roc_auc")
        ]):
            if key in scaffold:
                col.metric(label, f"{scaffold[key]:.3f}")
        st.caption(
            f"Train/test molecules: {scaffold.get('train_rows', '—')} / "
            f"{scaffold.get('test_rows', '—')} · "
            f"Scaffold overlap: {scaffold.get('scaffold_overlap', 'not recorded')}"
        )

    if random and scaffold:
        keys = ["accuracy", "precision", "recall", "f1"]
        labels = ["Accuracy", "Precision", "Recall", "F1"]
        comparison = pd.DataFrame({
            "Metric": labels,
            "Random split": [random[k] for k in keys],
            "Scaffold split": [scaffold[k] for k in keys]
        }).set_index("Metric")
        st.markdown("#### Evaluation protocol comparison")
        st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)
        st.bar_chart(comparison)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Random-split confusion matrix")
        path = RESULTS / "randomforest_confusion_matrix.png"
        if path.exists():
            st.image(str(path), use_container_width=True)
        else:
            st.info("Image not found.")
    with right:
        st.markdown("#### Scaffold-split confusion matrix")
        path = RESULTS / "scaffold_confusion_matrix.png"
        if path.exists():
            st.image(str(path), use_container_width=True)
        else:
            st.info("Image not found.")

    st.info(
        "Random and scaffold evaluations use different test sets. One scaffold "
        "split is not proof of robust generalization; repeated evaluation and "
        "independent experimental validation are still needed."
    )

elif page == "How It Works":
    st.subheader("The prediction pipeline")
    stages = [
        ("01 · Input", "SMILES is a text notation for molecular structure."),
        ("02 · Parse", "RDKit converts the text into a molecular graph."),
        ("03 · Fingerprint", f"Morgan radius {radius} encodes local environments into {bits:,} bits."),
        ("04 · Predict", "The trained Random Forest returns a class and class-score estimates."),
        ("05 · Evaluate", "Random and scaffold splits test different forms of generalization."),
        ("06 · Review", "Independent experiments and expert review are needed for biological conclusions.")
    ]
    for title, detail in stages:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(detail)

    st.markdown("#### Evaluation metrics")
    st.write(
        "**Accuracy:** overall correctness. **Precision:** predicted positives "
        "that are positive in the labels. **Recall:** actual positives recovered. "
        "**F1:** balance of precision and recall. **ROC-AUC:** ranking "
        "discrimination across thresholds, not clinical utility."
    )

else:
    st.subheader("Limitations & research roadmap")
    st.markdown("#### Implemented")
    st.write(
        "SMILES parsing, Morgan fingerprints, Random Forest inference, "
        "molecular descriptors, dataset exploration, random-split metrics, "
        "and one scaffold-split evaluation."
    )
    st.markdown("#### Not implemented")
    st.write(
        "Molecular docking, protein-binding simulation, A* search, "
        "genetic-algorithm molecule generation, toxicity prediction, "
        "clinical efficacy prediction, or experimentally validated ranking."
    )
    st.markdown("#### Next research steps")
    for item in [
        "Verify label semantics against original dataset documentation.",
        "Repeat scaffold evaluation using documented seeds.",
        "Compare models on identical splits.",
        "Assess calibration and applicability domain.",
        "Validate against independent experimental data.",
        "Add a dedicated interactive 3D viewer with clear provenance."
    ]:
        st.markdown(f"- {item}")
    st.warning(
        "Model predictions do not establish binding, safety, drug efficacy, "
        "or clinical benefit."
    )

st.divider()
st.caption(
    "PRASAD MOOGI · Molecular Intelligence · Educational research prototype · "
    "Computational predictions require independent validation."
)
