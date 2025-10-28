import streamlit as st, pandas as pd, joblib, json, os, yaml
from storage import MinioStore

st.set_page_config(page_title="Churn Prediction", layout="wide")

@st.cache_resource
def load_everything():
    with open("config/config.yaml","r") as f: cfg = yaml.safe_load(f)
    store = MinioStore(cfg["storage"]["minio"])
    model = joblib.load("model.joblib")
    test = store.get_dataframe(cfg["storage"]["minio"]["bucket_feat"], "test.parquet")
    return cfg, model, test

cfg, model, test = load_everything()
st.title("🛎️ Churn Prediction Dashboard")

left, right = st.columns([2,3])

with left:
    st.subheader("Try a prediction")
    sample = test.drop(columns=[cfg["dataset"]["target"]]).sample(1, random_state=1).to_dict(orient="records")[0]
    values = {}
    for k,v in sample.items():
        if isinstance(v, (int,float)):
            values[k] = st.number_input(k, value=float(v))
        else:
            values[k] = st.text_input(k, value=str(v))
    X = pd.DataFrame([values])
    proba = model.predict_proba(X)[:,1][0]
    st.metric("Churn probability", f"{proba:.2%}")
    st.caption(f"Threshold @ {cfg['train']['threshold']} → predicted: {'Churn' if proba>=cfg['train']['threshold'] else 'Stay'}")

with right:
    st.subheader("Model performance")
    if os.path.exists("metrics.json"):
        st.json(json.load(open("metrics.json")))
    if os.path.exists("roc_curve.png"): st.image("roc_curve.png", caption="ROC curve")
    if os.path.exists("pr_curve.png"): st.image("pr_curve.png", caption="PR curve")
    if os.path.exists("confusion_matrix.png"): st.image("confusion_matrix.png", caption="Confusion Matrix")
