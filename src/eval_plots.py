import yaml, json, joblib
import pandas as pd, numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import matplotlib.pyplot as plt
from storage import MinioStore

def load_config():
    with open("config/config.yaml","r") as f: return yaml.safe_load(f)

def main():
    cfg = load_config()
    store = MinioStore(cfg["storage"]["minio"])
    te = store.get_dataframe(cfg["storage"]["minio"]["bucket_feat"], "test.parquet")
    y_col = cfg["dataset"]["target"]
    X_test, y_test = te.drop(columns=[y_col]), te[y_col]
    model = joblib.load("model.joblib")
    proba = model.predict_proba(X_test)[:,1]
    preds = (proba >= cfg["train"]["threshold"]).astype(int)
    fpr,tpr,_ = roc_curve(y_test, proba)
    prec, rec,_ = precision_recall_curve(y_test, proba)
    cm = confusion_matrix(y_test, preds)
    plt.figure(); plt.plot(fpr, tpr); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.grid(True); plt.savefig("roc_curve.png", dpi=160); plt.close()
    plt.figure(); plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve"); plt.grid(True); plt.savefig("pr_curve.png", dpi=160); plt.close()
    # Confusion matrix
    try:
        import seaborn as sns
        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d", cbar=False); plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
        plt.savefig("confusion_matrix.png", dpi=160); plt.close()
    except Exception:
        # fallback plain matplotlib
        import numpy as np
        plt.figure()
        plt.imshow(cm, cmap="Blues")
        for (i,j), val in np.ndenumerate(cm):
            plt.text(j, i, int(val), ha="center", va="center")
        plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
        plt.savefig("confusion_matrix.png", dpi=160); plt.close()

if __name__ == "__main__":
    main()
