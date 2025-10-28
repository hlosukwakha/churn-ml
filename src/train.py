import os, yaml, json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
import mlflow, mlflow.sklearn
from storage import MinioStore

def load_config():
    with open("config/config.yaml","r") as f: return yaml.safe_load(f)

def build_model(cfg, X):
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler(with_mean=False))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True))])
    pre = ColumnTransformer([("num", num, num_cols),
                             ("cat", cat, cat_cols)])
    algo = cfg["train"]["algorithm"]
    if algo == "logistic_regression":
        clf = LogisticRegression(**cfg["train"]["logreg_params"], class_weight=cfg["train"]["class_weight"], max_iter=200)
    else:
        clf = RandomForestClassifier(**cfg["train"]["rf_params"], class_weight=cfg["train"]["class_weight"], random_state=cfg["train"]["random_state"])
    return Pipeline([("pre", pre), ("clf", clf)])

def main():
    cfg = load_config()
    # ENV override to ensure we hit port 5001
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    print(f"[trainer] Using MLflow tracking URI: {tracking_uri}", flush=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    store = MinioStore(cfg["storage"]["minio"])
    tr = store.get_dataframe(cfg["storage"]["minio"]["bucket_feat"], "train.parquet")
    te = store.get_dataframe(cfg["storage"]["minio"]["bucket_feat"], "test.parquet")
    y_col = cfg["dataset"]["target"]
    X_train, y_train = tr.drop(columns=[y_col]), tr[y_col]
    X_test,  y_test  = te.drop(columns=[y_col]), te[y_col]
    with mlflow.start_run():
        model = build_model(cfg, X_train)
        mlflow.log_params({**cfg["train"].get("rf_params",{}), **cfg["train"].get("logreg_params",{}),
                           "algorithm": cfg["train"]["algorithm"]})
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:,1]
        preds = (proba >= cfg["train"]["threshold"]).astype(int)
        metrics = {
          "roc_auc": float(roc_auc_score(y_test, proba)),
          "pr_auc": float(average_precision_score(y_test, proba)),
          "accuracy": float(accuracy_score(y_test, preds)),
          "f1": float(f1_score(y_test, preds))
        }
        for k,v in metrics.items(): mlflow.log_metric(k, v)
        joblib.dump(model, "model.joblib")
        mlflow.sklearn.log_model(model, artifact_path="model")
        with open("metrics.json","w") as f: json.dump(metrics,f, indent=2)
        mlflow.log_artifact("metrics.json")
        # push model to MinIO
        from minio import Minio
        cli = store.client
        with open("model.joblib","rb") as fh:
            data = fh.read()
        import io
        buf = io.BytesIO(data)
        cli.put_object(cfg["storage"]["minio"]["bucket_models"], "model.joblib", buf, length=len(data))
        print("Metrics:", metrics)

if __name__ == "__main__":
    main()
