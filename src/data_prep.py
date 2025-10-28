import io, pandas as pd, numpy as np, yaml, requests
from sklearn.model_selection import train_test_split
from storage import MinioStore

def load_config():
    with open("config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def download_csv(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))

def clean_telco(df: pd.DataFrame, target: str, id_col: str) -> pd.DataFrame:
    df = df.copy()
    if id_col in df: df = df.drop(columns=[id_col])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan), errors="coerce")
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
    df[target] = (df[target].astype(str).str.lower().isin(["yes","1","true"])).astype(int)
    return df

def main():
    cfg = load_config()
    ms = MinioStore(cfg["storage"]["minio"])
    df = download_csv(cfg["dataset"]["url"])
    df = clean_telco(df, cfg["dataset"]["target"], cfg["dataset"]["id_column"])
    ms.put_dataframe(df, cfg["storage"]["minio"]["bucket_raw"], "telco_cleaned.parquet")
    X = df.drop(columns=[cfg["dataset"]["target"]])
    y = df[cfg["dataset"]["target"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["train"]["test_size"], random_state=cfg["train"]["random_state"], stratify=y
    )
    import pandas as pd
    ms.put_dataframe(pd.concat([X_train, y_train], axis=1), cfg["storage"]["minio"]["bucket_feat"], "train.parquet")
    ms.put_dataframe(pd.concat([X_test, y_test], axis=1),   cfg["storage"]["minio"]["bucket_feat"], "test.parquet")

if __name__ == "__main__":
    main()
