import pandas as pd, io, pyarrow as pa, pyarrow.parquet as pq
from minio import Minio

class MinioStore:
    def __init__(self, cfg):
        self.client = Minio(
            cfg["endpoint"].replace("http://","").replace("https://",""),
            access_key=cfg["access_key"],
            secret_key=cfg["secret_key"],
            secure=cfg["endpoint"].startswith("https")
        )
        for b in (cfg["bucket_raw"], cfg["bucket_feat"], cfg["bucket_models"]):
            if not self.client.bucket_exists(b): self.client.make_bucket(b)
        self.cfg = cfg

    def put_dataframe(self, df: pd.DataFrame, bucket: str, key: str):
        table = pa.Table.from_pandas(df)
        sink = io.BytesIO()
        pq.write_table(table, sink)
        sink.seek(0)
        self.client.put_object(bucket, key, sink, length=len(sink.getvalue()), content_type="application/octet-stream")

    def get_dataframe(self, bucket: str, key: str) -> pd.DataFrame:
        obj = self.client.get_object(bucket, key)
        data = obj.read()
        buf = io.BytesIO(data)
        table = pq.read_table(buf)
        return table.to_pandas()
