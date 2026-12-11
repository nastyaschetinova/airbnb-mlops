import os
import boto3
import pandas as pd

TRAIN_MONTH, VAL_MONTH, TEST_MONTH = 3, 6, 9

def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name="ru-central1",
    )

def read_s3_csv(bucket, key):
    response = get_s3_client().get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])

def split_by_snapshot(df: pd.DataFrame):
    """Временное разбиение: март — train, июнь — validation, сентябрь — test."""
    month = pd.to_datetime(df["snapshot_date"]).dt.month
    train = df[month == TRAIN_MONTH].reset_index(drop=True)
    val = df[month == VAL_MONTH].reset_index(drop=True)
    test = df[month == TEST_MONTH].reset_index(drop=True)
    return train, val, test