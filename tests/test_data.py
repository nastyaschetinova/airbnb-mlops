import io
import pytest
import pandas as pd
from src import data
from src.train import clean, load_data
from src.data import split_by_snapshot

class FakeS3Client:
    def __init__(self, csv_text):
        self.csv_text = csv_text
        self.requested = None

    def get_object(self, Bucket, Key):
        self.requested = (Bucket, Key)
        return {"Body": io.BytesIO(self.csv_text.encode())}



def test_clean_price():
    data = pd.DataFrame({"price": [0, 50.0, 1000.0, 1001.0, -5]})
    result = clean(data)

    assert result["price"].tolist() == [50.0, 1000.0]


def test_split_by_snapshot(listings):
    train, val, test = split_by_snapshot(listings)

    assert len(train) + len(val) + len(test) == len(listings)
    assert set(train["snapshot_date"]) == {"2026-03-21"}
    assert set(val["snapshot_date"]) == {"2026-06-19"}
    assert set(test["snapshot_date"]) == {"2026-09-17"}



def test_read_s3_csv(listings, monkeypatch):
    fake_client = FakeS3Client(listings.to_csv(index=False))
    monkeypatch.setattr(data, "get_s3_client", lambda: fake_client)
    result = data.read_s3_csv("my-bucket", "prepared/listings.csv")

    assert fake_client.requested == ("my-bucket", "prepared/listings.csv")
    assert result.shape == listings.shape
    assert list(result.columns) == list(listings.columns)
    assert result["bathrooms"].isna().sum() == 1


def test_load_data_without_keys(monkeypatch):
    for name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(RuntimeError, match="S3_BUCKET"):
        load_data()