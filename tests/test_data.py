import io

import pandas as pd
import pytest
from botocore.exceptions import EndpointConnectionError

from src.data import parse_s3_uri, prepare_dataset, read_data, read_s3_csv, to_number
from src.features import select_feature_columns


class FakeS3:
    """Мок boto3-клиента: отдаёт CSV из памяти и запоминает запрос."""

    def __init__(self, csv_text: str):
        self.csv_text = csv_text
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.csv_text.encode())}


class BrokenS3:
    def get_object(self, Bucket, Key):
        raise EndpointConnectionError(endpoint_url="https://storage.example")


def test_read_s3_csv_uses_bucket_and_key(listings):
    client = FakeS3(listings.head(5).to_csv(index=False))
    df = read_s3_csv("course-bucket", "prepared/listings.csv", client=client)
    assert client.calls == [("course-bucket", "prepared/listings.csv")]
    assert df.shape == (5, listings.shape[1])


def test_read_data_falls_back_to_local_file(tmp_path, listings):
    local = tmp_path / "listings.csv"
    listings.head(3).to_csv(local, index=False)
    df = read_data("bucket", "key", local_path=local, client=BrokenS3())
    assert len(df) == 3


def test_read_data_without_local_copy_raises():
    with pytest.raises(EndpointConnectionError):
        read_data("bucket", "key", local_path=None, client=BrokenS3())


def test_parse_s3_uri():
    assert parse_s3_uri("s3://course-bucket/prepared/listings.csv") == ("course-bucket", "prepared/listings.csv")
    with pytest.raises(ValueError):
        parse_s3_uri("https://example.com/file.csv")


def test_to_number_parses_money_and_percent():
    result = to_number(pd.Series(["$1,200.50", "95%", None, "abc"]))
    assert result.iloc[0] == 1200.5
    assert result.iloc[1] == 95
    assert result.iloc[2:].isna().all()


def test_prepare_dataset_drops_bad_targets(listings):
    df = listings.head(10).copy()
    df.loc[0, "price"] = None
    df.loc[1, "price"] = "$0.00"
    X, y = prepare_dataset(df, "price")
    assert len(X) == len(y) == 8
    assert "price" not in X.columns
    assert y.dtype == float and (y > 0).all()


def test_prepare_dataset_missing_target(listings):
    with pytest.raises(KeyError):
        prepare_dataset(listings, "no_such_column")


def test_feature_selection_skips_ids_text_and_leaks(listings):
    X, _ = prepare_dataset(listings, "price")
    numeric, categorical = select_feature_columns(X)
    assert "host_response_rate" in numeric          # '95%' распознан как число
    assert {"room_type", "neighbourhood_cleansed", "host_is_superhost"} <= set(categorical)
    for dropped in ("id", "listing_url", "name", "last_review", "estimated_revenue_l365d"):
        assert dropped not in numeric + categorical
