import numpy as np
from sklearn.pipeline import Pipeline

from src.pipeline import evaluate, feature_columns, load_pipeline, save_pipeline


def test_pipeline_structure(fitted_pipeline):
    assert isinstance(fitted_pipeline, Pipeline)
    assert list(fitted_pipeline.named_steps) == ["types", "preprocess", "model"]


def test_transform_shape_and_no_missing(fitted_pipeline, small_split):
    _, X_test, _, _ = small_split
    prepared = fitted_pipeline[:-1].transform(X_test)
    assert prepared.shape[0] == len(X_test)
    assert not np.isnan(prepared).any()  # пропуски заполнены импьютерами


def test_prediction_count_and_values(fitted_pipeline, small_split):
    _, X_test, _, y_test = small_split
    predictions = fitted_pipeline.predict(X_test)
    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all() and (predictions > 0).all()
    metrics = evaluate(fitted_pipeline, X_test, y_test)
    assert set(metrics) >= {"mae", "rmse", "r2"}


def test_unknown_category_and_missing_column(fitted_pipeline, small_split):
    _, X_test, _, _ = small_split
    row = X_test.iloc[[0]].copy()
    row["room_type"] = "Castle"                   # категории не было в train
    row = row.drop(columns=["bedrooms"])          # колонки нет в запросе
    assert fitted_pipeline.predict(row).shape == (1,)


def test_save_and_load_give_same_predictions(fitted_pipeline, small_split, tmp_path):
    _, X_test, _, _ = small_split
    path = save_pipeline(fitted_pipeline, tmp_path / "model.pkl")
    loaded = load_pipeline(path)
    np.testing.assert_allclose(loaded.predict(X_test), fitted_pipeline.predict(X_test))
    assert feature_columns(loaded) == feature_columns(fitted_pipeline)


def test_split_by_snapshot_train_valid_test(listings):
    from src.data import prepare_dataset
    from src.pipeline import split_by_snapshot, split_data, validation_part

    df = listings.copy()
    df["snapshot_date"] = (["2026-03-21"] * 40) + (["2026-06-19"] * 40) + (["2026-09-17"] * 40)
    X, y = prepare_dataset(df, "price")
    parts = split_by_snapshot(X, y)
    assert parts["train"][0]["snapshot_date"].unique().tolist() == ["2026-03-21"]
    assert parts["valid"][0]["snapshot_date"].unique().tolist() == ["2026-06-19"]
    assert parts["test"][0]["snapshot_date"].unique().tolist() == ["2026-09-17"]
    X_train, X_test, _, _ = split_data(X, y)
    assert set(X_train["snapshot_date"]) == {"2026-03-21"} and set(X_test["snapshot_date"]) == {"2026-09-17"}
    assert len(validation_part(X, y)[0]) == 40
