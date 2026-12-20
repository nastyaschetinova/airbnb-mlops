import numpy as np
from src.train import NUM_COLS, CAT_COLS

FEATURES = NUM_COLS + CAT_COLS


def test_number_of_predictions(trained_model, listings):
    X = listings[FEATURES]

    predictions = trained_model.predict(X)

    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_preprocess_fills_missing(trained_model, listings):
    X = listings[FEATURES]
    assert X.isna().any().any()  # на входе пропуски есть

    transformed = trained_model.named_steps["preprocess"].transform(X)

    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_imputer_uses_train_median(trained_model, listings):
    imputer = trained_model.named_steps["preprocess"].named_transformers_["numbers"]

    expected = listings[NUM_COLS].median().to_numpy()

    np.testing.assert_allclose(imputer.statistics_, expected)


def test_new_listing_with_unknowns(trained_model, listings):
    new = listings[FEATURES].iloc[:2].copy()
    new["neighbourhood_cleansed"] = "Unknown borough"
    new["property_type"] = "Castle"
    new[["bathrooms", "bedrooms", "beds"]] = np.nan

    predictions = trained_model.predict(new)

    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_batch_matches_single(trained_model, listings):
    X = listings[FEATURES]

    batch = trained_model.predict(X)
    single = [trained_model.predict(X.iloc[[i]])[0] for i in range(len(X))]

    np.testing.assert_allclose(batch, single)