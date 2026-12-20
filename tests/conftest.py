import numpy as np
import pandas as pd
import pytest
import pickle
from sklearn.ensemble import RandomForestRegressor
from src.train import build_pipeline, NUM_COLS, CAT_COLS


@pytest.fixture
def listings():
    return pd.DataFrame({
        "latitude": [51.51, 51.52, 51.50, 51.53, 51.49, 51.54],
        "longitude": [-0.17, -0.12, -0.10, -0.20, -0.15, -0.08],
        "accommodates": [2, 4, 1, 6, 2, 3],
        "bathrooms": [1.0, np.nan, 1.0, 2.0, 1.0, 1.5],
        "bedrooms": [1.0, 2.0, np.nan, 3.0, 1.0, 2.0],
        "beds": [1.0, 2.0, 1.0, 4.0, 1.0, 2.0],
        "minimum_nights": [2, 3, 1, 5, 2, 1],
        "neighbourhood_cleansed": ["Westminster", "Camden", "Hackney",
                                   "Westminster", "Camden", "Hackney"],
        "property_type": ["Entire rental unit", "Entire rental unit", "Private room in home",
                          "Entire home", "Private room in home", "Entire rental unit"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Private room",
                      "Entire home/apt", "Private room", "Entire home/apt"],
        "snapshot_date": ["2026-03-21", "2026-03-21", "2026-06-19",
                          "2026-06-19", "2026-09-17", "2026-09-17"],
        "price": [80.0, 150.0, 45.0, 300.0, 55.0, 120.0],
    })




@pytest.fixture
def trained_model(listings):
    pipe = build_pipeline(RandomForestRegressor(n_estimators=10, random_state=42))
    pipe.fit(listings[NUM_COLS + CAT_COLS], listings["price"])
    return pipe





@pytest.fixture
def model_file(trained_model, tmp_path):
    path = tmp_path / "model.pkl"
    with open(path, "wb") as file:
        pickle.dump(trained_model, file)
    return path