import pickle
import numpy as np
from src.train import NUM_COLS, CAT_COLS


def test_saved_pipeline(trained_model, listings, tmp_path):
    X = listings[NUM_COLS + CAT_COLS]
    path = tmp_path / "model.pkl"

    with open(path, "wb") as file:
        pickle.dump(trained_model, file)
    with open(path, "rb") as file:
        restored = pickle.load(file)

    assert path.is_file()
    np.testing.assert_allclose(restored.predict(X), trained_model.predict(X))