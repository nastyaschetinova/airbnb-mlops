"""Предсказания для Streamlit"""

import pickle
from pathlib import Path

from src.data import split_by_snapshot
from src.train import CAT_COLS, MODEL_PATH, NUM_COLS, TARGET, clean, load_data

OUT_DIR = Path("predictions")
KEEP = ["snapshot_date", "neighbourhood_cleansed", "room_type", "accommodates", TARGET]


def make_predictions(model, df):
    result = df[KEEP].copy()
    result["prediction"] = model.predict(df[NUM_COLS + CAT_COLS]).round(2)
    return result


def main():
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    _, val_df, test_df = split_by_snapshot(clean(load_data()))

    OUT_DIR.mkdir(exist_ok=True)
    for name, part in [("june", val_df), ("september", test_df)]:
        path = OUT_DIR / f"predictions_{name}.csv"
        make_predictions(model, part).to_csv(path, index=False)
        print(f"{path}: {len(part)} строк")


if __name__ == "__main__":
    main()