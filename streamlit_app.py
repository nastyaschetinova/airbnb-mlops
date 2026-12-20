from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb: анализ предсказаний", layout="wide")
st.title("Анализ предсказаний цены Airbnb")

PREDICTION = "prediction"
BASE_NAME, NEW_NAME = "Базовая", "Новая"


def read_predictions(uploaded, default_path):
    if uploaded is None and not Path(default_path).exists():
        return None
    source = uploaded if uploaded is not None else default_path
    try:
        df = pd.read_csv(source)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Не удалось прочитать CSV: {error}")
        st.stop()
    if PREDICTION not in df.columns:
        st.error(f"В файле нет колонки «{PREDICTION}»")
        st.stop()
    if df.empty:
        st.warning("В таблице нет строк")
        st.stop()
    return df


st.sidebar.header("Данные")
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type=["csv"])
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type=["csv"])

base = read_predictions(base_file, "predictions/predictions_june.csv")
new = read_predictions(new_file, "predictions/predictions_september.csv")

if base is None or new is None:
    st.info("Загрузите два CSV с предсказаниями или создайте их: python -m src.predict")
    st.stop()

data = pd.concat(
    [base.assign(sample=BASE_NAME), new.assign(sample=NEW_NAME)],
    ignore_index=True,
)

# Фильтр по типу жилья
if "room_type" in data.columns:
    room_types = sorted(data["room_type"].dropna().unique())
    selected = st.sidebar.multiselect("Тип жилья", room_types, default=room_types)
    data = data[data["room_type"].isin(selected)]
    if data.empty:
        st.warning("Выберите хотя бы один тип жилья")
        st.stop()

base = data[data["sample"] == BASE_NAME]
new = data[data["sample"] == NEW_NAME]

# Показатели и статистики
st.subheader("Основные показатели")
c1, c2, c3 = st.columns(3)
c1.metric("Количество объектов: базовая", len(base))
c2.metric("Количество объектов: новая", len(new))
c3.metric(
    "Средняя предсказанная цена на новой выборке",
    f"£{new[PREDICTION].mean():.0f}",
    f"{new[PREDICTION].mean() - base[PREDICTION].mean():+.1f} к базовой",
)

stats = data.groupby("sample")[PREDICTION].describe(percentiles=[0.1, 0.5, 0.9])
st.dataframe(stats.round(2))

# График 1: распределение предсказаний
st.subheader("Распределение предсказанной цены")
bins = [0, 50, 100, 150, 200, 300, 500, 1000, float("inf")]
labels = ["до £50", "£50–100", "£100–150", "£150–200", "£200–300",
          "£300–500", "£500–1000", "от £1000"]
price_bin = pd.cut(data[PREDICTION], bins, labels=labels)
hist = pd.crosstab(price_bin, data["sample"], normalize="columns") * 100
st.bar_chart(hist, stack=False, color=["#257de0", "#f47230"],
             x_label="Предсказанная цена за ночь", y_label="Доля объявлений, %")
st.caption("Доля объявлений выборки в каждом ценовом интервале")

# График 2: средняя цена по типу жилья
if "room_type" in data.columns:
    st.subheader("Средняя предсказанная цена по типу жилья")
    by_room = data.pivot_table(index="room_type", columns="sample",
                               values=PREDICTION, aggfunc="mean")
    st.bar_chart(by_room, stack=False)

# Качество, если есть фактическая цена
if "price" in data.columns:
    st.subheader("Качество предсказаний")
    errors = (data[PREDICTION] - data["price"]).abs()
    quality = errors.groupby(data["sample"]).agg(["mean", "median"])
    quality.columns = ["MAE, £", "MedianAE, £"]
    st.dataframe(quality.round(1))