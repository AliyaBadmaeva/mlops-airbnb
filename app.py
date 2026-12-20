"""Streamlit: анализ предсказаний цены Inside Airbnb.

Запуск: streamlit run app.py
По умолчанию открываются predictions/baseline.csv (июнь) и predictions/new.csv (сентябрь).
Можно загрузить любой CSV: с колонкой прогноза или с сырыми признаками
(тогда прогноз посчитает модель artifacts/model.pkl).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # чтобы импортировать src/ при любом способе запуска
DEFAULT_DIR = ROOT / "predictions"
MODEL_PATH = ROOT / "artifacts" / "model.pkl"
PRED_NAMES = ("prediction", "predictions", "pred", "y_pred", "predicted", "predicted_price", "price_pred")
TRUE_NAMES = ("target", "price", "actual", "y_true", "y")

st.set_page_config(page_title="Анализ предсказаний цены", layout="wide")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    from src.pipeline import load_pipeline
    return load_pipeline(MODEL_PATH)


def find_column(frame: pd.DataFrame, names) -> str | None:
    lower = {c.lower(): c for c in frame.columns}
    return next((lower[n] for n in names if n in lower), None)


def prepare(frame: pd.DataFrame | None, label: str) -> pd.DataFrame | None:
    """Приводит CSV к виду с колонками prediction и (если есть) target."""
    if frame is None:
        return None
    frame = frame.copy()
    pred_col = find_column(frame, PRED_NAMES)
    if pred_col is None:
        model = load_model()
        if model is None:
            st.error(f"{label}: нет колонки с прогнозом и нет artifacts/model.pkl, чтобы его посчитать.")
            return None
        from src.data import to_number
        true_col = find_column(frame, ("price",))
        features = frame.drop(columns=[true_col]) if true_col else frame
        frame["prediction"] = model.predict(features).round(2)
        if true_col:
            frame["target"] = to_number(frame[true_col])
        st.info(f"{label}: прогнозы посчитаны моделью artifacts/model.pkl.")
    else:
        frame = frame.rename(columns={pred_col: "prediction"})
        true_col = find_column(frame.drop(columns="prediction"), TRUE_NAMES)
        if true_col and true_col != "target":
            frame = frame.rename(columns={true_col: "target"})
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
    if "target" in frame:
        frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    return frame


@st.cache_data
def read_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def load(uploaded, default: Path) -> pd.DataFrame | None:
    if uploaded is not None:
        return read_csv(uploaded)
    return read_csv(default) if default.exists() else None


def psi(base: pd.Series, new: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.clip(np.histogram(base, edges)[0] / len(base), 1e-6, None)
    n = np.clip(np.histogram(new, edges)[0] / len(new), 1e-6, None)
    return float(np.sum((n - b) * np.log(n / b)))


def stats(series: pd.Series) -> dict:
    return {"объектов": len(series), "среднее": series.mean(), "медиана": series.median(),
            "std": series.std(), "p05": series.quantile(0.05), "p95": series.quantile(0.95)}


def quality(frame: pd.DataFrame) -> dict | None:
    if "target" not in frame:
        return None
    valid = frame[["prediction", "target"]].dropna()
    err = valid["prediction"] - valid["target"]
    return {"MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
            "Медианная |ошибка|, %": (err.abs() / valid["target"]).median() * 100}


# --- данные ---
st.title("Анализ предсказаний: цена объявления Inside Airbnb")
with st.sidebar:
    st.header("Данные")
    base_file = st.file_uploader("Базовая выборка (CSV)", type="csv")
    new_file = st.file_uploader("Новая выборка (CSV)", type="csv")
    st.caption("Без загрузки: predictions/baseline.csv (июнь) и predictions/new.csv (сентябрь).")

base = prepare(load(base_file, DEFAULT_DIR / "baseline.csv"), "Базовая выборка")
new = prepare(load(new_file, DEFAULT_DIR / "new.csv"), "Новая выборка")
if base is None:
    st.info("Загрузите CSV или выполните `python -m src.predict_batch`.")
    st.stop()

with st.sidebar:
    clip_q = st.slider("Обрезать хвост на графиках (перцентиль)", 0.90, 1.0, 0.99, 0.01)
    if "room_type" in base:
        options = sorted(base["room_type"].dropna().unique())
        rooms = st.multiselect("Тип жилья", options, default=options)
        base = base[base["room_type"].isin(rooms)]
        if new is not None and "room_type" in new:
            new = new[new["room_type"].isin(rooms)]

tab_base, tab_compare, tab_table = st.tabs(["Базовая выборка", "Сравнение с новой", "Таблица"])

with tab_base:
    pred = base["prediction"].dropna()
    c = st.columns(4)
    c[0].metric("Объектов", f"{len(base):,}".replace(",", " "))
    c[1].metric("Средний прогноз", f"{pred.mean():.1f}")
    c[2].metric("Медиана прогноза", f"{pred.median():.1f}")
    c[3].metric("Пропусков в прогнозе", int(base["prediction"].isna().sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение прогнозов")
        counts, edges = np.histogram(pred.clip(upper=pred.quantile(clip_q)), bins=40)
        st.bar_chart(pd.DataFrame({"объектов": counts}, index=np.round(edges[:-1], 1)))
    with right:
        if "room_type" in base:
            st.subheader("Медианный прогноз по типу жилья")
            st.bar_chart(base.groupby("room_type")["prediction"].median().sort_values())
        else:
            st.subheader("Статистики")
            st.dataframe(pd.Series(stats(pred)).round(2))

    q = quality(base)
    if q:
        st.subheader("Качество (есть истинные цены)")
        cols = st.columns(3)
        for col, (name, value) in zip(cols, q.items()):
            col.metric(name, f"{value:.2f}")
        valid = base[["target", "prediction"]].dropna()
        limit = valid["target"].quantile(clip_q)
        st.scatter_chart(valid[(valid["target"] <= limit) & (valid["prediction"] <= limit)],
                         x="target", y="prediction")

with tab_compare:
    if new is None:
        st.info("Загрузите новую выборку.")
    else:
        new_pred = new["prediction"].dropna()
        st.dataframe(pd.DataFrame({"базовая": stats(pred), "новая": stats(new_pred)}).T.round(2),
                     use_container_width=True)
        upper = max(pred.quantile(clip_q), new_pred.quantile(clip_q))
        bins = np.linspace(0, upper, 31)
        shares = pd.DataFrame({
            "базовая": np.histogram(pred.clip(upper=upper), bins)[0] / len(pred),
            "новая": np.histogram(new_pred.clip(upper=upper), bins)[0] / len(new_pred),
        }, index=np.round(bins[:-1], 0).astype(int).astype(str))
        st.subheader("Доли объектов по интервалам прогноза")
        st.bar_chart(shares, stack=False)

        score = psi(pred, new_pred)
        shift = (new_pred.median() - pred.median()) / pred.median() * 100
        c = st.columns(2)
        c[0].metric("PSI", f"{score:.3f}")
        c[1].metric("Сдвиг медианы прогноза", f"{shift:+.1f}%")
        if score < 0.1:
            st.success("PSI < 0.1: распределения практически совпадают.")
        elif score < 0.25:
            st.warning("0.1 ≤ PSI < 0.25: умеренный сдвиг.")
        else:
            st.error("PSI ≥ 0.25: сильный сдвиг распределения прогнозов.")

        qb, qn = quality(base), quality(new)
        if qb and qn:
            st.subheader("Качество: базовая vs новая")
            st.dataframe(pd.DataFrame({"базовая": qb, "новая": qn}).T.round(2))

with tab_table:
    st.dataframe(base.head(500), use_container_width=True)
    st.download_button("Скачать базовую выборку (CSV)", base.to_csv(index=False).encode(),
                       "baseline_filtered.csv", "text/csv")
