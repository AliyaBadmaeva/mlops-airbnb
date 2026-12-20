"""Streamlit: анализ предсказаний цены Inside Airbnb.

Запуск: streamlit run app.py
По умолчанию открываются predictions/baseline.csv (июнь) и predictions/new.csv (сентябрь).
Можно загрузить любой CSV: с колонкой прогноза или с сырыми признаками
(тогда прогноз посчитает модель artifacts/model.pkl).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import altair as alt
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
MIN_KNOWN_FEATURES = 3

TEMPLATE = pd.DataFrame({
    "prediction": [152.4, 87.0, 310.5],
    "target": [160.0, 75.0, 295.0],
    "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
})

st.set_page_config(page_title="Анализ предсказаний цены", layout="wide")

# Русские подписи загрузчика файлов: у st.file_uploader нет параметра для этих текстов
st.markdown("""
<style>
[data-testid="stFileUploaderDropzoneInstructions"] > div > span,
[data-testid="stFileUploaderDropzoneInstructions"] > div > small,
[data-testid="stFileUploaderDropzone"] button { font-size: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {
    content: "Перетащите файл сюда"; font-size: 1rem; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {
    content: "До 200 МБ • CSV, TXT"; font-size: 0.875rem; }
[data-testid="stFileUploaderDropzone"] button::after {
    content: "Выбрать файл"; font-size: 1rem; }
</style>
""", unsafe_allow_html=True)


class CSVError(ValueError):
    """Понятная пользователю ошибка во входном файле."""


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    from src.pipeline import load_pipeline
    return load_pipeline(MODEL_PATH)


def model_features() -> list[str]:
    model = load_model()
    if model is None:
        return []
    from src.pipeline import feature_columns
    return feature_columns(model)


@st.cache_data
def read_csv(raw: bytes) -> pd.DataFrame:
    """Читает CSV в utf-8 или cp1251, с разделителем , ; или табуляцией."""
    if not raw.strip():
        raise CSVError("файл пустой")
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise CSVError("это не текстовый CSV (может, Excel-файл? сохраните его как CSV)")
    if "\x00" in text:
        raise CSVError("это не текстовый CSV")
    try:
        frame = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception as error:  # noqa: BLE001 — любая ошибка разбора = неверный формат
        raise CSVError(f"не удалось разобрать CSV ({type(error).__name__})") from error
    if frame.empty:
        raise CSVError("в файле нет строк с данными")
    return frame


def to_numeric(series: pd.Series) -> pd.Series:
    """Числа, в том числе с десятичной запятой и пробелами: '1 200,5' -> 1200.5."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.replace(r"[\s$]", "", regex=True).str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def find_column(frame: pd.DataFrame, names) -> str | None:
    lower = {str(c).strip().lower(): c for c in frame.columns}
    return next((lower[n] for n in names if n in lower), None)


def find_pred_column(frame: pd.DataFrame) -> str | None:
    """Точное имя из PRED_NAMES, иначе — числовая колонка, где в имени есть pred/прогноз
    (predicted_price_gbp, price_prediction, прогноз_цены …)."""
    exact = find_column(frame, PRED_NAMES)
    if exact is not None:
        return exact
    for col in frame.columns:
        name = str(col).strip().lower()
        if ("pred" in name or "прогноз" in name) and to_numeric(frame[col]).notna().mean() > 0.5:
            return col
    return None


def prepare(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Приводит CSV к виду с колонками prediction и (если есть) target."""
    frame = frame.copy()
    pred_col = find_pred_column(frame)
    if pred_col is None:
        frame = predict_from_features(frame, label)
    else:
        frame = frame.rename(columns={pred_col: "prediction"})
        true_col = find_column(frame.drop(columns="prediction"), TRUE_NAMES)
        if true_col is not None and true_col != "target":
            frame = frame.rename(columns={true_col: "target"})
    frame["prediction"] = to_numeric(frame["prediction"])
    if "target" in frame:
        frame["target"] = to_numeric(frame["target"])

    bad = int(frame["prediction"].isna().sum())
    frame = frame[frame["prediction"].notna() & np.isfinite(frame["prediction"])]
    if frame.empty:
        raise CSVError("в колонке прогноза нет ни одного числа")
    if bad:
        st.warning(f"{label}: пропущено {bad} строк с пустым или нечисловым прогнозом.")
    return frame


def predict_from_features(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    model = load_model()
    if model is None:
        raise CSVError("не нашла колонку с прогнозом. Назовите её prediction (подходят и pred, y_pred, "
                       "predicted_price или любое имя с «pred»/«прогноз»). Шаблон — в боковой панели, «Формат CSV».")
    known = [c for c in model_features() if c in frame.columns]
    if len(known) < MIN_KNOWN_FEATURES:
        raise CSVError(f"нет колонки с прогнозом, а признаков модели найдено {len(known)}. "
                       f"Нужны колонки prediction или признаки: {', '.join(model_features())}")
    true_col = find_column(frame, ("price",))
    features = frame.drop(columns=[true_col]) if true_col else frame
    try:
        frame["prediction"] = np.round(model.predict(features), 2)
    except Exception as error:  # noqa: BLE001
        raise CSVError(f"модель не смогла посчитать прогноз ({type(error).__name__}: {error})") from error
    if true_col:
        frame["target"] = to_numeric(frame[true_col])
    st.info(f"{label}: прогнозы посчитаны моделью artifacts/model.pkl "
            f"(найдено признаков: {len(known)} из {len(model_features())}).")
    return frame


def load(uploaded, default: Path, label: str) -> pd.DataFrame | None:
    """Загруженный файл или файл по умолчанию; при ошибке — сообщение и None."""
    if uploaded is None and not default.exists():
        return None
    source = uploaded.getvalue() if uploaded is not None else default.read_bytes()
    name = uploaded.name if uploaded is not None else default.name
    try:
        return prepare(read_csv(source), label)
    except CSVError as error:
        st.error(f"{label} ({name}): {error}")
        return None


# Графики Altair без .interactive(): колёсико и наведение не меняют масштаб.
BLUE, LIGHT = "#0068c9", "#83c9ff"


def hist_chart(values: pd.Series, upper: float, bins: int = 40) -> alt.Chart:
    counts, edges = np.histogram(values.clip(upper=upper), bins=bins)
    df = pd.DataFrame({"от": edges[:-1], "до": edges[1:], "объектов": counts})
    return alt.Chart(df).mark_bar(color=BLUE).encode(
        x=alt.X("от:Q", bin="binned", title="прогноз цены"),
        x2="до:Q",
        y=alt.Y("объектов:Q", title="объектов"),
        tooltip=[alt.Tooltip("от:Q", format=".1f"), alt.Tooltip("до:Q", format=".1f"), "объектов:Q"],
    )


def shares_chart(base: pd.Series, new: pd.Series, bins: np.ndarray, upper: float) -> alt.Chart:
    rows = []
    for name, values in (("базовая", base), ("новая", new)):
        share = np.histogram(values.clip(upper=upper), bins)[0] / len(values)
        rows += [{"от": round(a, 1), "выборка": name, "доля": v} for a, v in zip(bins[:-1], share)]
    return alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("от:O", title="прогноз от", sort="ascending"),
        xOffset="выборка:N",
        y=alt.Y("доля:Q", title="доля объектов", axis=alt.Axis(format="%")),
        color=alt.Color("выборка:N", scale=alt.Scale(range=[LIGHT, BLUE]), legend=alt.Legend(orient="bottom")),
        tooltip=["выборка:N", "от:O", alt.Tooltip("доля:Q", format=".1%")],
    )


def rooms_chart(df: pd.DataFrame) -> alt.Chart:
    med = df.groupby(df["room_type"].astype(str))["prediction"].median().reset_index()
    med.columns = ["тип жилья", "медиана"]
    return alt.Chart(med).mark_bar(color=BLUE).encode(
        x=alt.X("тип жилья:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("медиана:Q", title="медианный прогноз"),
        tooltip=["тип жилья:N", alt.Tooltip("медиана:Q", format=".1f")],
    )


def scatter_chart(df: pd.DataFrame) -> alt.Chart:
    top = float(max(df["target"].max(), df["prediction"].max()))
    points = alt.Chart(df).mark_circle(size=18, opacity=0.4, color=BLUE).encode(
        x=alt.X("target:Q", title="истинная цена"),
        y=alt.Y("prediction:Q", title="прогноз"),
        tooltip=[alt.Tooltip("target:Q", format=".1f"), alt.Tooltip("prediction:Q", format=".1f")],
    )
    line = alt.Chart(pd.DataFrame({"v": [0, top]})).mark_line(color="gray", strokeDash=[4, 4]).encode(x="v:Q", y="v:Q")
    return points + line


def psi(base: pd.Series, new: pd.Series, bins: int = 10) -> float | None:
    if len(base) < 2 or len(new) < 2:
        return None
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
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
    valid = valid[valid["target"] > 0]
    if valid.empty:
        return None
    err = valid["prediction"] - valid["target"]
    return {"MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
            "Медианная |ошибка|, %": (err.abs() / valid["target"]).median() * 100}


# --- данные ---
st.title("Анализ предсказаний: цена объявления Inside Airbnb")
with st.sidebar:
    st.header("Данные")
    base_file = st.file_uploader("Базовая выборка (CSV)", type=["csv", "txt"])
    new_file = st.file_uploader("Новая выборка (CSV)", type=["csv", "txt"])
    st.caption("Без загрузки: predictions/baseline.csv (июнь) и predictions/new.csv (сентябрь).")
    st.caption("Светлая / тёмная тема: меню ⋮ справа вверху → Settings → Choose app theme.")
    with st.expander("Формат CSV"):
        st.markdown(
            "- колонка прогноза: `prediction` (или `pred`, `y_pred`, `predicted_price`);\n"
            "- необязательно: истинная цена `target` (или `price`, `actual`), `room_type`;\n"
            "- **или** сырые признаки в формате `listings.csv` — прогноз посчитает модель;\n"
            "- разделитель `,` `;` или табуляция, кодировка UTF-8 или Windows-1251.")
        st.download_button("Шаблон: CSV с прогнозами", TEMPLATE.to_csv(index=False).encode(),
                           "template_predictions.csv", "text/csv")
        if model_features():
            st.download_button("Шаблон: CSV с признаками",
                               pd.DataFrame(columns=model_features()).to_csv(index=False).encode(),
                               "template_features.csv", "text/csv")

base = load(base_file, DEFAULT_DIR / "baseline.csv", "Базовая выборка")
new = load(new_file, DEFAULT_DIR / "new.csv", "Новая выборка")
if base is None:
    st.info("Загрузите базовую выборку (CSV) или выполните `python -m src.predict_batch`.")
    st.stop()

with st.sidebar:
    clip_q = st.slider("Обрезать хвост на графиках (перцентиль)", 0.90, 1.0, 0.99, 0.01)
    if "room_type" in base:
        options = sorted(base["room_type"].dropna().astype(str).unique())
        rooms = st.multiselect("Тип жилья", options, default=options)
        base = base[base["room_type"].astype(str).isin(rooms)]
        if new is not None and "room_type" in new:
            types = new["room_type"].astype(str)
            new = new[types.isin(rooms) | ~types.isin(options)]  # незнакомые типы не отбрасываем

if base.empty:
    st.warning("После фильтра в базовой выборке не осталось объектов — выберите хотя бы один тип жилья.")
    st.stop()

tab_base, tab_compare, tab_table = st.tabs(["Базовая выборка", "Сравнение с новой", "Таблица"])

with tab_base:
    pred = base["prediction"]
    c = st.columns(4)
    c[0].metric("Объектов", f"{len(base):,}".replace(",", " "))
    c[1].metric("Средний прогноз", f"{pred.mean():.1f}")
    c[2].metric("Медиана прогноза", f"{pred.median():.1f}")
    c[3].metric("Разброс (std)", f"{pred.std():.1f}" if len(pred) > 1 else "—")

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение прогнозов")
        st.altair_chart(hist_chart(pred, pred.quantile(clip_q)), use_container_width=True)
    with right:
        if "room_type" in base:
            st.subheader("Медианный прогноз по типу жилья")
            st.altair_chart(rooms_chart(base), use_container_width=True)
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
        st.altair_chart(scatter_chart(valid[(valid["target"] <= limit) & (valid["prediction"] <= limit)]),
                        use_container_width=True)

with tab_compare:
    if new is None or new.empty:
        st.info("Загрузите новую выборку (или после фильтра в ней не осталось объектов).")
    else:
        new_pred = new["prediction"]
        st.dataframe(pd.DataFrame({"базовая": stats(pred), "новая": stats(new_pred)}).T.round(2),
                     use_container_width=True)
        upper = max(pred.quantile(clip_q), new_pred.quantile(clip_q))
        low = min(pred.min(), new_pred.min(), 0)
        bins = np.linspace(low, upper if upper > low else low + 1, 31)
        st.subheader("Доли объектов по интервалам прогноза")
        st.altair_chart(shares_chart(pred, new_pred, bins, upper), use_container_width=True)

        score = psi(pred, new_pred)
        shift = (new_pred.median() - pred.median()) / pred.median() * 100 if pred.median() else float("nan")
        c = st.columns(2)
        c[0].metric("PSI", f"{score:.3f}" if score is not None else "—")
        c[1].metric("Сдвиг медианы прогноза", f"{shift:+.1f}%")
        if score is None or len(new_pred) < 30:
            st.warning(f"В новой выборке {len(new_pred)} объектов — для надёжного PSI нужно хотя бы 30.")
        elif score < 0.1:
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
