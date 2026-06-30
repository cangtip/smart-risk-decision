
# ==========================================================
# Smart Risk Decision
# Final UAS - Pemodelan dan Simulasi
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Smart Risk Decision",
    layout="wide"
)


# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>
.stApp {
    background: #fbfaf7;
    color: #1f2933;
}

.block-container {
    max-width: 1180px;
    padding-top: 30px;
    padding-bottom: 28px;
}

.header-box {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 24px;
}

.title-main {
    font-size: 40px;
    font-weight: 700;
    color: #1f2933;
    line-height: 1.05;
}

.subtitle-main {
    font-size: 16px;
    color: #6b7280;
    margin-top: 8px;
}

.date-box {
    color: #374151;
    font-size: 14px;
    margin-top: 10px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #2f5d3a;
    margin-bottom: 12px;
}

.card {
    background: #ffffff;
    border: 1px solid #eee8dd;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 6px 18px rgba(31, 41, 51, 0.05);
    margin-bottom: 16px;
}

.input-card {
    background: #fbfaf5;
    border: 1px solid #eee8dd;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 16px;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #eee8dd;
    border-radius: 14px;
    padding: 18px 16px;
    min-height: 136px;
}

.metric-title {
    color: #374151;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 12px;
    text-align: center;
}

.metric-main {
    color: #2f5d3a;
    font-size: 30px;
    font-weight: 700;
    text-align: center;
    margin-top: 6px;
}

.metric-sub {
    color: #6b7280;
    font-size: 13px;
    text-align: center;
    margin-top: 8px;
}

.risk-box {
    background: #f8f4e9;
    border-radius: 12px;
    padding: 18px 10px;
    color: #8a5a00;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    margin-top: 12px;
}

.soft-blue {
    background: #f4f8ff;
    border-radius: 12px;
    padding: 18px 10px;
    color: #1f2933;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    margin-top: 12px;
}

.soft-purple {
    background: #f7f3fb;
    border-radius: 12px;
    padding: 18px 10px;
    color: #1f2933;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    margin-top: 12px;
}

.progress-wrap {
    width: 100%;
    height: 10px;
    background: #e8e8e3;
    border-radius: 999px;
    margin-top: 16px;
    overflow: hidden;
}

.progress-fill {
    height: 10px;
    background: #547b52;
    border-radius: 999px;
}

.monitor-card {
    background: #f1f7ee;
    border: 1px solid #dcebd6;
    border-radius: 12px;
    padding: 18px;
    min-height: 88px;
}

.monitor-blue {
    background: #f4f8ff;
    border: 1px solid #d6e3f8;
    border-radius: 12px;
    padding: 18px;
    min-height: 88px;
}

.small-label {
    color: #6b7280;
    font-size: 13px;
    margin-bottom: 10px;
}

.monitor-value {
    color: #1f2933;
    font-size: 20px;
    font-weight: 700;
}

.best-box {
    background: #f1f7ee;
    border: 1px solid #dcebd6;
    border-radius: 12px;
    padding: 20px;
    margin-top: 16px;
}

.best-title {
    color: #374151;
    font-size: 15px;
    font-weight: 700;
}

.best-value {
    color: #2f5d3a;
    font-size: 30px;
    font-weight: 700;
    margin-top: 6px;
}

.footer {
    background: #ffffff;
    border: 1px solid #eee8dd;
    border-radius: 14px;
    padding: 18px 22px;
    color: #2f5d3a;
    font-size: 15px;
    margin-top: 12px;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
}

[data-testid="stSlider"] label {
    font-weight: 600;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #eee8dd !important;
    border-radius: 16px !important;
    padding: 18px !important;
    box-shadow: 0 6px 18px rgba(31, 41, 51, 0.05) !important;
}

hr {
    margin-top: 12px;
    margin-bottom: 18px;
}
            
div.e1rw0b1u4 {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 16px !important;
    padding: 22px !important;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07) !important;
    margin-bottom: 18px !important;
}
            
</style>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL CONFIG
# ==========================================================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model_risiko_v1.joblib"
SCALER_PATH = BASE_DIR / "models" / "scaler_risiko_v1.joblib"

MODEL_RMSE = 4.25
DRIFT_THRESHOLD = 2.0

X_TRAIN_BASELINE = np.array([
    [60, 2],
    [70, 4],
    [80, 6],
    [90, 8],
    [100, 10]
], dtype=float)

TRAIN_MEAN = X_TRAIN_BASELINE.mean(axis=0)
TRAIN_STD = X_TRAIN_BASELINE.std(axis=0, ddof=0)


# ==========================================================
# LOAD ASSETS
# ==========================================================

@st.cache_resource(show_spinner=False)
def load_assets():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


model_ml, scaler_ml = load_assets()


# ==========================================================
# FUNCTIONS
# ==========================================================

def predict_risk(suhu, getaran):
    input_data = np.array([[suhu, getaran]], dtype=float)
    scaled = scaler_ml.transform(input_data)
    prediction = float(model_ml.predict(scaled)[0])
    return round(float(np.clip(prediction, 0, 100)), 2)


def risk_level(score):
    if score < 40:
        return "Low Risk"
    if score <= 70:
        return "Medium Risk"
    return "High Risk"


def confidence_interval(score):
    lower = max(0, score - MODEL_RMSE)
    upper = min(100, score + MODEL_RMSE)
    return round(lower, 1), round(upper, 1)


def drift_check(suhu, getaran):
    input_data = np.array([suhu, getaran], dtype=float)
    z_scores = np.abs((input_data - TRAIN_MEAN) / TRAIN_STD)
    drift_score = float(np.max(z_scores))

    if drift_score > DRIFT_THRESHOLD:
        return round(drift_score, 3), "Drift Terdeteksi", "Perlu diperhatikan"

    return round(drift_score, 3), "Stable", "Data Stable"


def calculate_saw(score):
    df = pd.DataFrame({
        "Alternatif": ["Mesin A", "Mesin B", "Mesin C"],
        "Risiko (ML)": [score, 35, 15],
        "Biaya": [85, 75, 60],
        "Efisiensi": [85, 75, 60],
    })

    min_risk = df["Risiko (ML)"].min()
    min_cost = df["Biaya"].min()
    max_eff = df["Efisiensi"].max()

    df["Skor Akhir"] = (
        0.50 * (min_risk / df["Risiko (ML)"]) +
        0.25 * (min_cost / df["Biaya"]) +
        0.25 * (df["Efisiensi"] / max_eff)
    )

    df["Skor Akhir"] = df["Skor Akhir"].round(4)
    df = df.sort_values("Skor Akhir", ascending=False).reset_index(drop=True)
    df["Ranking"] = range(1, len(df) + 1)

    return df


def feature_contribution(suhu, getaran):
    if SHAP_AVAILABLE:
        try:
            input_current = np.array([[suhu, getaran]], dtype=float)

            def predict_fn(x):
                return model_ml.predict(scaler_ml.transform(x))

            explainer = shap.Explainer(
                predict_fn,
                X_TRAIN_BASELINE,
                feature_names=["Suhu Mesin", "Getaran Mesin"]
            )
            values = np.abs(explainer(input_current).values[0])

            return pd.DataFrame({
                "Fitur": ["Suhu Mesin", "Getaran Mesin"],
                "Kontribusi": values
            })
        except Exception:
            pass

    suhu_value = abs((suhu - TRAIN_MEAN[0]) / TRAIN_STD[0])
    getaran_value = abs((getaran - TRAIN_MEAN[1]) / TRAIN_STD[1])

    return pd.DataFrame({
        "Fitur": ["Suhu Mesin", "Getaran Mesin"],
        "Kontribusi": [suhu_value, getaran_value]
    })


def plot_contribution(df):
    fig, ax = plt.subplots(figsize=(7.2, 2.35))
    bars = ax.barh(df["Fitur"], df["Kontribusi"])

    if len(bars) >= 2:
        bars[0].set_color("#dd6b63")
        bars[1].set_color("#4f82c9")

    ax.set_xlabel("Kontribusi")
    ax.grid(axis="x", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_value = max(df["Kontribusi"].max(), 0.1)
    ax.set_xlim(0, max_value * 1.18)

    for i, value in enumerate(df["Kontribusi"]):
        ax.text(value + (max_value * 0.02), i, f"{value:.2f}", va="center", fontsize=10)

    fig.tight_layout()
    return fig


# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="header-box">
    <div>
        <div class="title-main">Smart Risk Decision</div>
        <div class="subtitle-main">Prediksi Risiko & Rekomendasi Keputusan</div>
    </div>
    <div class="date-box">&nbsp; Final UAS</div>
</div>
""", unsafe_allow_html=True)

if model_ml is None or scaler_ml is None:
    st.error("File model atau scaler belum ditemukan. Pastikan folder models berisi model_risiko_v1.joblib dan scaler_risiko_v1.joblib.")
    st.stop()


# ==========================================================
# INPUT + RESULT
# ==========================================================

left_col, right_col = st.columns([0.9, 1.55], gap="medium")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="section-title">Input Kondisi (What-If)</div>', unsafe_allow_html=True)

        suhu = st.slider(
            "Suhu Mesin (°C)",
            min_value=50.0,
            max_value=150.0,
            value=85.0,
            step=1.0
        )

        st.caption("Rendah · Normal · Tinggi")

        getaran = st.slider(
            "Getaran Mesin (mm/s)",
            min_value=0.0,
            max_value=20.0,
            value=7.0,
            step=0.5
        )

        st.caption("Rendah · Normal · Tinggi")

with right_col:
    risk_score = predict_risk(suhu, getaran)
    level = risk_level(risk_score)
    lower_ci, upper_ci = confidence_interval(risk_score)

    with st.container(border=True):
        st.markdown('<div class="section-title">Hasil Prediksi</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Skor Risiko</div>
                <div class="metric-main">{risk_score:.2f}%</div>
                <div class="progress-wrap">
                    <div class="progress-fill" style="width:{risk_score}%;"></div>
                </div>
                <div class="metric-sub">Risiko</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        c2.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Tingkat Risiko</div>
                <div class="risk-box">{level}</div>
                <div class="metric-sub">Kategori Risiko</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        c3.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Confidence Interval</div>
                <div class="soft-blue">{lower_ci:.1f}% - {upper_ci:.1f}%</div>
                <div class="metric-sub">Rentang Keyakinan</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        c4.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Model Error (RMSE)</div>
                <div class="soft-purple">{MODEL_RMSE:.2f}%</div>
                <div class="metric-sub">Error Model</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================================
# MONITORING + SAW
# ==========================================================

monitor_col, saw_col = st.columns([1.05, 0.95], gap="medium")

with monitor_col:
    drift_score, drift_status, drift_note = drift_check(suhu, getaran)

    with st.container(border=True):
        st.markdown('<div class="section-title">Monitoring</div>', unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)

        m1.markdown(
            f"""
            <div class="monitor-card">
                <div class="small-label">Status Drift</div>
                <div class="monitor-value">{drift_status}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        m2.markdown(
            f"""
            <div class="monitor-card">
                <div class="small-label">Skor Drift</div>
                <div class="monitor-value">{drift_score}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        m3.markdown(
            f"""
            <div class="monitor-blue">
                <div class="small-label">Keterangan</div>
                <div class="monitor-value">{drift_note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

with saw_col:
    saw_df = calculate_saw(risk_score)
    best_choice = saw_df.iloc[0]["Alternatif"]

    with st.container(border=True):
        st.markdown('<div class="section-title">Rekomendasi (SAW)</div>', unsafe_allow_html=True)

        st.dataframe(
            saw_df[["Alternatif", "Skor Akhir", "Ranking"]],
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            f"""
            <div class="best-box">
                <div class="best-title">Rekomendasi Terbaik</div>
                <div class="best-value">{best_choice}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================================
# SHAP
# ==========================================================

with st.container(border=True):
    st.markdown('<div class="section-title">Kontribusi Fitur (SHAP)</div>', unsafe_allow_html=True)
    contribution_df = feature_contribution(suhu, getaran)
    fig = plot_contribution(contribution_df)
    st.pyplot(fig, use_container_width=True)


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    © 2026 Smart Risk Decision Simulator
</div>
""", unsafe_allow_html=True)
