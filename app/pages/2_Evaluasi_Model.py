"""
Tahap 5 — Deployment: Halaman Evaluasi & Komparasi Model (CRISP-DM: Evaluation & Deployment)

Menyajikan hasil evaluasi komparatif tiga algoritma regresi (Ridge Regression, XGBoost,
dan Random Forest) secara interaktif dari artefak metrik hasil tahap pemodelan:
1. Tabel metrik lengkap Leave-One-Year-Out CV (2018–2023) dan pengujian out-of-time 2024.
2. Visualisasi perbandingan galat (RMSE, MAE) serta uji stabilitas/overfitting (R² CV vs Uji).
3. Diagnostik kesesuaian Aktual vs Prediksi 2024 untuk 34 provinsi dan tabel galat per wilayah.
4. Interpretabilitas model berbasis Permutation Feature Importance khusus variabel iklim.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI APLIKASI, DIREKTORI & ANTARMUKA
# ==============================================================================
PAGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PAGE_ROOT.parent
if str(PAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PAGE_ROOT))

from ui_style import (
    COLOR_CORAL,
    COLOR_NAVY,
    COLOR_PRIMARY,
    COLOR_SKY,
    apply_modern_ui,
    render_sidebar_nav,
    style_plotly,
)

METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics"

st.set_page_config(page_title="Evaluasi Model", layout="wide")
apply_modern_ui()
render_sidebar_nav()


# ==============================================================================
# 1. DATA LOADING: ARTEFAK METRIK EVALUASI & INTERPRETABILITAS
# ==============================================================================
@st.cache_data
def muat_metrik_evaluasi():
    """Memuat tabel komparasi metrik, prediksi data uji 2024, dan permutation feature importance."""
    tbl_eval = pd.read_csv(METRICS_PATH / "model_komparasi_evaluasi.csv")
    tbl_pred = pd.read_csv(METRICS_PATH / "model_prediksi_uji_2024.csv")
    tbl_imp = pd.read_csv(METRICS_PATH / "model_feature_importance.csv")
    return tbl_eval, tbl_pred, tbl_imp


df_eval, df_pred, df_imp = muat_metrik_evaluasi()

st.title("Evaluasi dan Komparasi 3 Algoritma Regresi")
st.caption("Validasi Leave-One-Year-Out CV (2018–2023) dan Pengujian Out-of-Time (Tahun 2024)")


# ==============================================================================
# 2. KOMPARASI METRIK EVALUASI (LOYO-CV 2018–2023 vs UJI OUT-OF-TIME 2024)
# ==============================================================================
with st.container(border=True):
    st.subheader("Tabel Perbandingan Metrik Evaluasi")
    st.dataframe(
        df_eval[[
            "model", "cv_rmse_2018_2023", "cv_r2_2018_2023",
            "test_rmse_2024", "test_mae_2024", "test_mape_2024_pct", "test_r2_2024",
        ]],
        use_container_width=True,
        hide_index=True,
    )

# Evaluasi Galat Prediksi (RMSE & MAE) pada data uji out-of-time 2024
with st.container(border=True):
    df_galat = df_eval.melt(
        id_vars="model",
        value_vars=["test_rmse_2024", "test_mae_2024"],
        var_name="Metrik",
        value_name="Nilai (ku/ha)",
    )
    df_galat["Metrik"] = df_galat["Metrik"].replace({
        "test_rmse_2024": "RMSE Uji 2024",
        "test_mae_2024": "MAE Uji 2024",
    })
    fig_galat = px.bar(
        df_galat,
        x="model",
        y="Nilai (ku/ha)",
        color="Metrik",
        barmode="group",
        text_auto=".2f",
        color_discrete_sequence=[COLOR_PRIMARY, COLOR_SKY],
        labels={"model": "Algoritma Regresi"},
    )
    style_plotly(fig_galat, "Perbandingan RMSE dan MAE Data Uji 2024 Antar-Algoritma", height=430)
    st.plotly_chart(fig_galat, use_container_width=True)

# Uji Generalisasi & Overfitting: perbandingan R² validasi silang (2018–2023) vs data uji (2024)
with st.container(border=True):
    df_det = df_eval.melt(
        id_vars="model",
        value_vars=["cv_r2_2018_2023", "test_r2_2024"],
        var_name="Tahap",
        value_name="R²",
    )
    df_det["Tahap"] = df_det["Tahap"].replace({
        "cv_r2_2018_2023": "Validasi Silang (2018–2023)",
        "test_r2_2024": "Data Uji (2024)",
    })
    fig_det = px.bar(
        df_det,
        x="model",
        y="R²",
        color="Tahap",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=[COLOR_NAVY, COLOR_SKY],
        labels={"model": "Algoritma Regresi"},
    )
    style_plotly(fig_det, "Perbandingan Koefisien Determinasi (R²) Validasi Silang dan Data Uji 2024", height=430)
    fig_det.update_yaxes(range=[0, 1.08])
    st.plotly_chart(fig_det, use_container_width=True)


# ==============================================================================
# 3. DIAGNOSTIK AKTUAL VS PREDIKSI & GALAT PER PROVINSI (TAHUN UJI 2024)
# ==============================================================================
with st.container(border=True):
    fig_uji = go.Figure()
    daftar_model = [
        ("Ridge Regression", "pred_ridge_regression", "#2563EB"),
        ("XGBoost", "pred_xgboost", "#EA580C"),
        ("Random Forest", "pred_random_forest", "#16A34A"),
    ]
    for nama_m, kolom_p, warna_m in daftar_model:
        if kolom_p in df_pred.columns:
            fig_uji.add_trace(
                go.Scatter(
                    x=df_pred["aktual_ku_ha"],
                    y=df_pred[kolom_p],
                    mode="markers",
                    name=nama_m,
                    text=df_pred["provinsi"],
                    marker=dict(size=10, color=warna_m, opacity=0.85, line=dict(width=1, color="#FFFFFF")),
                    hovertemplate="<b>%{text}</b><br>Aktual: %{x:.2f} ku/ha<br>Prediksi: %{y:.2f} ku/ha<extra>" + nama_m + "</extra>",
                )
            )

    batas_bawah = float(df_pred["aktual_ku_ha"].min()) - 3
    batas_atas = float(df_pred["aktual_ku_ha"].max()) + 3

    # Evaluasi Kesesuaian Linear Model Terbaik: korelasi Pearson (r) & regresi linear OLS terhadap aktual
    nama_terbaik = str(df_eval.iloc[0]["model"])
    kolom_terbaik = "pred_" + nama_terbaik.lower().replace(" ", "_")
    if kolom_terbaik in df_pred.columns:
        x_akt = df_pred["aktual_ku_ha"].to_numpy(dtype=float)
        y_prd = df_pred[kolom_terbaik].to_numpy(dtype=float)
        r_terbaik = float(np.corrcoef(x_akt, y_prd)[0, 1])
        m_lin, b_lin = np.polyfit(x_akt, y_prd, 1)
        x_lin = np.linspace(x_akt.min(), x_akt.max(), 100)
        fig_uji.add_trace(
            go.Scatter(
                x=x_lin,
                y=m_lin * x_lin + b_lin,
                mode="lines",
                name=f"Garis Tren Linear {nama_terbaik} (r={r_terbaik:+.2f})",
                line=dict(color="#111827", dash="dash", width=2.2),
                hoverinfo="skip",
            )
        )

    # Garis identitas ideal (y = x) sebagai acuan prediksi tanpa galat
    fig_uji.add_trace(
        go.Scatter(
            x=[batas_bawah, batas_atas],
            y=[batas_bawah, batas_atas],
            mode="lines",
            name="Garis Ideal (y = x)",
            line=dict(color=COLOR_CORAL, dash="dot", width=1.8),
        )
    )
    style_plotly(fig_uji, "Aktual vs Prediksi 2024 untuk Ketiga Model (34 Provinsi)", height=490)
    fig_uji.update_layout(
        xaxis_title="Produktivitas Aktual 2024 (ku/ha)",
        yaxis_title="Produktivitas Prediksi 2024 (ku/ha)",
    )
    st.plotly_chart(fig_uji, use_container_width=True)

with st.container(border=True):
    with st.expander("Lihat Tabel Rincian Prediksi dan Galat 34 Provinsi (Tahun Uji 2024)"):
        st.dataframe(df_pred, use_container_width=True, hide_index=True)


# ==============================================================================
# 4. INTERPRETABILITAS MODEL: PERMUTATION FEATURE IMPORTANCE (VARIABEL IKLIM)
# ==============================================================================
with st.container(border=True):
    # Isolasi kontribusi 19 variabel iklim dengan menyaring efek tetap (fixed effect) provinsi
    df_imp_iklim = df_imp[df_imp["fitur"] != "provinsi"].sort_values("importance_rmse_mean")
    fig_imp = px.bar(
        df_imp_iklim,
        x="importance_rmse_mean",
        y="label_fitur",
        orientation="h",
        error_x="importance_rmse_std",
        color_discrete_sequence=[COLOR_PRIMARY],
        labels={"importance_rmse_mean": "Kenaikan RMSE saat Fitur Diacak (ku/ha)", "label_fitur": "Variabel Iklim"},
    )
    style_plotly(fig_imp, "Permutation Feature Importance Variabel Iklim (Model Terbaik)", height=560)
    st.plotly_chart(fig_imp, use_container_width=True)