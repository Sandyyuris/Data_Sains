"""
Tahap 5 — Deployment: Halaman Utama Dashboard (CRISP-DM: Deployment)

Menampilkan ringkasan eksekutif ketahanan pasokan beras nasional (2018–2024),
KPI performa model terbaik pada pengujian out-of-time 2024, serta visualisasi
tren total produksi dan produktivitas tertimbang padi nasional.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ==============================================================================
# KONFIGURASI APLIKASI, DIREKTORI & ANTARMUKA
# ==============================================================================
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ui_style import COLOR_CORAL, COLOR_PRIMARY, apply_modern_ui, render_sidebar_nav, style_plotly

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Prediksi Produktivitas Padi Indonesia",
    layout="wide",
)
apply_modern_ui()
render_sidebar_nav()


# ==============================================================================
# 1. DATA & METADATA LOADING (CACHED ARTIFACTS)
# ==============================================================================
@st.cache_data
def load_data():
    """Memuat dataset hasil persiapan (provinsi & bulanan) serta metadata evaluasi model."""
    df_prov = pd.read_csv(PROCESSED_DIR / "dataset_final_padi_iklim_2018_2024.csv")
    df_bul = pd.read_csv(PROCESSED_DIR / "dataset_bulanan_nasional_2018_2024.csv", parse_dates=["tanggal"])
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return df_prov, df_bul, meta


df_prov, df_bul, meta = load_data()

st.title("Prediksi Produktivitas Padi dan Ketahanan Pasokan Beras Indonesia")
st.caption(
    "Integrasi Data KSA BPS (34 Provinsi, 2018–2024), Agro-Klimatologi NASA POWER, "
    "dan Indeks Anomali Iklim Global NOAA ONI"
)


# ==============================================================================
# 2. AGREGASI KPI NASIONAL & RINGKASAN PERFORMA MODEL TERBAIK
# ==============================================================================
# Agregasi tahunan nasional dengan perhitungan produktivitas tertimbang luas panen
tahunan = (
    df_prov.groupby("tahun", as_index=False)
    .agg(luas=("luas_panen_ha", "sum"), produksi=("produksi_ton", "sum"), oni=("oni_rata2", "first"))
)
tahunan["produktivitas"] = (tahunan["produksi"] / tahunan["luas"]) * 10

row_2024 = tahunan[tahunan["tahun"] == 2024].iloc[0]
row_2023 = tahunan[tahunan["tahun"] == 2023].iloc[0]
best_eval = meta["evaluation_summary"][0]

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Produksi Nasional 2024",
    f"{row_2024['produksi'] / 1e6:.2f} Juta Ton",
    f"{(row_2024['produksi'] - row_2023['produksi']) / 1e6:+.2f} jt vs 2023",
)
c2.metric(
    "Produktivitas Nasional 2024",
    f"{row_2024['produktivitas']:.2f} ku/ha",
    f"{row_2024['produktivitas'] - row_2023['produktivitas']:+.2f} ku/ha vs 2023",
)
c3.metric(
    "Model Terbaik (Uji 2024)",
    meta["best_model_name"],
    f"R² = {best_eval['test_r2_2024']:.4f}",
)
c4.metric(
    "RMSE Uji 2024",
    f"{best_eval['test_rmse_2024']:.2f} ku/ha",
    f"MAPE {best_eval['test_mape_2024_pct']:.2f}%",
)

st.markdown("")


# ==============================================================================
# 3. VISUALISASI EKSEKUTIF: TREN PRODUKSI & PRODUKTIVITAS NASIONAL
# ==============================================================================
with st.container(border=True):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=tahunan["tahun"],
            y=tahunan["produksi"] / 1e6,
            name="Total Produksi (Juta Ton)",
            marker_color=COLOR_PRIMARY,
            text=[f"{v:.2f}" for v in tahunan["produksi"] / 1e6],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=tahunan["tahun"],
            y=tahunan["produktivitas"],
            name="Produktivitas Tertimbang (ku/ha)",
            mode="lines+markers+text",
            line=dict(color=COLOR_CORAL, width=2.5),
            marker=dict(size=8),
            text=[f"{v:.2f}" for v in tahunan["produktivitas"]],
            textposition="top center",
        ),
        secondary_y=True,
    )
    style_plotly(fig, "Tren Total Produksi dan Produktivitas Padi Nasional (2018–2024)", height=450)
    fig.update_layout(
        xaxis_title="Tahun",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Total Produksi (Juta Ton)", range=[46, 63], secondary_y=False)
    fig.update_yaxes(title_text="Produktivitas (ku/ha)", range=[49, 55], secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# 4. RINGKASAN MODUL DASHBOARD
# ==============================================================================
st.subheader("Ringkasan Fitur Dashboard")
col_a, col_b, col_c = st.columns(3)
with col_a:
    with st.container(border=True):
        st.markdown("**Eksplorasi Data**")
        st.caption(
            "Analisis tren historis 34 provinsi, indikator iklim lokal NASA POWER, "
            "dan pola musiman panen raya bulanan nasional (2018–2024)."
        )
with col_b:
    with st.container(border=True):
        st.markdown("**Evaluasi Model**")
        st.caption(
            "Komparasi performa validasi silang (2018–2023) dan pengujian out-of-time 2024 "
            "untuk Ridge Regression, XGBoost, dan Random Forest."
        )
with col_c:
    with st.container(border=True):
        st.markdown("**Simulasi dan Proyeksi**")
        st.caption(
            "Pengujian langsung ketiga model secara berdampingan untuk satu provinsi "
            "maupun proyeksi nasional seluruh 34 provinsi pada tahun 2025–2028."
        )