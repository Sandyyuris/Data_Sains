import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PAGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PAGE_ROOT.parent
if str(PAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PAGE_ROOT))

from ui_style import (
    COLOR_CORAL,
    COLOR_NAVY,
    COLOR_SKY,
    PALETTE_CATEGORICAL,
    apply_modern_ui,
    render_sidebar_nav,
    style_plotly,
)

DATA_DIR = PROJECT_ROOT / "data" / "processed"

st.set_page_config(page_title="Eksplorasi Data", layout="wide")
apply_modern_ui()
render_sidebar_nav()

KELOMPOK_WILAYAH = {
    "Sumatera": {
        "ACEH", "SUMATERA UTARA", "SUMATERA BARAT", "RIAU", "JAMBI",
        "SUMATERA SELATAN", "BENGKULU", "LAMPUNG", "KEP. BANGKA BELITUNG", "KEP. RIAU",
    },
    "Jawa": {
        "DKI JAKARTA", "JAWA BARAT", "JAWA TENGAH", "DI YOGYAKARTA", "JAWA TIMUR", "BANTEN",
    },
    "Bali & Nusa Tenggara": {
        "BALI", "NUSA TENGGARA BARAT", "NUSA TENGGARA TIMUR",
    },
    "Kalimantan": {
        "KALIMANTAN BARAT", "KALIMANTAN TENGAH", "KALIMANTAN SELATAN",
        "KALIMANTAN TIMUR", "KALIMANTAN UTARA",
    },
    "Sulawesi": {
        "SULAWESI UTARA", "SULAWESI TENGAH", "SULAWESI SELATAN",
        "SULAWESI TENGGARA", "GORONTALO", "SULAWESI BARAT",
    },
    "Maluku & Papua": {
        "MALUKU", "MALUKU UTARA", "PAPUA BARAT", "PAPUA",
    },
}

NAMA_VARIABEL = {
    "curah_hujan_tahunan_mm": "Curah Hujan Tahunan (mm)",
    "curah_hujan_kemarau_mm": "Curah Hujan Kemarau Jun–Sep (mm)",
    "jumlah_bulan_kering": "Jumlah Bulan Kering (<100 mm)",
    "suhu_rata2_c": "Suhu Rata-rata Tahunan (°C)",
    "suhu_maks_tahunan_c": "Suhu Maksimum Tahunan (°C)",
    "kelembapan_rata2_pct": "Kelembapan Udara Rata-rata (%)",
    "radiasi_matahari_rata2": "Radiasi Matahari (MJ/m²/hari)",
    "kelembapan_tanah_rata2": "Kelembapan Tanah Zona Akar (GWETROOT)",
    "anomali_hujan_mm": "Anomali Curah Hujan Lokal (mm)",
    "anomali_suhu_c": "Anomali Suhu Lokal (°C)",
    "anomali_kelembapan_tanah": "Anomali Kelembapan Tanah Lokal",
    "oni_rata2": "Indeks ONI Rata-rata (°C)",
}


def petakan_pulau(nama_prov: str) -> str:
    for pulau, daftar in KELOMPOK_WILAYAH.items():
        if nama_prov in daftar:
            return pulau
    return "Lainnya"


@st.cache_data
def muat_dataset_eda():
    df_tahunan = pd.read_csv(DATA_DIR / "dataset_final_padi_iklim_2018_2024.csv")
    df_tahunan["gugus_pulau"] = df_tahunan["provinsi"].apply(petakan_pulau)
    df_bulanan = pd.read_csv(
        DATA_DIR / "dataset_bulanan_nasional_2018_2024.csv",
        parse_dates=["tanggal"],
    )
    return df_tahunan, df_bulanan


df_prov, df_bul = muat_dataset_eda()

st.title("Eksplorasi Data Padi dan Agro-Klimatologi (2018–2024)")
st.caption("Analisis tren historis antarprovinsi, dinamika musiman panen raya, dan korelasi variabel iklim.")

tab_prov, tab_bulanan, tab_iklim = st.tabs([
    "Profil dan Tren Provinsi",
    "Pola Musiman Bulanan Nasional",
    "Hubungan Variabel Iklim",
])

with tab_prov:
    with st.container(border=True):
        pilihan_prov = st.multiselect(
            "Pilih Provinsi untuk Dibandingkan:",
            options=sorted(df_prov["provinsi"].unique()),
            default=["JAWA TIMUR", "JAWA TENGAH", "JAWA BARAT", "SULAWESI SELATAN", "BALI"],
        )

    if pilihan_prov:
        df_sub = df_prov[df_prov["provinsi"].isin(pilihan_prov)]

        with st.container(border=True):
            fig_yld = px.line(
                df_sub,
                x="tahun",
                y="produktivitas_ku_ha",
                color="provinsi",
                markers=True,
                color_discrete_sequence=PALETTE_CATEGORICAL,
                labels={"tahun": "Tahun", "produktivitas_ku_ha": "Produktivitas (ku/ha)", "provinsi": "Provinsi"},
            )
            fig_yld.update_traces(line=dict(width=2.4), marker=dict(size=7))
            style_plotly(fig_yld, "Tren Produktivitas Padi per Provinsi (ku/ha)", height=440)
            fig_yld.update_layout(hovermode="x unified")
            st.plotly_chart(fig_yld, use_container_width=True)

        with st.container(border=True):
            fig_rain = px.line(
                df_sub,
                x="tahun",
                y="curah_hujan_tahunan_mm",
                color="provinsi",
                markers=True,
                color_discrete_sequence=PALETTE_CATEGORICAL,
                labels={"tahun": "Tahun", "curah_hujan_tahunan_mm": "Curah Hujan Tahunan (mm)", "provinsi": "Provinsi"},
            )
            fig_rain.update_traces(line=dict(width=2.4), marker=dict(size=7))
            style_plotly(fig_rain, "Tren Curah Hujan Tahunan per Provinsi (mm)", height=440)
            fig_rain.update_layout(hovermode="x unified")
            st.plotly_chart(fig_rain, use_container_width=True)

        with st.container(border=True):
            st.markdown("**Data Rincian Provinsi Terpilih**")
            st.dataframe(
                df_sub[[
                    "tahun", "provinsi", "gugus_pulau", "luas_panen_ha", "produksi_ton",
                    "produktivitas_ku_ha", "curah_hujan_tahunan_mm", "suhu_rata2_c",
                    "kelembapan_tanah_rata2", "oni_rata2",
                ]],
                use_container_width=True,
                hide_index=True,
            )

with tab_bulanan:
    bulan_urut = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember",
    ]
    df_b = df_bul.copy()
    df_b["produksi_juta_ton"] = df_b["produksi_nasional_ton"] / 1e6
    df_b["tahun_label"] = df_b["tahun"].astype(str)

    with st.container(border=True):
        fig_musim = px.line(
            df_b.sort_values(["tahun", "bulan"]),
            x="nama_bulan",
            y="produksi_juta_ton",
            color="tahun_label",
            markers=True,
            color_discrete_sequence=PALETTE_CATEGORICAL,
            category_orders={"nama_bulan": bulan_urut},
            labels={"nama_bulan": "Bulan", "produksi_juta_ton": "Produksi (Juta Ton)", "tahun_label": "Tahun"},
        )
        fig_musim.update_traces(line=dict(width=2.2), marker=dict(size=6))
        style_plotly(fig_musim, "Pola Musiman Panen Raya Nasional per Tahun (2018–2024)", height=450)
        fig_musim.update_layout(hovermode="x unified")
        st.plotly_chart(fig_musim, use_container_width=True)

    with st.container(border=True):
        fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
        fig_ts.add_trace(
            go.Scatter(
                x=df_b["tanggal"],
                y=df_b["produksi_juta_ton"],
                name="Produksi Bulanan (Juta Ton)",
                line=dict(color=COLOR_NAVY, width=2.2),
            ),
            secondary_y=False,
        )
        fig_ts.add_trace(
            go.Bar(
                x=df_b["tanggal"],
                y=df_b["oni_bulanan"],
                name="Indeks ONI Bulanan (°C)",
                marker_color=[COLOR_CORAL if v >= 0 else COLOR_SKY for v in df_b["oni_bulanan"]],
                opacity=0.5,
            ),
            secondary_y=True,
        )
        style_plotly(fig_ts, "Deret Waktu 84 Bulan: Produksi Padi Nasional dan Indeks ONI NOAA", height=450)
        fig_ts.update_layout(
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_ts.update_yaxes(title_text="Produksi (Juta Ton)", secondary_y=False)
        fig_ts.update_yaxes(title_text="Indeks ONI (°C)", secondary_y=True)
        st.plotly_chart(fig_ts, use_container_width=True)

with tab_iklim:
    with st.container(border=True):
        k1, k2 = st.columns([2, 1])
        fitur_x = k1.selectbox(
            "Pilih Variabel Iklim (Sumbu X):",
            options=list(NAMA_VARIABEL.keys()),
            index=0,
            format_func=lambda key: NAMA_VARIABEL[key],
        )
        mode_warna = k2.selectbox("Kelompok Warna Titik:", ["Gugus Pulau", "Tahun"], index=0)

    df_scatter = df_prov.copy()
    df_scatter["tahun_label"] = df_scatter["tahun"].astype(str)
    kolom_warna = "gugus_pulau" if mode_warna == "Gugus Pulau" else "tahun_label"

    x_arr = df_scatter[fitur_x].to_numpy(dtype=float)
    y_arr = df_scatter["produktivitas_ku_ha"].to_numpy(dtype=float)
    r_pearson = float(np.corrcoef(x_arr, y_arr)[0, 1])
    gradien, intersep = np.polyfit(x_arr, y_arr, 1)
    x_garis = np.linspace(x_arr.min(), x_arr.max(), 100)
    y_garis = gradien * x_garis + intersep

    with st.container(border=True):
        fig_sc = px.scatter(
            df_scatter,
            x=fitur_x,
            y="produktivitas_ku_ha",
            color=kolom_warna,
            color_discrete_sequence=PALETTE_CATEGORICAL,
            hover_data=["provinsi", "tahun", "produksi_ton"],
            labels={
                fitur_x: NAMA_VARIABEL[fitur_x],
                "produktivitas_ku_ha": "Produktivitas Padi (ku/ha)",
                "gugus_pulau": "Gugus Pulau",
                "tahun_label": "Tahun",
            },
        )
        fig_sc.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="#FFFFFF")))
        fig_sc.add_trace(
            go.Scatter(
                x=x_garis,
                y=y_garis,
                mode="lines",
                name=f"Garis Tren Linear (r={r_pearson:+.2f})",
                line=dict(color="#111827", dash="dash", width=2.2),
                hoverinfo="skip",
            )
        )
        style_plotly(
            fig_sc,
            f"Sebaran {NAMA_VARIABEL[fitur_x]} terhadap Produktivitas Padi (2018–2024)",
            height=490,
        )
        st.plotly_chart(fig_sc, use_container_width=True)