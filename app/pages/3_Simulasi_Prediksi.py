"""
Tahap 5 — Deployment: Halaman Simulasi Skenario & Proyeksi Pasokan (CRISP-DM: Deployment)

Menyediakan antarmuka inferensi langsung (what-if scenario simulator) bagi ketiga model
regresi hasil refit penuh (2018–2024): Ridge Regression, XGBoost, dan Random Forest.
1. Simulasi per provinsi: membandingkan prediksi produktivitas (ku/ha) dan estimasi
   volume produksi gabah (ton) pada berbagai skenario anomali iklim dan luas panen.
2. Proyeksi nasional (34 provinsi): inferensi batch serentak untuk mengestimasi total
   pasokan beras nasional serta produktivitas tertimbang tahun 2025–2028.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI APLIKASI, DIREKTORI & PRESET SKENARIO ANOMALI IKLIM
# ==============================================================================
PAGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PAGE_ROOT.parent
if str(PAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PAGE_ROOT))

from ui_style import (
    COLOR_CORAL,
    COLOR_SLATE,
    apply_modern_ui,
    render_sidebar_nav,
    style_plotly,
)

MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(page_title="Simulasi dan Proyeksi", layout="wide")
apply_modern_ui()
render_sidebar_nav()

MODEL_COLORS = {
    "Ridge Regression": "#2563EB",
    "XGBoost": "#EA580C",
    "Random Forest": "#16A34A",
}

# Definisi parameter skenario anomali iklim (Normal, El Nino Sedang/Kuat, dan La Nina)
SKENARIO_IKLIM = {
    "Normal / Netral (Baseline 7 Tahun)": {
        "delta_hujan_pct": 0.0,
        "delta_suhu_c": 0.0,
        "delta_tanah": 0.0,
        "delta_bln_kering": 0,
        "oni_rata2": 0.0,
        "oni_maks": 0.3,
        "oni_min": -0.3,
        "bulan_el_nino": 0,
        "bulan_la_nina": 0,
    },
    "El Niño Sedang (Kemarau Kering)": {
        "delta_hujan_pct": -15.0,
        "delta_suhu_c": 0.6,
        "delta_tanah": -0.05,
        "delta_bln_kering": 2,
        "oni_rata2": 1.0,
        "oni_maks": 1.5,
        "oni_min": 0.3,
        "bulan_el_nino": 8,
        "bulan_la_nina": 0,
    },
    "El Niño Kuat (Kekeringan Ekstrem)": {
        "delta_hujan_pct": -28.0,
        "delta_suhu_c": 1.1,
        "delta_tanah": -0.10,
        "delta_bln_kering": 3,
        "oni_rata2": 1.6,
        "oni_maks": 2.2,
        "oni_min": 0.6,
        "bulan_el_nino": 10,
        "bulan_la_nina": 0,
    },
    "La Niña (Curah Hujan Tinggi)": {
        "delta_hujan_pct": 18.0,
        "delta_suhu_c": -0.3,
        "delta_tanah": 0.05,
        "delta_bln_kering": -2,
        "oni_rata2": -1.0,
        "oni_maks": -0.4,
        "oni_min": -1.4,
        "bulan_el_nino": 0,
        "bulan_la_nina": 10,
    },
}


# ==============================================================================
# 1. MODEL LOADING & REKONSTRUKSI FITUR INFERENSI (FEATURE PIPELINE)
# ==============================================================================
def render_section_label(text: str) -> None:
    """Menampilkan sublabel bagian di atas baris kartu metrik KPI."""
    st.markdown(
        f"<p style='font-size:0.95rem; font-weight:600; color:#1E3A8A; "
        f"margin:0.75rem 0 0.35rem 0; letter-spacing:0.01em;'>{text}</p>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def muat_semua_model():
    """Memuat artefak pipeline 3 model terlatih (refit 2018–2024) dan metadata baseline provinsi."""
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    daftar_model = {}
    for nama, fname in meta["available_models"].items():
        path = MODELS_DIR / fname
        if path.exists():
            daftar_model[nama] = joblib.load(path)
    return daftar_model, meta


def susun_fitur_simulasi(
    prov: str,
    baseline_iklim: dict,
    delta_hujan_pct: float,
    delta_suhu_c: float,
    delta_tanah: float,
    delta_bln_kering: int,
    oni_rata2: float,
    oni_maks: float,
    oni_min: float,
    bulan_el_nino: int,
    bulan_la_nina: int,
    semua_fitur: list[str],
) -> pd.DataFrame:
    """Membentuk vektor fitur skenario (1 baris) yang selaras dengan skema pipeline pelatihan."""
    row = dict(baseline_iklim)
    row["provinsi"] = prov

    # Perturbasi variabel iklim lokal terhadap baseline 7 tahun dengan batas fisik agroklimatologi
    faktor_hujan = 1.0 + (delta_hujan_pct / 100.0)
    hujan_baru = max(200.0, baseline_iklim["curah_hujan_tahunan_mm"] * faktor_hujan)
    kemarau_baru = max(0.0, baseline_iklim["curah_hujan_kemarau_mm"] * faktor_hujan)
    suhu_baru = baseline_iklim["suhu_rata2_c"] + delta_suhu_c
    tanah_baru = min(1.0, max(0.1, baseline_iklim["kelembapan_tanah_rata2"] + delta_tanah))

    row["curah_hujan_tahunan_mm"] = hujan_baru
    row["curah_hujan_kemarau_mm"] = kemarau_baru
    row["jumlah_bulan_kering"] = int(min(12, max(0, round(baseline_iklim["jumlah_bulan_kering"] + delta_bln_kering))))
    row["jumlah_bulan_basah"] = int(min(12, max(0, round(baseline_iklim["jumlah_bulan_basah"] - delta_bln_kering))))
    row["suhu_rata2_c"] = suhu_baru
    row["suhu_maks_tahunan_c"] = baseline_iklim["suhu_maks_tahunan_c"] + delta_suhu_c
    row["suhu_min_tahunan_c"] = baseline_iklim["suhu_min_tahunan_c"] + delta_suhu_c
    row["kelembapan_tanah_rata2"] = tanah_baru
    row["kelembapan_tanah_min"] = min(1.0, max(0.05, baseline_iklim["kelembapan_tanah_min"] + delta_tanah))

    # Feature Engineering Konsisten: hitung ulang anomali lokal terhadap baseline provinsi
    row["anomali_hujan_mm"] = hujan_baru - baseline_iklim["curah_hujan_tahunan_mm"]
    row["anomali_suhu_c"] = delta_suhu_c
    row["anomali_kelembapan_tanah"] = tanah_baru - baseline_iklim["kelembapan_tanah_rata2"]

    # Indikator anomali iklim global (ENSO / NOAA ONI)
    row["oni_rata2"] = oni_rata2
    row["oni_maks"] = oni_maks
    row["oni_min"] = oni_min
    row["bulan_el_nino"] = bulan_el_nino
    row["bulan_la_nina"] = bulan_la_nina

    return pd.DataFrame([row])[semua_fitur]


models, meta = muat_semua_model()
semua_fitur = meta["categorical_features"] + meta["numeric_features"]
urutan_model = [m for m in ["Ridge Regression", "XGBoost", "Random Forest"] if m in models]

st.title("Simulasi Testing 3 Model dan Proyeksi Tahun 2026")
st.info(
    "Ketiga model (Ridge Regression, XGBoost, dan Random Forest) dilatih ulang pada data historis "
    "2018–2024 dan dijalankan secara bersamaan di bawah ini. Proyeksi tahun 2025–2028 merupakan "
    "proyeksi berbasis skenario iklim dan luas panen."
)

tab_prov, tab_nas = st.tabs([
    "Simulasi dan Komparasi 3 Model (Per Provinsi)",
    "Proyeksi Nasional 34 Provinsi (Tahun 2025–2028)",
])


# ==============================================================================
# 2. INFERENSI SKENARIO PER PROVINSI (WHAT-IF ANALYSIS & KOMPARASI 3 MODEL)
# ==============================================================================
with tab_prov:
    with st.container(border=True):
        st.subheader("Parameter Skenario Simulasi")
        p_col1, p_col2, p_col3 = st.columns(3)
        tahun_target = p_col1.selectbox("Tahun Proyeksi:", [2025, 2026, 2027, 2028], index=1, key="thn_prov")
        prov_pilih = p_col2.selectbox("Pilih Provinsi:", meta["provinces"], index=meta["provinces"].index("JAWA TIMUR"))
        skenario_pilih = p_col3.selectbox("Preset Skenario Iklim:", list(SKENARIO_IKLIM.keys()), index=1)
        preset = SKENARIO_IKLIM[skenario_pilih]

        st.markdown("**Penyesuaian Parameter Iklim dan Lahan (Opsional)**")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            d_hujan = st.slider("Perubahan Curah Hujan (%)", -40.0, 40.0, float(preset["delta_hujan_pct"]), 1.0)
            d_suhu = st.slider("Perubahan Suhu Rata-rata (°C)", -1.5, 2.5, float(preset["delta_suhu_c"]), 0.1)
            d_tanah = st.slider("Perubahan Kelembapan Tanah (GWETROOT)", -0.15, 0.15, float(preset["delta_tanah"]), 0.01)
        with s_col2:
            oni_val = st.slider("Rata-rata Indeks ONI (°C)", -2.0, 2.5, float(preset["oni_rata2"]), 0.1)
            d_luas_pct = st.slider("Perubahan Luas Panen vs 2024 (%)", -20.0, 20.0, 0.0, 1.0)

    # Pembentukan input fitur skenario & penyesuaian luas panen simulasi
    base_info = meta["province_baselines"][prov_pilih]
    luas_sim = base_info["luas_panen_ha_2024"] * (1.0 + d_luas_pct / 100.0)

    bln_en = int(preset["bulan_el_nino"]) if abs(oni_val - preset["oni_rata2"]) < 0.05 else (9 if oni_val >= 0.5 else 0)
    bln_ln = int(preset["bulan_la_nina"]) if abs(oni_val - preset["oni_rata2"]) < 0.05 else (9 if oni_val <= -0.5 else 0)

    X_sim = susun_fitur_simulasi(
        prov=prov_pilih,
        baseline_iklim=base_info["iklim_rata2"],
        delta_hujan_pct=d_hujan,
        delta_suhu_c=d_suhu,
        delta_tanah=d_tanah,
        delta_bln_kering=int(preset["delta_bln_kering"]),
        oni_rata2=oni_val,
        oni_maks=max(oni_val + 0.4, preset["oni_maks"]) if oni_val >= 0 else oni_val + 0.4,
        oni_min=min(oni_val - 0.4, preset["oni_min"]) if oni_val <= 0 else oni_val - 0.4,
        bulan_el_nino=bln_en,
        bulan_la_nina=bln_ln,
        semua_fitur=semua_fitur,
    )

    # Inferensi Paralel 3 Model & Konversi Pasokan: Produksi (ton) = (Produktivitas x Luas Panen) / 10
    st.subheader(f"Hasil Prediksi 3 Model — {prov_pilih} ({tahun_target})")
    hasil_rows = []
    for nama_m in urutan_model:
        pred_yld = float(models[nama_m].predict(X_sim)[0])
        pred_prod = (pred_yld * luas_sim) / 10.0
        delta_yld = pred_yld - base_info["produktivitas_2024_ku_ha"]
        delta_prod = pred_prod - base_info["produksi_ton_2024"]
        hasil_rows.append({
            "Model": nama_m,
            "Label": f"{nama_m} (Terbaik)" if nama_m == meta["best_model_name"] else nama_m,
            "Prediksi Produktivitas (ku/ha)": round(pred_yld, 2),
            "Selisih vs Aktual 2024 (ku/ha)": round(delta_yld, 2),
            "Estimasi Produksi (ton)": round(pred_prod, 0),
            "Selisih Produksi vs 2024 (ton)": round(delta_prod, 0),
        })

    render_section_label("Produktivitas")
    cols_kpi_top = st.columns(len(hasil_rows))
    for col_ui, item in zip(cols_kpi_top, hasil_rows):
        col_ui.metric(
            item["Label"],
            f"{item['Prediksi Produktivitas (ku/ha)']:.2f} ku/ha",
            f"{item['Selisih vs Aktual 2024 (ku/ha)']:+.2f} ku/ha vs 2024",
        )

    render_section_label("Produksi")
    cols_kpi_bot = st.columns(len(hasil_rows))
    for col_ui, item in zip(cols_kpi_bot, hasil_rows):
        col_ui.metric(
            item["Label"],
            f"{item['Estimasi Produksi (ton)']:,.0f} ton",
            f"{item['Selisih Produksi vs 2024 (ton)']:+,.0f} ton vs 2024",
        )

    st.markdown("")
    df_comp = pd.DataFrame(hasil_rows).drop(columns=["Label"])

    # Komparasi visual prediksi 3 model terhadap baseline aktual 2024 & rata-rata historis 2018–2024
    with st.container(border=True):
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                x=df_comp["Model"],
                y=df_comp["Prediksi Produktivitas (ku/ha)"],
                marker_color=[MODEL_COLORS.get(m, "#2563EB") for m in df_comp["Model"]],
                text=[f"{v:.2f}" for v in df_comp["Prediksi Produktivitas (ku/ha)"]],
                textposition="outside",
                width=0.42,
                name=f"Prediksi {tahun_target}",
            )
        )
        fig_bar.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[base_info["produktivitas_2024_ku_ha"]] * 2,
                xaxis="x2",
                mode="lines",
                line=dict(color=COLOR_CORAL, dash="dash", width=2.2),
                name=f"Aktual 2024 ({base_info['produktivitas_2024_ku_ha']:.2f} ku/ha)",
                hovertemplate=f"Aktual 2024: {base_info['produktivitas_2024_ku_ha']:.2f} ku/ha<extra></extra>",
            )
        )
        fig_bar.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[base_info["produktivitas_rata2_ku_ha"]] * 2,
                xaxis="x2",
                mode="lines",
                line=dict(color=COLOR_SLATE, dash="dot", width=2.2),
                name=f"Rata-rata 2018–2024 ({base_info['produktivitas_rata2_ku_ha']:.2f} ku/ha)",
                hovertemplate=f"Rata-rata 2018–2024: {base_info['produktivitas_rata2_ku_ha']:.2f} ku/ha<extra></extra>",
            )
        )
        ymin = min(
            df_comp["Prediksi Produktivitas (ku/ha)"].min(),
            base_info["produktivitas_2024_ku_ha"],
            base_info["produktivitas_rata2_ku_ha"],
        ) - 5
        ymax = max(
            df_comp["Prediksi Produktivitas (ku/ha)"].max(),
            base_info["produktivitas_2024_ku_ha"],
            base_info["produktivitas_rata2_ku_ha"],
        ) + 6
        style_plotly(
            fig_bar,
            f"Komparasi Prediksi 3 Model untuk {prov_pilih} Tahun {tahun_target}",
            height=450,
        )
        fig_bar.update_layout(
            xaxis_title="Algoritma Regresi",
            yaxis_title="Produktivitas (ku/ha)",
            yaxis_range=[max(0, ymin), ymax],
            xaxis2=dict(overlaying="x", range=[0, 1], visible=False, fixedrange=True),
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1.0,
                xanchor="left",
                x=1.02,
            ),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with st.container(border=True):
        st.markdown("**Tabel Rincian Hasil Simulasi**")
        st.dataframe(df_comp, use_container_width=True, hide_index=True)


# ==============================================================================
# 3. INFERENSI BATCH & PROYEKSI PASOKAN NASIONAL (34 PROVINSI)
# ==============================================================================
with tab_nas:
    with st.container(border=True):
        st.subheader("Pengaturan Proyeksi Pasokan Beras Nasional (34 Provinsi)")
        c_n1, c_n2, c_n3 = st.columns(3)
        tahun_nas = c_n1.selectbox("Pilih Tahun Proyeksi Nasional:", [2025, 2026, 2027, 2028], index=1, key="thn_nas")
        sken_nas = c_n2.selectbox("Skenario Iklim Nasional:", list(SKENARIO_IKLIM.keys()), index=1, key="sken_nas")
        luas_nas_pct = c_n3.slider("Asumsi Perubahan Luas Panen Nasional vs 2024 (%)", -10.0, 10.0, 0.0, 0.5)

    # Konstruksi matriks fitur batch untuk seluruh 34 provinsi berdasarkan skenario terpilih
    p_nas = SKENARIO_IKLIM[sken_nas]
    baris_X = []
    luas_list = []
    luas_2024_list = []
    prod_2024_list = []

    for prov in meta["provinces"]:
        b = meta["province_baselines"][prov]
        baris_X.append(
            susun_fitur_simulasi(
                prov=prov,
                baseline_iklim=b["iklim_rata2"],
                delta_hujan_pct=p_nas["delta_hujan_pct"],
                delta_suhu_c=p_nas["delta_suhu_c"],
                delta_tanah=p_nas["delta_tanah"],
                delta_bln_kering=p_nas["delta_bln_kering"],
                oni_rata2=p_nas["oni_rata2"],
                oni_maks=p_nas["oni_maks"],
                oni_min=p_nas["oni_min"],
                bulan_el_nino=p_nas["bulan_el_nino"],
                bulan_la_nina=p_nas["bulan_la_nina"],
                semua_fitur=semua_fitur,
            )
        )
        luas_list.append(b["luas_panen_ha_2024"] * (1.0 + luas_nas_pct / 100.0))
        luas_2024_list.append(b["luas_panen_ha_2024"])
        prod_2024_list.append(b["produksi_ton_2024"])

    X_nas_all = pd.concat(baris_X, ignore_index=True)
    total_luas_nas = sum(luas_list)
    total_luas_2024 = sum(luas_2024_list)
    total_prod_2024 = sum(prod_2024_list)
    yld_tertimbang_2024 = (total_prod_2024 / total_luas_2024) * 10.0

    df_nas_out = pd.DataFrame({
        "provinsi": meta["provinces"],
        "luas_panen_proyeksi_ha": luas_list,
        "produksi_2024_ton": prod_2024_list,
    })

    # Batch Inference 3 Model & Agregasi Nasional (Total Produksi + Produktivitas Tertimbang)
    nas_summary = []
    for nama_m in urutan_model:
        preds_yld = models[nama_m].predict(X_nas_all)
        preds_prod = (preds_yld * df_nas_out["luas_panen_proyeksi_ha"].values) / 10.0
        tot_prod = float(preds_prod.sum())
        yld_tertimbang = (tot_prod / total_luas_nas) * 10.0
        selisih_jt = (tot_prod - total_prod_2024) / 1e6
        selisih_yld = yld_tertimbang - yld_tertimbang_2024
        label_m = f"{nama_m} (Terbaik)" if nama_m == meta["best_model_name"] else nama_m

        slug = nama_m.lower().replace(" ", "_")
        df_nas_out[f"yld_{slug}"] = preds_yld.round(2)
        df_nas_out[f"prod_{slug}_ton"] = preds_prod.round(0)
        nas_summary.append({
            "label": f"{label_m} — {tahun_nas}",
            "label_short": label_m,
            "tot_prod_jt": tot_prod / 1e6,
            "selisih_jt": selisih_jt,
            "yld_tertimbang": yld_tertimbang,
            "selisih_yld": selisih_yld,
        })

    render_section_label("Produksi")
    cols_nas_top = st.columns(len(nas_summary))
    for col_ui, item in zip(cols_nas_top, nas_summary):
        col_ui.metric(
            item["label"],
            f"{item['tot_prod_jt']:.2f} Juta Ton",
            f"{item['selisih_jt']:+.2f} jt ton vs 2024",
        )

    render_section_label("Produktivitas")
    cols_nas_bot = st.columns(len(nas_summary))
    for col_ui, item in zip(cols_nas_bot, nas_summary):
        col_ui.metric(
            item["label_short"],
            f"{item['yld_tertimbang']:.2f} ku/ha",
            f"{item['selisih_yld']:+.2f} ku/ha vs 2024",
        )

    st.markdown("")

    # Visualisasi proyeksi 10 provinsi lumbung padi utama & ekspor tabel 34 provinsi
    with st.container(border=True):
        top10_nas = df_nas_out.nlargest(10, "produksi_2024_ton").copy()
        melt_cols = [f"prod_{m.lower().replace(' ', '_')}_ton" for m in urutan_model]
        df_melt = top10_nas.melt(
            id_vars="provinsi",
            value_vars=melt_cols,
            var_name="Model",
            value_name="Produksi (Ton)",
        )
        df_melt["Produksi (Juta Ton)"] = df_melt["Produksi (Ton)"] / 1e6
        df_melt["Model"] = df_melt["Model"].replace({
            "prod_ridge_regression_ton": "Ridge Regression",
            "prod_xgboost_ton": "XGBoost",
            "prod_random_forest_ton": "Random Forest",
        })

        fig_nas = px.bar(
            df_melt,
            x="provinsi",
            y="Produksi (Juta Ton)",
            color="Model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            labels={"provinsi": "Provinsi"},
        )
        style_plotly(
            fig_nas,
            f"Komparasi Proyeksi Produksi 3 Model di 10 Lumbung Padi Utama ({tahun_nas} — {sken_nas})",
            height=470,
        )
        fig_nas.update_layout(
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1.0,
                xanchor="left",
                x=1.02,
            ),
        )
        st.plotly_chart(fig_nas, use_container_width=True)

    with st.container(border=True):
        st.markdown(f"**Tabel Lengkap Proyeksi 34 Provinsi Tahun {tahun_nas}**")
        st.dataframe(df_nas_out, use_container_width=True, hide_index=True)
        csv_bytes = df_nas_out.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Unduh Hasil Proyeksi 34 Provinsi Tahun {tahun_nas} (CSV)",
            data=csv_bytes,
            file_name=f"proyeksi_padi_{tahun_nas}_3model.csv",
            mime="text/csv",
        )