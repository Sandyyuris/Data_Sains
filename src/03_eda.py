"""
Tahap 3 — Exploratory Data Analysis / EDA (CRISP-DM: Data Understanding)

Skrip ini menganalisis dataset utama panel provinsi (238 x 24) dan dataset pendukung
bulanan nasional (84 x 9) periode 2018–2024 untuk menghasilkan:
1. 5 tabel ringkasan statistik (statistik deskriptif, tren nasional, korelasi,
   pola musiman bulanan, serta daftar lengkap outlier berbasis metode IQR).
2. 16 grafik formal terpisah (300 DPI) yang mencakup analisis tren temporal,
   sebaran spasial, musiman, distribusi & outlier, multikolinearitas, dan bivariat.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ==============================================================================
# KONFIGURASI DIREKTORI, GAYA VISUALISASI & DEFINISI VARIABEL
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "outputs" / "figures"
METRIC_DIR = BASE_DIR / "outputs" / "metrics"

FIG_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.weight": "normal",
    "axes.titleweight": "normal",
    "axes.labelweight": "normal",
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9.5,
    "axes.edgecolor": "#4D4D4D",
    "axes.linewidth": 0.8,
    "grid.color": "#D9D9D9",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
})

URUTAN_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

FITUR_IKLIM = [
    "curah_hujan_tahunan_mm",
    "curah_hujan_kemarau_mm",
    "jumlah_bulan_kering",
    "jumlah_bulan_basah",
    "suhu_rata2_c",
    "suhu_maks_tahunan_c",
    "suhu_min_tahunan_c",
    "kelembapan_rata2_pct",
    "radiasi_matahari_rata2",
    "kelembapan_tanah_rata2",
    "kelembapan_tanah_min",
    "anomali_hujan_mm",
    "anomali_suhu_c",
    "anomali_kelembapan_tanah",
    "oni_rata2",
    "oni_maks",
    "oni_min",
    "bulan_el_nino",
    "bulan_la_nina",
]

LABEL_FITUR = {
    "produktivitas_ku_ha": "Produktivitas Padi (ku/ha)",
    "curah_hujan_tahunan_mm": "Curah Hujan Tahunan (mm)",
    "curah_hujan_kemarau_mm": "Curah Hujan Kemarau Jun–Sep (mm)",
    "jumlah_bulan_kering": "Jumlah Bulan Kering (<100 mm)",
    "jumlah_bulan_basah": "Jumlah Bulan Basah (>200 mm)",
    "suhu_rata2_c": "Suhu Rata-rata Tahunan (°C)",
    "suhu_maks_tahunan_c": "Suhu Maksimum Tahunan (°C)",
    "suhu_min_tahunan_c": "Suhu Minimum Tahunan (°C)",
    "kelembapan_rata2_pct": "Kelembapan Udara Rata-rata (%)",
    "radiasi_matahari_rata2": "Radiasi Matahari (MJ/m²/hari)",
    "kelembapan_tanah_rata2": "Kelembapan Tanah Rata-rata (GWETROOT)",
    "kelembapan_tanah_min": "Kelembapan Tanah Minimum (GWETROOT)",
    "anomali_hujan_mm": "Anomali Curah Hujan Lokal (mm)",
    "anomali_suhu_c": "Anomali Suhu Lokal (°C)",
    "anomali_kelembapan_tanah": "Anomali Kelembapan Tanah Lokal",
    "oni_rata2": "Indeks ONI Rata-rata (°C)",
    "oni_maks": "Indeks ONI Maksimum (°C)",
    "oni_min": "Indeks ONI Minimum (°C)",
    "bulan_el_nino": "Jumlah Bulan El Niño",
    "bulan_la_nina": "Jumlah Bulan La Niña",
}


# ==============================================================================
# 1. DATA LOADING & UTILITAS VISUALISASI
# ==============================================================================
def _rapikan_sumbu(ax, buang_kanan: bool = True) -> None:
    """Menghilangkan garis bingkai atas dan kanan pada sumbu grafik."""
    ax.spines["top"].set_visible(False)
    if buang_kanan:
        ax.spines["right"].set_visible(False)


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memuat dataset utama (panel provinsi tahunan) dan dataset pendukung (nasional bulanan)."""
    path_prov = PROCESSED_DIR / "dataset_final_padi_iklim_2018_2024.csv"
    path_bul = PROCESSED_DIR / "dataset_bulanan_nasional_2018_2024.csv"

    df_prov = pd.read_csv(path_prov)
    df_bul = pd.read_csv(path_bul, parse_dates=["tanggal"])
    return df_prov, df_bul


# ==============================================================================
# 2. STATISTIK DESKRIPTIF, KORELASI & DETEKSI OUTLIER (TABEL RINGKASAN)
# ==============================================================================
def export_summary_tables(df_prov: pd.DataFrame, df_bul: pd.DataFrame) -> None:
    """Mengekspor 5 tabel ringkasan EDA: statistik deskriptif, tren, korelasi, musiman, dan outlier IQR."""
    # Descriptive Statistics: ukuran pemusatan, sebaran, median, dan Interquartile Range (IQR)
    kolom_num = [c for c in df_prov.columns if c not in ["tahun", "provinsi"]]
    desc = df_prov[kolom_num].describe().T
    desc["median"] = df_prov[kolom_num].median()
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc = desc[["count", "mean", "std", "min", "25%", "median", "75%", "iqr", "max"]].round(3)
    desc.to_csv(METRIC_DIR / "eda_statistik_deskriptif.csv")

    # Temporal Summary: agregasi luas panen, produksi, produktivitas tertimbang, & iklim nasional per tahun
    tahunan = (
        df_prov.groupby("tahun", as_index=False)
        .agg(
            total_luas_panen_ha=("luas_panen_ha", "sum"),
            total_produksi_ton=("produksi_ton", "sum"),
            rata2_hujan_mm=("curah_hujan_tahunan_mm", "mean"),
            rata2_suhu_c=("suhu_rata2_c", "mean"),
            oni_rata2=("oni_rata2", "first"),
            oni_maks=("oni_maks", "first"),
            bulan_el_nino=("bulan_el_nino", "first"),
            bulan_la_nina=("bulan_la_nina", "first"),
        )
    )
    tahunan["produktivitas_tertimbang_ku_ha"] = (
        tahunan["total_produksi_ton"] / tahunan["total_luas_panen_ha"]
    ) * 10
    tahunan.round(3).to_csv(METRIC_DIR / "eda_ringkasan_tahunan_nasional.csv", index=False)

    # Correlation Analysis: uji hubungan linear (Pearson) & monotonik (Spearman) terhadap target
    kor_rows = []
    for col in FITUR_IKLIM:
        kor_rows.append({
            "fitur": col,
            "pearson_r": df_prov["produktivitas_ku_ha"].corr(df_prov[col], method="pearson"),
            "spearman_rho": df_prov["produktivitas_ku_ha"].corr(df_prov[col], method="spearman"),
        })
    df_kor = (
        pd.DataFrame(kor_rows)
        .assign(abs_pearson=lambda d: d["pearson_r"].abs())
        .sort_values("abs_pearson", ascending=False)
        .drop(columns=["abs_pearson"])
        .round(4)
    )
    df_kor.to_csv(METRIC_DIR / "eda_korelasi_target.csv", index=False)

    # Seasonality Analysis: identifikasi bulan puncak panen & proporsi produksi awal tahun vs panen raya
    ringkas_bul = []
    for thn, grp in df_bul.groupby("tahun"):
        tot = grp["produksi_nasional_ton"].sum()
        puncak = grp.loc[grp["produksi_nasional_ton"].idxmax()]
        terendah = grp.loc[grp["produksi_nasional_ton"].idxmin()]
        jan_feb = grp[grp["bulan"].isin([1, 2])]["produksi_nasional_ton"].sum()
        mar_mei = grp[grp["bulan"].isin([3, 4, 5])]["produksi_nasional_ton"].sum()
        ringkas_bul.append({
            "tahun": thn,
            "total_produksi_juta_ton": round(tot / 1e6, 2),
            "bulan_puncak_panen": puncak["nama_bulan"],
            "produksi_puncak_juta_ton": round(puncak["produksi_nasional_ton"] / 1e6, 2),
            "bulan_terendah": terendah["nama_bulan"],
            "produksi_terendah_juta_ton": round(terendah["produksi_nasional_ton"] / 1e6, 2),
            "porsi_jan_feb_pct": round(jan_feb / tot * 100, 2),
            "porsi_mar_mei_pct": round(mar_mei / tot * 100, 2),
        })
    pd.DataFrame(ringkas_bul).to_csv(
        METRIC_DIR / "eda_ringkasan_produksi_bulanan.csv", index=False
    )

    # Outlier Detection (Metode 1,5 x IQR): deteksi outlier target per tahun serta target & fitur iklim global
    outlier_rows = []
    for thn, grp in df_prov.groupby("tahun"):
        q1, q3 = grp["produktivitas_ku_ha"].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        sub = grp[(grp["produktivitas_ku_ha"] < lo) | (grp["produktivitas_ku_ha"] > hi)]
        for _, r in sub.iterrows():
            outlier_rows.append({
                "cakupan": f"Per Tahun ({thn})",
                "variabel": "produktivitas_ku_ha",
                "tahun": int(r["tahun"]),
                "provinsi": r["provinsi"],
                "nilai": round(float(r["produktivitas_ku_ha"]), 3),
                "batas_bawah_iqr": round(float(lo), 3),
                "batas_atas_iqr": round(float(hi), 3),
                "kategori": "Atas" if r["produktivitas_ku_ha"] > hi else "Bawah",
            })

    for col in ["produktivitas_ku_ha"] + FITUR_IKLIM:
        q1, q3 = df_prov[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        sub = df_prov[(df_prov[col] < lo) | (df_prov[col] > hi)]
        for _, r in sub.iterrows():
            outlier_rows.append({
                "cakupan": "Global (2018-2024)",
                "variabel": col,
                "tahun": int(r["tahun"]),
                "provinsi": r["provinsi"],
                "nilai": round(float(r[col]), 3),
                "batas_bawah_iqr": round(float(lo), 3),
                "batas_atas_iqr": round(float(hi), 3),
                "kategori": "Atas" if r[col] > hi else "Bawah",
            })

    pd.DataFrame(outlier_rows).to_csv(METRIC_DIR / "eda_daftar_outlier_iqr.csv", index=False)
    print(f"[Tabel] 5 file ringkasan EDA (termasuk daftar lengkap outlier IQR) tersimpan di {METRIC_DIR}.")


# ==============================================================================
# 3. ANALISIS TREN TEMPORAL & SEBARAN SPASIAL (GRAFIK 01–04)
# ==============================================================================
def plot_01_tren_produksi_produktivitas(df_prov: pd.DataFrame) -> None:
    """Grafik 01: Tren Total Produksi dan Produktivitas Tertimbang Nasional (2018–2024)."""
    tahunan = (
        df_prov.groupby("tahun", as_index=False)
        .agg(luas=("luas_panen_ha", "sum"), produksi=("produksi_ton", "sum"))
    )
    tahunan["produksi_juta_ton"] = tahunan["produksi"] / 1e6
    tahunan["produktivitas_ku_ha"] = (tahunan["produksi"] / tahunan["luas"]) * 10

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
    bars = ax1.bar(
        tahunan["tahun"], tahunan["produksi_juta_ton"],
        color="#4C72B0", alpha=0.85, width=0.52, edgecolor="#2F4B7C", linewidth=0.7,
        label="Total Produksi Nasional (Juta Ton)"
    )
    ax1.set_xlabel("Tahun")
    ax1.set_ylabel("Total Produksi (Juta Ton)")
    ax1.set_xticks(tahunan["tahun"])
    ax1.set_ylim(max(0, tahunan["produksi_juta_ton"].min() - 6), tahunan["produksi_juta_ton"].max() + 5)
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(
        tahunan["tahun"], tahunan["produktivitas_ku_ha"],
        color="#C44E52", marker="o", linewidth=2.0, markersize=6,
        label="Produktivitas Tertimbang Nasional (ku/ha)"
    )
    ax2.set_ylabel("Produktivitas Tertimbang (ku/ha)")
    ax2.set_ylim(tahunan["produktivitas_ku_ha"].min() - 2.0, tahunan["produktivitas_ku_ha"].max() + 2.5)
    ax2.grid(False)
    for x, y in zip(tahunan["tahun"], tahunan["produktivitas_ku_ha"]):
        ax2.text(x, y + 0.25, f"{y:.2f}", color="#8C2D30", ha="center", va="bottom", fontsize=9)

    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.set_title("Tren Total Produksi dan Produktivitas Padi Nasional (2018–2024)", pad=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_tren_produksi_produktivitas_nasional.png", bbox_inches="tight")
    plt.close(fig)
    print("[01/16] 01_tren_produksi_produktivitas_nasional.png tersimpan.")


def plot_02_tren_indeks_oni(df_prov: pd.DataFrame) -> None:
    """Grafik 02: Rata-rata Tahunan Indeks ONI NOAA (2018–2024)."""
    tahunan = df_prov.groupby("tahun", as_index=False)["oni_rata2"].first()
    warna_oni = [
        "#C44E52" if v >= 0.5 else ("#4C72B0" if v <= -0.5 else "#8C8C8C")
        for v in tahunan["oni_rata2"]
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    bars = ax.bar(
        tahunan["tahun"], tahunan["oni_rata2"],
        color=warna_oni, width=0.52, edgecolor="#333333", linewidth=0.6
    )
    ax.axhline(0.5, color="#A93226", linestyle="--", linewidth=1.1, label="Ambang Batas El Niño (+0,5 °C)")
    ax.axhline(-0.5, color="#2471A3", linestyle="--", linewidth=1.1, label="Ambang Batas La Niña (-0,5 °C)")
    ax.axhline(0, color="#333333", linewidth=0.8)

    for bar, v in zip(bars, tahunan["oni_rata2"]):
        offset = 0.06 if v >= 0 else -0.09
        ax.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.2f}", ha="center", va="center", fontsize=9)

    ax.set_xticks(tahunan["tahun"])
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Rata-rata Indeks ONI (°C)")
    ax.set_ylim(min(-1.2, tahunan["oni_rata2"].min() - 0.3), max(1.2, tahunan["oni_rata2"].max() + 0.3))
    ax.set_title("Perkembangan Rata-rata Tahunan Oceanic Niño Index (ONI) Periode 2018–2024", pad=12)
    ax.legend(loc="best", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_tren_indeks_oni_tahunan.png", bbox_inches="tight")
    plt.close(fig)
    print("[02/16] 02_tren_indeks_oni_tahunan.png tersimpan.")


def plot_03_top10_produksi(df_prov: pd.DataFrame) -> None:
    """Grafik 03: Sepuluh Provinsi Sentra dengan Rata-rata Produksi Padi Tertinggi (2018–2024)."""
    top10 = (
        df_prov.groupby("provinsi", as_index=False)["produksi_ton"]
        .mean()
        .assign(rata2_juta_ton=lambda d: d["produksi_ton"] / 1e6)
        .nlargest(10, "rata2_juta_ton")
        .sort_values("rata2_juta_ton")
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.barh(top10["provinsi"], top10["rata2_juta_ton"], color="#3B6E8C", edgecolor="#254A60", linewidth=0.6)
    for idx, val in enumerate(top10["rata2_juta_ton"]):
        ax.text(val + top10["rata2_juta_ton"].max() * 0.015, idx, f"{val:.2f}", va="center", fontsize=9)

    ax.set_xlim(0, top10["rata2_juta_ton"].max() * 1.14)
    ax.set_xlabel("Rata-rata Produksi Padi Tahunan (Juta Ton)")
    ax.set_ylabel("Provinsi")
    ax.set_title("Sepuluh Provinsi dengan Rata-rata Produksi Padi Tertinggi (2018–2024)", pad=12)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_top10_provinsi_produksi.png", bbox_inches="tight")
    plt.close(fig)
    print("[03/16] 03_top10_provinsi_produksi.png tersimpan.")


def plot_04_produktivitas_seluruh_provinsi(df_prov: pd.DataFrame) -> None:
    """Grafik 04: Disparitas Rata-rata Produktivitas Padi Seluruh 34 Provinsi (2018–2024)."""
    all_yld = (
        df_prov.groupby("provinsi", as_index=False)["produktivitas_ku_ha"]
        .mean()
        .sort_values("produktivitas_ku_ha")
    )
    mean_yld = df_prov["produktivitas_ku_ha"].mean()

    fig, ax = plt.subplots(figsize=(10, 10.5))
    ax.barh(
        all_yld["provinsi"], all_yld["produktivitas_ku_ha"],
        color="#4C72B0", edgecolor="#2F4B7C", linewidth=0.5, height=0.72
    )
    ax.axvline(
        mean_yld, color="#C44E52", linestyle="--", linewidth=1.2,
        label=f"Rata-rata 34 Provinsi ({mean_yld:.2f} ku/ha)"
    )
    for idx, val in enumerate(all_yld["produktivitas_ku_ha"]):
        ax.text(val + 0.6, idx, f"{val:.2f}", va="center", fontsize=8.5)

    ax.set_xlim(0, all_yld["produktivitas_ku_ha"].max() * 1.14)
    ax.set_xlabel("Rata-rata Produktivitas Padi (ku/ha)")
    ax.set_ylabel("Provinsi")
    ax.set_title("Rata-rata Produktivitas Padi Seluruh 34 Provinsi di Indonesia (2018–2024)", pad=12)
    ax.legend(loc="lower right", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_produktivitas_seluruh_provinsi.png", bbox_inches="tight")
    plt.close(fig)
    print("[04/16] 04_produktivitas_seluruh_provinsi.png tersimpan.")


# ==============================================================================
# 4. ANALISIS POLA MUSIMAN & DERET WAKTU BULANAN (GRAFIK 05–06)
# ==============================================================================
def plot_05_pola_musiman_bulanan(df_bul: pd.DataFrame) -> None:
    """Grafik 05: Pola Musiman dan Pergeseran Puncak Panen Produksi Padi Bulanan Nasional."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    palet_tahun = sns.color_palette("tab10", n_colors=df_bul["tahun"].nunique())
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    for idx, (thn, grp) in enumerate(df_bul.groupby("tahun")):
        grp = grp.sort_values("bulan")
        ax.plot(
            grp["bulan"], grp["produksi_nasional_ton"] / 1e6,
            color=palet_tahun[idx], marker=markers[idx % len(markers)],
            linewidth=1.7, markersize=5, label=str(thn)
        )

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(URUTAN_BULAN)
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Produksi Padi Nasional (Juta Ton)")
    ax.set_title("Pola Musiman Produksi Padi Bulanan Nasional per Tahun (2018–2024)", pad=12)
    ax.legend(title="Tahun", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_pola_musiman_produksi_bulanan.png", bbox_inches="tight")
    plt.close(fig)
    print("[05/16] 05_pola_musiman_produksi_bulanan.png tersimpan.")


def plot_06_deret_waktu_bulanan_oni(df_bul: pd.DataFrame) -> None:
    """Grafik 06: Deret Waktu Produksi Padi Bulanan Nasional dan Indeks ONI Bulanan (84 Bulan)."""
    fig, ax1 = plt.subplots(figsize=(11.5, 5.2))
    ax1.plot(
        df_bul["tanggal"], df_bul["produksi_nasional_ton"] / 1e6,
        color="#2F4B7C", linewidth=1.7, label="Produksi Padi Bulanan (Juta Ton)"
    )
    ax1.set_xlabel("Periode (Tahun)")
    ax1.set_ylabel("Produksi Padi Nasional (Juta Ton)")
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax2 = ax1.twinx()
    ax2.fill_between(
        df_bul["tanggal"], df_bul["oni_bulanan"], 0,
        where=(df_bul["oni_bulanan"] >= 0), interpolate=True,
        color="#C44E52", alpha=0.25, label="Indeks ONI Positif (> 0 °C)"
    )
    ax2.fill_between(
        df_bul["tanggal"], df_bul["oni_bulanan"], 0,
        where=(df_bul["oni_bulanan"] < 0), interpolate=True,
        color="#4C72B0", alpha=0.25, label="Indeks ONI Negatif (< 0 °C)"
    )
    ax2.axhline(0.5, color="#A93226", linestyle="--", linewidth=0.9, label="Ambang El Niño (+0,5 °C)")
    ax2.axhline(-0.5, color="#2471A3", linestyle="--", linewidth=0.9, label="Ambang La Niña (-0,5 °C)")
    ax2.set_ylabel("Indeks ONI Bulanan (°C)")
    ax2.grid(False)

    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)
    ax1.set_title("Deret Waktu Produksi Padi Bulanan Nasional dan Indeks ONI NOAA (2018–2024)", pad=12)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_deret_waktu_produksi_bulanan_oni.png", bbox_inches="tight")
    plt.close(fig)
    print("[06/16] 06_deret_waktu_produksi_bulanan_oni.png tersimpan.")


# ==============================================================================
# 5. ANALISIS DISTRIBUSI & DETEKSI OUTLIER (GRAFIK 07–10)
# ==============================================================================
def plot_07_histogram_produktivitas(df_prov: pd.DataFrame) -> None:
    """Grafik 07: Distribusi Frekuensi dan Estimasi Kepadatan (KDE) Variabel Target."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.histplot(
        df_prov["produktivitas_ku_ha"], bins=22, kde=True,
        color="#4C72B0", edgecolor="#FFFFFF", alpha=0.75, ax=ax
    )

    mean_v = df_prov["produktivitas_ku_ha"].mean()
    med_v = df_prov["produktivitas_ku_ha"].median()
    q1_v = df_prov["produktivitas_ku_ha"].quantile(0.25)
    q3_v = df_prov["produktivitas_ku_ha"].quantile(0.75)

    ax.axvline(mean_v, color="#C44E52", linestyle="--", linewidth=1.4, label=f"Mean ({mean_v:.2f} ku/ha)")
    ax.axvline(med_v, color="#2E7D32", linestyle="-.", linewidth=1.4, label=f"Median ({med_v:.2f} ku/ha)")
    ax.axvline(q1_v, color="#666666", linestyle=":", linewidth=1.2, label=f"Q1 ({q1_v:.2f} ku/ha)")
    ax.axvline(q3_v, color="#666666", linestyle=":", linewidth=1.2, label=f"Q3 ({q3_v:.2f} ku/ha)")

    ax.set_xlabel("Produktivitas Padi (ku/ha)")
    ax.set_ylabel("Frekuensi (Observasi Provinsi–Tahun)")
    ax.set_title("Distribusi Frekuensi Produktivitas Padi 34 Provinsi (2018–2024)", pad=12)
    ax.legend(loc="upper right", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_histogram_distribusi_produktivitas.png", bbox_inches="tight")
    plt.close(fig)
    print("[07/16] 07_histogram_distribusi_produktivitas.png tersimpan.")


def plot_08_boxplot_per_tahun(df_prov: pd.DataFrame) -> None:
    """Grafik 08: Sebaran dan Deteksi Outlier Produktivitas Padi per Tahun (Metode 1,5 x IQR)."""
    fig, ax = plt.subplots(figsize=(10, 5.4))
    sns.boxplot(
        data=df_prov, x="tahun", y="produktivitas_ku_ha",
        color="#DCE6F1", width=0.52, linewidth=1.1, showfliers=False, ax=ax
    )

    # Outlier Detection: pisahkan observasi dalam rentang IQR vs outlier per tahun
    status_list = []
    for _, grp in df_prov.groupby("tahun"):
        q1_y, q3_y = grp["produktivitas_ku_ha"].quantile([0.25, 0.75])
        iqr_y = q3_y - q1_y
        lo_y, hi_y = q1_y - 1.5 * iqr_y, q3_y + 1.5 * iqr_y
        is_out = (grp["produktivitas_ku_ha"] < lo_y) | (grp["produktivitas_ku_ha"] > hi_y)
        status_list.append(pd.Series(np.where(is_out, "Outlier", "Normal"), index=grp.index))

    df_box = df_prov.copy()
    df_box["status_iqr"] = pd.concat(status_list).sort_index()

    normal_pts = df_box[df_box["status_iqr"] == "Normal"]
    outlier_pts = df_box[df_box["status_iqr"] == "Outlier"]
    years_order = sorted(df_prov["tahun"].unique())
    x_map = {yr: idx for idx, yr in enumerate(years_order)}

    rng = np.random.default_rng(42)
    if not normal_pts.empty:
        xj = normal_pts["tahun"].map(x_map) + rng.uniform(-0.14, 0.14, size=len(normal_pts))
        ax.scatter(
            xj, normal_pts["produktivitas_ku_ha"],
            color="#4C72B0", alpha=0.55, s=26, zorder=3, label="Observasi Dalam Rentang IQR"
        )
    if not outlier_pts.empty:
        ax.scatter(
            outlier_pts["tahun"].map(x_map), outlier_pts["produktivitas_ku_ha"],
            color="#C44E52", marker="D", s=46, edgecolor="#5C1A1B", linewidth=0.7,
            zorder=4, label="Seluruh Outlier (1,5 × IQR)"
        )

    ax.set_xticks(range(len(years_order)))
    ax.set_xticklabels([str(y) for y in years_order])
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Produktivitas Padi (ku/ha)")
    ax.set_title("Sebaran dan Deteksi Seluruh Outlier Produktivitas Padi per Tahun (2018–2024)", pad=12)
    ax.legend(loc="lower right", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_boxplot_produktivitas_per_tahun.png", bbox_inches="tight")
    plt.close(fig)
    print("[08/16] 08_boxplot_produktivitas_per_tahun.png tersimpan.")


def plot_09_boxplot_per_provinsi(df_prov: pd.DataFrame) -> None:
    """Grafik 09: Sebaran dan Outlier Produktivitas Padi Seluruh 34 Provinsi (2018–2024)."""
    urutan_prov = (
        df_prov.groupby("provinsi")["produktivitas_ku_ha"]
        .median()
        .sort_values(ascending=False)
        .index
    )
    mean_v = df_prov["produktivitas_ku_ha"].mean()

    fig, ax = plt.subplots(figsize=(10.5, 11))
    sns.boxplot(
        data=df_prov, y="provinsi", x="produktivitas_ku_ha",
        order=urutan_prov, color="#DCE6F1", linewidth=0.9, width=0.62,
        flierprops=dict(marker="D", markerfacecolor="#C44E52", markeredgecolor="#5C1A1B", markersize=5),
        ax=ax
    )
    ax.axvline(
        mean_v, color="#666666", linestyle="--", linewidth=1.0,
        label=f"Rata-rata 34 Provinsi ({mean_v:.2f} ku/ha)"
    )
    ax.set_xlabel("Produktivitas Padi (ku/ha)")
    ax.set_ylabel("Provinsi")
    ax.set_title("Sebaran dan Outlier Produktivitas Padi pada Seluruh 34 Provinsi (2018–2024)", pad=12)
    ax.legend(loc="lower right", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_boxplot_produktivitas_per_provinsi.png", bbox_inches="tight")
    plt.close(fig)
    print("[09/16] 09_boxplot_produktivitas_per_provinsi.png tersimpan.")


def plot_10_boxplot_outlier_iklim(df_prov: pd.DataFrame) -> None:
    """Grafik 10: Sebaran dan Deteksi Outlier Variabel Iklim pada Skala Z-Score."""
    fitur_ringkas = [
        "curah_hujan_tahunan_mm", "curah_hujan_kemarau_mm", "jumlah_bulan_kering",
        "suhu_rata2_c", "suhu_maks_tahunan_c", "suhu_min_tahunan_c",
        "kelembapan_rata2_pct", "radiasi_matahari_rata2",
        "kelembapan_tanah_rata2", "kelembapan_tanah_min",
        "anomali_hujan_mm", "anomali_suhu_c", "anomali_kelembapan_tanah", "oni_rata2",
    ]
    # Standarisasi Z-Score untuk membandingkan sebaran & outlier antar-variabel berbeda satuan
    z_df = pd.DataFrame({
        LABEL_FITUR[c]: (df_prov[c] - df_prov[c].mean()) / df_prov[c].std(ddof=0)
        for c in fitur_ringkas
    })
    z_melt = z_df.melt(var_name="variabel", value_name="z_score")

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    sns.boxplot(
        data=z_melt, y="variabel", x="z_score",
        color="#DCE6F1", linewidth=0.95, width=0.58,
        flierprops=dict(marker="D", markerfacecolor="#C44E52", markeredgecolor="#5C1A1B", markersize=4.5),
        ax=ax
    )
    ax.axvline(0, color="#4D4D4D", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Nilai Terstandarisasi (Z-Score)")
    ax.set_ylabel("Variabel Iklim")
    ax.set_title("Sebaran dan Deteksi Seluruh Outlier Variabel Iklim (Terstandarisasi, 2018–2024)", pad=12)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_boxplot_outlier_variabel_iklim.png", bbox_inches="tight")
    plt.close(fig)
    print("[10/16] 10_boxplot_outlier_variabel_iklim.png tersimpan.")


# ==============================================================================
# 6. ANALISIS KORELASI, MULTIKOLINEARITAS & BIVARIAT (GRAFIK 11–16)
# ==============================================================================
def plot_11_matriks_korelasi(df_prov: pd.DataFrame) -> None:
    """Grafik 11: Matriks Korelasi Pearson untuk Deteksi Multikolinearitas Indikator Iklim."""
    kolom_matriks = [
        "produktivitas_ku_ha", "curah_hujan_tahunan_mm", "curah_hujan_kemarau_mm",
        "jumlah_bulan_kering", "jumlah_bulan_basah", "suhu_rata2_c",
        "suhu_maks_tahunan_c", "suhu_min_tahunan_c", "kelembapan_rata2_pct",
        "radiasi_matahari_rata2", "kelembapan_tanah_rata2", "kelembapan_tanah_min",
        "anomali_hujan_mm", "anomali_suhu_c", "anomali_kelembapan_tanah", "oni_rata2",
    ]
    corr = df_prov[kolom_matriks].corr(method="pearson")
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(12.5, 10))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, linewidths=0.5, square=True,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8, "label": "Koefisien Korelasi Pearson (r)"},
        ax=ax
    )
    ax.set_title("Matriks Korelasi Pearson antara Produktivitas Padi dan Indikator Iklim (2018–2024)", pad=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "11_matriks_korelasi_iklim_padi.png", bbox_inches="tight")
    plt.close(fig)
    print("[11/16] 11_matriks_korelasi_iklim_padi.png tersimpan.")


def plot_12_peringkat_korelasi(df_prov: pd.DataFrame) -> None:
    """Grafik 12: Peringkat Koefisien Korelasi Pearson 19 Variabel Iklim terhadap Target."""
    kor_target = df_prov[FITUR_IKLIM].corrwith(df_prov["produktivitas_ku_ha"]).sort_values()
    label_y = [LABEL_FITUR.get(c, c) for c in kor_target.index]
    warna_kor = ["#4C72B0" if v >= 0 else "#C44E52" for v in kor_target.values]

    fig, ax = plt.subplots(figsize=(10, 7.4))
    ax.barh(label_y, kor_target.values, color=warna_kor, edgecolor="#333333", linewidth=0.5, height=0.68)
    ax.axvline(0, color="#333333", linewidth=0.9)

    for idx, v in enumerate(kor_target.values):
        offset = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)

    batas = max(abs(kor_target.min()), abs(kor_target.max()), 0.35) + 0.12
    ax.set_xlim(-batas, batas)
    ax.set_xlabel("Koefisien Korelasi Pearson (r)")
    ax.set_ylabel("Variabel Iklim")
    ax.set_title("Koefisien Korelasi Pearson Variabel Iklim terhadap Produktivitas Padi (2018–2024)", pad=12)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "12_peringkat_korelasi_target.png", bbox_inches="tight")
    plt.close(fig)
    print("[12/16] 12_peringkat_korelasi_target.png tersimpan.")


def plot_13_to_16_scatter_iklim(df_prov: pd.DataFrame) -> None:
    """Grafik 13–16: Analisis Bivariat Variabel Iklim Utama terhadap Produktivitas berdasarkan Fase ENSO."""
    df_sc = df_prov.copy()
    # Kategorisasi fase ENSO tahunan berdasarkan ambang batas resmi NOAA (±0,5 °C)
    df_sc["fase_enso"] = np.where(
        df_sc["oni_rata2"] >= 0.5, "El Niño (ONI >= +0,5)",
        np.where(df_sc["oni_rata2"] <= -0.5, "La Niña (ONI <= -0,5)", "Netral (-0,5 < ONI < +0,5)"),
    )
    palet_enso = {
        "El Niño (ONI >= +0,5)": "#C44E52",
        "Netral (-0,5 < ONI < +0,5)": "#7F7F7F",
        "La Niña (ONI <= -0,5)": "#4C72B0",
    }
    urutan_enso = ["El Niño (ONI >= +0,5)", "Netral (-0,5 < ONI < +0,5)", "La Niña (ONI <= -0,5)"]

    daftar_scatter = [
        ("13_scatter_curah_hujan_vs_produktivitas.png", "curah_hujan_tahunan_mm", "Curah Hujan Tahunan (mm)"),
        ("14_scatter_suhu_vs_produktivitas.png", "suhu_rata2_c", "Suhu Rata-rata Tahunan (°C)"),
        ("15_scatter_kelembapan_tanah_vs_produktivitas.png", "kelembapan_tanah_rata2", "Kelembapan Tanah Zona Akar (GWETROOT)"),
        ("16_scatter_radiasi_matahari_vs_produktivitas.png", "radiasi_matahari_rata2", "Radiasi Matahari (MJ/m²/hari)"),
    ]

    for nomor, (nama_file, col, label_x) in enumerate(daftar_scatter, start=13):
        fig, ax = plt.subplots(figsize=(8.8, 5.4))
        sns.scatterplot(
            data=df_sc, x=col, y="produktivitas_ku_ha",
            hue="fase_enso", hue_order=urutan_enso, palette=palet_enso,
            alpha=0.78, s=48, edgecolor="#FFFFFF", linewidth=0.4, ax=ax
        )
        sns.regplot(
            data=df_sc, x=col, y="produktivitas_ku_ha",
            scatter=False, color="#222222",
            line_kws={"linestyle": "--", "linewidth": 1.4}, ax=ax
        )
        r_val = df_sc[col].corr(df_sc["produktivitas_ku_ha"], method="pearson")
        rho_val = df_sc[col].corr(df_sc["produktivitas_ku_ha"], method="spearman")

        ax.set_xlabel(label_x)
        ax.set_ylabel("Produktivitas Padi (ku/ha)")
        ax.set_title(
            f"Hubungan {label_x} terhadap Produktivitas Padi (r = {r_val:+.3f}; rho = {rho_val:+.3f})",
            pad=12
        )
        ax.legend(title="Fase ENSO Tahunan", loc="best", frameon=True)
        _rapikan_sumbu(ax)

        plt.tight_layout()
        fig.savefig(FIG_DIR / nama_file, bbox_inches="tight")
        plt.close(fig)
        print(f"[{nomor}/16] {nama_file} tersimpan.")


# ==============================================================================
# EKSEKUSI PIPELINE EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
if __name__ == "__main__":
    df_prov, df_bul = load_datasets()
    export_summary_tables(df_prov, df_bul)
    plot_01_tren_produksi_produktivitas(df_prov)
    plot_02_tren_indeks_oni(df_prov)
    plot_03_top10_produksi(df_prov)
    plot_04_produktivitas_seluruh_provinsi(df_prov)
    plot_05_pola_musiman_bulanan(df_bul)
    plot_06_deret_waktu_bulanan_oni(df_bul)
    plot_07_histogram_produktivitas(df_prov)
    plot_08_boxplot_per_tahun(df_prov)
    plot_09_boxplot_per_provinsi(df_prov)
    plot_10_boxplot_outlier_iklim(df_prov)
    plot_11_matriks_korelasi(df_prov)
    plot_12_peringkat_korelasi(df_prov)
    plot_13_to_16_scatter_iklim(df_prov)
    print("\nSeluruh 16 grafik formal terpisah dan 5 tabel ringkasan EDA selesai dibuat.")