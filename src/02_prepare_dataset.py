"""
Tahap 2 — Data Cleaning, Feature Engineering & Integration (CRISP-DM: Data Preparation)

Skrip ini memproses data mentah menjadi dua dataset siap analisis:
1. Dataset Utama Pemodelan (238 x 24): panel tahunan 34 provinsi (2018–2024) hasil integrasi
   BPS (target produktivitas padi), NASA POWER (iklim lokal + anomali), dan NOAA ONI (ENSO).
2. Dataset Pendukung EDA & Dashboard (84 x 9): deret waktu bulanan nasional (2018–2024)
   yang dipisahkan untuk mencegah data leakage pada pemodelan tingkat provinsi.
"""

import re
from pathlib import Path
from typing import Optional

import pandas as pd

# ==============================================================================
# KONFIGURASI DIREKTORI & PEMETAAN REFERENSI
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_BPS_DIR = BASE_DIR / "data" / "raw" / "bps"
RAW_BULANAN_DIR = BASE_DIR / "data" / "raw" / "bps_bulanan"
INTERIM_DIR = BASE_DIR / "data" / "interim"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INTERIM_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Pemetaan re-agregasi 4 provinsi DOB Papua (mulai terisi di BPS 2023–2024) ke provinsi induk
MAP_DOB_PAPUA = {
    "PAPUA SELATAN": "PAPUA",
    "PAPUA TENGAH": "PAPUA",
    "PAPUA PEGUNUNGAN": "PAPUA",
    "PAPUA BARAT DAYA": "PAPUA BARAT",
}

MAP_BULAN = {
    "JANUARI": 1,
    "FEBRUARI": 2,
    "MARET": 3,
    "APRIL": 4,
    "MEI": 5,
    "JUNI": 6,
    "JULI": 7,
    "AGUSTUS": 8,
    "SEPTEMBER": 9,
    "OKTOBER": 10,
    "NOVEMBER": 11,
    "DESEMBER": 12,
}

# Pemetaan periode rata-rata bergerak 3-bulanan NOAA ONI ke bulan tengah (DJF -> Jan, dst.)
MAP_SEAS_ONI = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}


# ==============================================================================
# FUNGSI UTILITAS PARSING METADATA CSV BPS
# ==============================================================================
def _extract_year(filepath: Path, max_header_lines: int = 5) -> int:
    """Mengekstrak tahun 4 digit dari nama file atau baris header CSV BPS."""
    match_name = re.search(r"(20\d{2})", filepath.name)
    if match_name:
        return int(match_name.group(1))

    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        for _ in range(max_header_lines):
            line = f.readline()
            match_line = re.search(r"(20\d{2})", line)
            if match_line:
                return int(match_line.group(1))

    raise ValueError(f"Tahun (20xx) tidak ditemukan di nama maupun header file: {filepath.name}")


def _find_monthly_header_row(filepath: Path) -> int:
    """Mendeteksi indeks baris header yang memuat nama bulan pada CSV BPS bulanan."""
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        for idx, line in enumerate(f):
            upper_line = line.upper()
            if "JANUARI" in upper_line and "FEBRUARI" in upper_line:
                return idx
    return 3


# ==============================================================================
# 1. DATA CLEANING & HARMONISASI SPASIAL: PRODUKSI PADI BPS (34 PROVINSI)
# ==============================================================================
def clean_bps_data() -> pd.DataFrame:
    """Membersihkan 7 file CSV BPS tahunan (2018–2024) dan menyelaraskan panel ke 34 provinsi."""
    daftar_file = sorted(RAW_BPS_DIR.glob("*.csv"))
    if not daftar_file:
        raise FileNotFoundError(f"Folder '{RAW_BPS_DIR}' masih kosong! Masukkan 7 file CSV BPS provinsi.")

    kumpulan_df = []
    tahun_terbaca = set()

    for path in daftar_file:
        tahun = _extract_year(path)
        if tahun in tahun_terbaca:
            raise ValueError(f"Duplikasi file BPS tahunan untuk tahun {tahun}: {path.name}")
        tahun_terbaca.add(tahun)

        df = pd.read_csv(
            path,
            skiprows=4,
            encoding="utf-8-sig",
            names=["provinsi", "luas_panen_ha", "produktivitas_ku_ha", "produksi_ton"],
        )

        # Data Cleaning: standardisasi teks, hapus baris agregat INDONESIA & baris kosong, serta konversi numerik
        df["provinsi"] = df["provinsi"].astype(str).str.strip().str.upper()
        df = df[~df["provinsi"].isin(["INDONESIA", "", "NAN"])].copy()

        for col in ["luas_panen_ha", "produktivitas_ku_ha", "produksi_ton"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["tahun"] = tahun
        kumpulan_df.append(df)

    df_raw = pd.concat(kumpulan_df, ignore_index=True)

    # Spatial Harmonization: gabungkan 4 DOB Papua ke provinsi induk lalu hitung ulang produktivitas tertimbang
    df_raw["provinsi"] = df_raw["provinsi"].replace(MAP_DOB_PAPUA)
    df_bps = (
        df_raw.groupby(["tahun", "provinsi"], as_index=False)[["luas_panen_ha", "produksi_ton"]]
        .sum(min_count=1)
    )
    df_bps["produktivitas_ku_ha"] = (df_bps["produksi_ton"] / df_bps["luas_panen_ha"]) * 10
    df_bps = (
        df_bps.dropna(subset=["produksi_ton"])
        .sort_values(["tahun", "provinsi"])
        .reset_index(drop=True)
    )

    # Data Quality Check: pastikan panel seimbang (34 provinsi x 7 tahun) dan 0 missing values
    expected_rows = 34 * len(tahun_terbaca)
    assert len(df_bps) == expected_rows, f"Baris BPS ({len(df_bps)}) tidak sesuai ekspektasi ({expected_rows})!"
    assert df_bps.isna().sum().sum() == 0, "Masih ada missing value di data BPS tahunan!"

    df_bps.to_csv(INTERIM_DIR / "bps_padi_34prov_2018_2024.csv", index=False)
    print(f"[1/4] Data BPS bersih: {df_bps.shape[0]} baris, {df_bps['provinsi'].nunique()} provinsi.")
    return df_bps


# ==============================================================================
# 2. SPATIAL AVERAGING & FEATURE ENGINEERING: IKLIM LOKAL (NASA POWER)
# ==============================================================================
def aggregate_nasa_climate() -> pd.DataFrame:
    """Melakukan spatial averaging kabupaten/kota ke provinsi, agregasi tahunan, dan fitur anomali lokal."""
    nasa_path = INTERIM_DIR / "checkpoint_nasa_kabupaten.csv"
    if not nasa_path.exists():
        raise FileNotFoundError("File NASA tidak ditemukan. Jalankan 'python src/01_fetch_external.py' terlebih dahulu.")

    # Deduplikasi & konversi tipe numerik pada data mentah hasil checkpoint
    df_kab = pd.read_csv(nasa_path)
    df_kab = df_kab.drop_duplicates(
        subset=["provinsi", "kabupaten_kota", "tahun", "bulan"]
    ).copy()

    kolom_iklim = [
        "hujan_bulanan_mm",
        "T2M",
        "T2M_MAX",
        "T2M_MIN",
        "RH2M",
        "ALLSKY_SFC_SW_DWN",
        "GWETROOT",
    ]
    for col in kolom_iklim:
        df_kab[col] = pd.to_numeric(df_kab[col], errors="coerce")

    # Spatial Averaging: rata-ratakan seluruh titik kabupaten/kota ke level bulanan 34 provinsi
    df_bulanan = (
        df_kab.groupby(["tahun", "bulan", "provinsi"], as_index=False)[kolom_iklim]
        .mean()
    )
    df_bulanan.to_csv(INTERIM_DIR / "nasa_iklim_bulanan_34prov.csv", index=False)

    # Temporal Aggregation: ringkas data bulanan menjadi fitur iklim tahunan & indikator ekstrem
    df_tahunan = (
        df_bulanan.groupby(["tahun", "provinsi"], as_index=False)
        .agg(
            curah_hujan_tahunan_mm=("hujan_bulanan_mm", "sum"),
            jumlah_bulan_kering=("hujan_bulanan_mm", lambda s: (s < 100).sum()),
            jumlah_bulan_basah=("hujan_bulanan_mm", lambda s: (s > 200).sum()),
            suhu_rata2_c=("T2M", "mean"),
            suhu_maks_tahunan_c=("T2M_MAX", "max"),
            suhu_min_tahunan_c=("T2M_MIN", "min"),
            kelembapan_rata2_pct=("RH2M", "mean"),
            radiasi_matahari_rata2=("ALLSKY_SFC_SW_DWN", "mean"),
            kelembapan_tanah_rata2=("GWETROOT", "mean"),
            kelembapan_tanah_min=("GWETROOT", "min"),
        )
    )

    # Feature Engineering (Musiman): akumulasi curah hujan puncak musim kemarau (Juni–September)
    df_kemarau = (
        df_bulanan[df_bulanan["bulan"].isin([6, 7, 8, 9])]
        .groupby(["tahun", "provinsi"], as_index=False)["hujan_bulanan_mm"]
        .sum()
        .rename(columns={"hujan_bulanan_mm": "curah_hujan_kemarau_mm"})
    )
    df_tahunan = df_tahunan.merge(df_kemarau, on=["tahun", "provinsi"], how="left")

    # Feature Engineering (Anomali Lokal): penyimpangan tahunan terhadap rata-rata 7 tahun tiap provinsi
    for col, nama_anom in [
        ("curah_hujan_tahunan_mm", "anomali_hujan_mm"),
        ("suhu_rata2_c", "anomali_suhu_c"),
        ("kelembapan_tanah_rata2", "anomali_kelembapan_tanah"),
    ]:
        rata_prov = df_tahunan.groupby("provinsi")[col].transform("mean")
        df_tahunan[nama_anom] = df_tahunan[col] - rata_prov

    df_tahunan.to_csv(INTERIM_DIR / "nasa_iklim_tahunan_34prov.csv", index=False)
    print(f"[2/4] Agregasi iklim NASA selesai: {df_tahunan.shape}.")
    return df_tahunan


# ==============================================================================
# 3. TEMPORAL AGGREGATION: INDEKS ANOMALI IKLIM GLOBAL (NOAA ONI)
# ==============================================================================
def aggregate_noaa_oni() -> pd.DataFrame:
    """Mengagregasi indeks ENSO (ONI) bulanan menjadi indikator tahunan & durasi El Nino / La Nina."""
    oni_path = INTERIM_DIR / "noaa_oni_bulanan_2018_2024.csv"
    if not oni_path.exists():
        raise FileNotFoundError("File ONI tidak ditemukan. Jalankan 'python src/01_fetch_external.py' terlebih dahulu.")

    df_oni = pd.read_csv(oni_path)
    df_oni_tahunan = (
        df_oni.groupby("YR", as_index=False)
        .agg(
            oni_rata2=("ANOM", "mean"),
            oni_maks=("ANOM", "max"),
            oni_min=("ANOM", "min"),
            bulan_el_nino=("ANOM", lambda s: (s >= 0.5).sum()),
            bulan_la_nina=("ANOM", lambda s: (s <= -0.5).sum()),
        )
        .rename(columns={"YR": "tahun"})
    )
    print(f"[3/4] Agregasi NOAA ONI selesai: {df_oni_tahunan.shape}.")
    return df_oni_tahunan


# ==============================================================================
# 4. DATA INTEGRATION: DATASET UTAMA PEMODELAN (PANEL 34 PROVINSI)
# ==============================================================================
def build_final_dataset() -> Path:
    """Menggabungkan data BPS, NASA POWER, dan NOAA ONI menjadi dataset utama pemodelan (238 x 24)."""
    df_bps = clean_bps_data()
    df_iklim = aggregate_nasa_climate()
    df_oni = aggregate_noaa_oni()

    # Data Integration: left join berbasis kunci spasial-temporal (tahun, provinsi) dan temporal (tahun)
    df_final = (
        df_bps.merge(df_iklim, on=["tahun", "provinsi"], how="left")
        .merge(df_oni, on="tahun", how="left")
    )

    # Data Quality Check: verifikasi dimensi akhir dan kelengkapan nilai
    total_missing = int(df_final.isna().sum().sum())
    assert df_final.shape == (238, 24), f"Dimensi tidak sesuai harapan: {df_final.shape}"
    assert total_missing == 0, f"Masih terdapat {total_missing} nilai kosong!"

    output_path = PROCESSED_DIR / "dataset_final_padi_iklim_2018_2024.csv"
    df_final.to_csv(output_path, index=False)
    print(f"[4/4] Sukses! Dataset utama pemodelan tersimpan di: {output_path}")
    print(f"      Dimensi: {df_final.shape} | Missing values: {total_missing}")
    return output_path


# ==============================================================================
# 5. DATA PREPARATION PENDUKUNG: DERET WAKTU BULANAN NASIONAL (KHUSUS EDA)
# ==============================================================================
def build_monthly_national_dataset() -> Optional[Path]:
    """Mengolah produksi padi bulanan nasional (2018–2024) + iklim & ONI bulanan untuk EDA & Dashboard."""
    if not RAW_BULANAN_DIR.exists():
        print(f"[Info] Folder '{RAW_BULANAN_DIR}' belum ada, pembuatan dataset bulanan dilewati.")
        return None

    daftar_file = sorted(RAW_BULANAN_DIR.glob("*.csv"))
    if not daftar_file:
        print(f"[Info] Folder '{RAW_BULANAN_DIR}' masih kosong, pembuatan dataset bulanan dilewati.")
        return None

    kumpulan = []
    tahun_terbaca = set()

    for path in daftar_file:
        tahun = _extract_year(path)
        if tahun in tahun_terbaca:
            raise ValueError(f"Duplikasi file BPS bulanan untuk tahun {tahun}: {path.name}")
        tahun_terbaca.add(tahun)

        skip = _find_monthly_header_row(path)
        df = pd.read_csv(path, skiprows=skip, encoding="utf-8-sig")

        kolom_komoditas = df.columns[0]
        df[kolom_komoditas] = df[kolom_komoditas].astype(str).str.strip().str.upper()

        # Data Filtering & Reshaping (Wide-to-Long): pilih komoditas PADI dan 12 kolom bulan saja
        df_padi = df[df[kolom_komoditas] == "PADI"].copy()
        assert len(df_padi) == 1, f"Baris 'PADI' tidak ditemukan atau ganda pada {path.name}"

        kolom_bulan = [c for c in df.columns if c.strip().upper() in MAP_BULAN]
        assert len(kolom_bulan) == 12, f"Jumlah kolom bulan tidak 12 pada {path.name}: {kolom_bulan}"

        melted = df_padi.melt(
            id_vars=[kolom_komoditas],
            value_vars=kolom_bulan,
            var_name="nama_bulan",
            value_name="produksi_nasional_ton",
        )
        melted["tahun"] = tahun
        melted["nama_bulan"] = melted["nama_bulan"].str.strip()
        melted["bulan"] = melted["nama_bulan"].str.upper().map(MAP_BULAN)
        melted["produksi_nasional_ton"] = pd.to_numeric(
            melted["produksi_nasional_ton"], errors="coerce"
        )
        kumpulan.append(melted[["tahun", "bulan", "nama_bulan", "produksi_nasional_ton"]])

    df_padi_bul = (
        pd.concat(kumpulan, ignore_index=True)
        .sort_values(["tahun", "bulan"])
        .reset_index(drop=True)
    )

    # Data Integration: gabungkan dengan rata-rata iklim bulanan nasional (NASA) & ONI bulanan (NOAA)
    df_nasa_bul = pd.read_csv(INTERIM_DIR / "nasa_iklim_bulanan_34prov.csv")
    df_nasa_nas = (
        df_nasa_bul.groupby(["tahun", "bulan"], as_index=False)
        .agg(
            hujan_nasional_mm=("hujan_bulanan_mm", "mean"),
            suhu_nasional_c=("T2M", "mean"),
            kelembapan_tanah_nasional=("GWETROOT", "mean"),
        )
    )

    df_oni_bul = pd.read_csv(INTERIM_DIR / "noaa_oni_bulanan_2018_2024.csv")
    df_oni_bul["bulan"] = df_oni_bul["SEAS"].str.strip().str.upper().map(MAP_SEAS_ONI)
    df_oni_bul = (
        df_oni_bul.rename(columns={"YR": "tahun", "ANOM": "oni_bulanan"})[
            ["tahun", "bulan", "oni_bulanan"]
        ]
        .drop_duplicates(subset=["tahun", "bulan"])
    )

    df_bulanan_final = (
        df_padi_bul.merge(df_nasa_nas, on=["tahun", "bulan"], how="left")
        .merge(df_oni_bul, on=["tahun", "bulan"], how="left")
    )
    df_bulanan_final["tanggal"] = pd.to_datetime(
        dict(year=df_bulanan_final["tahun"], month=df_bulanan_final["bulan"], day=1)
    )

    # Data Quality Check: pastikan tepat 84 baris (7 tahun x 12 bulan) dan 0 missing values
    total_missing = int(df_bulanan_final.isna().sum().sum())
    assert len(df_bulanan_final) == 12 * len(tahun_terbaca), "Jumlah baris bulanan tidak sesuai!"
    assert total_missing == 0, f"Masih ada {total_missing} missing value di dataset bulanan!"

    out_path = PROCESSED_DIR / "dataset_bulanan_nasional_2018_2024.csv"
    df_bulanan_final.to_csv(out_path, index=False)
    print(f"[Extra] Sukses! Dataset bulanan nasional tersimpan di: {out_path}")
    print(f"        Dimensi: {df_bulanan_final.shape} | Missing values: {total_missing}")
    return out_path


# ==============================================================================
# 6. DATA QUALITY VALIDATION: UJI KONSISTENSI SILANG ANTAR-DATASET
# ==============================================================================
def validate_cross_datasets() -> None:
    """Memvalidasi konsistensi total produksi tahunan (34 provinsi) terhadap akumulasi 12 bulan nasional."""
    path_tahunan = PROCESSED_DIR / "dataset_final_padi_iklim_2018_2024.csv"
    path_bulanan = PROCESSED_DIR / "dataset_bulanan_nasional_2018_2024.csv"
    if not (path_tahunan.exists() and path_bulanan.exists()):
        return

    df_t = pd.read_csv(path_tahunan)
    df_b = pd.read_csv(path_bulanan)

    cek = (
        df_t.groupby("tahun", as_index=False)["produksi_ton"].sum()
        .merge(
            df_b.groupby("tahun", as_index=False)["produksi_nasional_ton"].sum(),
            on="tahun",
        )
    )
    cek["selisih_pct"] = (
        (cek["produksi_ton"] - cek["produksi_nasional_ton"]).abs()
        / cek["produksi_ton"]
        * 100
    )

    print("\n[Validasi Silang Tahunan 34 Prov vs Total 12 Bulan Nasional]")
    print(cek.to_string(index=False))
    assert (cek["selisih_pct"] < 0.01).all(), "Ditemukan selisih > 0.01% antara data tahunan dan bulanan!"
    print("[OK] Seluruh 7 tahun (2018-2024) cocok dengan selisih pembulatan < 0,01%.")


# ==============================================================================
# EKSEKUSI PIPELINE PERSIAPAN DATASET
# ==============================================================================
if __name__ == "__main__":
    build_final_dataset()
    build_monthly_national_dataset()
    validate_cross_datasets()