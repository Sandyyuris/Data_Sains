"""
Tahap 1 — Data Collection & External Ingestion (CRISP-DM: Data Understanding / Preparation)

Skrip ini menarik data eksternal dari tiga sumber utama untuk periode 2018–2024:
1. Daftar koordinat administratif seluruh kabupaten & kota di Indonesia (GitHub wilayah-indonesia).
2. Data iklim agroklimatologi bulanan berbasis satelit (NASA POWER API).
3. Indeks anomali iklim global ENSO / Oceanic Nino Index (NOAA CPC).
"""

import calendar
import time
from pathlib import Path

import pandas as pd
import requests

# ==============================================================================
# KONFIGURASI DIREKTORI & HARMONISASI SPASIAL
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
INTERIM_DIR = BASE_DIR / "data" / "interim"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

# Standardisasi penamaan provinsi agar identik dengan data BPS serta
# re-agregasi 4 provinsi DOB Papua ke provinsi induk (panel 34 provinsi 2018–2024)
NORMALISASI_PROVINSI = {
    "KEPULAUAN BANGKA BELITUNG": "KEP. BANGKA BELITUNG",
    "KEPULAUAN RIAU": "KEP. RIAU",
    "DAERAH ISTIMEWA YOGYAKARTA": "DI YOGYAKARTA",
    "D.I. YOGYAKARTA": "DI YOGYAKARTA",
    "D.K.I. JAKARTA": "DKI JAKARTA",
    "PAPUA SELATAN": "PAPUA",
    "PAPUA TENGAH": "PAPUA",
    "PAPUA PEGUNUNGAN": "PAPUA",
    "PAPUA BARAT DAYA": "PAPUA BARAT",
}


# ==============================================================================
# 1. DATA COLLECTION: KOORDINAT SPASIAL KABUPATEN & KOTA
# ==============================================================================
def fetch_all_wilayah_coordinates() -> Path:
    """Mengunduh, membersihkan, dan memvalidasi koordinat kabupaten/kota di 34 provinsi."""
    url_prov = "https://raw.githubusercontent.com/yusufsyaifudin/wilayah-indonesia/master/data/list_of_area/provinces.json"
    url_kab = "https://raw.githubusercontent.com/yusufsyaifudin/wilayah-indonesia/master/data/list_of_area/regencies.json"

    print("[1/3] Menarik data koordinat seluruh kabupaten & kota di Indonesia...")
    res_prov = requests.get(url_prov, timeout=30)
    res_prov.raise_for_status()
    map_id_prov = {
        str(p["id"]): NORMALISASI_PROVINSI.get(p["name"].strip().upper(), p["name"].strip().upper())
        for p in res_prov.json()
    }

    res_kab = requests.get(url_kab, timeout=30)
    res_kab.raise_for_status()

    rows = []
    for k in res_kab.json():
        nama_prov = map_id_prov.get(str(k["province_id"]))
        if not nama_prov:
            continue
        rows.append({
            "kode_wilayah": k["id"],
            "provinsi": nama_prov,
            "kabupaten_kota": k["name"].strip().upper(),
            "latitude": pd.to_numeric(k.get("latitude"), errors="coerce"),
            "longitude": pd.to_numeric(k.get("longitude"), errors="coerce"),
        })

    # Data Cleaning: hapus missing coordinates, filter outlier di luar batas geografis Indonesia, & deduplikasi
    df_koord = pd.DataFrame(rows).dropna(subset=["latitude", "longitude"])
    df_koord = df_koord[
        (df_koord["latitude"].between(-11.5, 6.5))
        & (df_koord["longitude"].between(94.5, 141.5))
    ].drop_duplicates(subset=["provinsi", "kabupaten_kota"]).reset_index(drop=True)

    # Data Quality Check: pastikan cakupan titik wilayah memadai untuk spatial averaging
    assert len(df_koord) > 450, f"Jumlah koordinat tidak normal: {len(df_koord)} baris."

    path_all = INTERIM_DIR / "koordinat_semua_kab_kota.csv"
    df_koord.to_csv(path_all, index=False)

    print(f"    -> Tersimpan {len(df_koord)} titik (seluruh kabupaten & kota) di {df_koord['provinsi'].nunique()} provinsi.")
    return path_all


# ==============================================================================
# 2. DATA COLLECTION & INITIAL CLEANING: IKLIM AGROKLIMATOLOGI (NASA POWER)
# ==============================================================================
def _fetch_nasa_point(lat: float, lon: float, start_year: int = 2018, end_year: int = 2024, max_retry: int = 3):
    """Menarik 7 parameter iklim bulanan komunitas Agroclimatology (AG) untuk satu koordinat."""
    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        "parameters": "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M,ALLSKY_SFC_SW_DWN,GWETROOT",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start_year,
        "end": end_year,
        "format": "JSON",
    }
    for attempt in range(max_retry):
        try:
            res = requests.get(url, params=params, timeout=45)
            res.raise_for_status()
            data = res.json()["properties"]["parameter"]
            df = pd.DataFrame(data).reset_index().rename(columns={"index": "YYYYMM"})

            # Data Cleaning: buang baris rekap tahunan (bulan ke-13) & ubah kode error (-999.0) menjadi NA
            df = df[~df["YYYYMM"].str.endswith("13")].copy()
            return df.replace(-999.0, pd.NA)
        except Exception as err:
            print(f"    Gagal (percobaan {attempt + 1}/{max_retry}): {err}")
            time.sleep(3)
    return None


def fetch_nasa_power_all(koord_path: Path) -> Path:
    """Menarik data iklim bulanan seluruh wilayah dengan mekanisme checkpoint & konversi satuan hujan."""
    print("[2/3] Menarik data iklim bulanan NASA POWER (2018-2024)...")
    df_koord = pd.read_csv(koord_path)
    df_koord["provinsi"] = df_koord["provinsi"].str.strip().str.upper()

    checkpoint_path = INTERIM_DIR / "checkpoint_nasa_kabupaten.csv"
    if checkpoint_path.exists():
        df_sudah = pd.read_csv(checkpoint_path)
        sudah_ada = set(zip(df_sudah["provinsi"], df_sudah["kabupaten_kota"]))
        print(f"    -> Melanjutkan dari checkpoint: {len(sudah_ada)} wilayah sudah tersimpan.")
    else:
        sudah_ada = set()

    total = len(df_koord)
    sisa = total - len(sudah_ada)
    print(f"    -> Sisa wilayah yang akan ditarik: {max(sisa, 0)} titik.")

    for idx, row in df_koord.iterrows():
        kunci = (row["provinsi"], row["kabupaten_kota"])
        if kunci in sudah_ada:
            continue

        print(f"    [{len(sudah_ada) + 1}/{total}] Memproses: {row['kabupaten_kota']} ({row['provinsi']})...")

        df_titik = _fetch_nasa_point(row["latitude"], row["longitude"])
        if df_titik is not None:
            df_titik["provinsi"] = row["provinsi"]
            df_titik["kabupaten_kota"] = row["kabupaten_kota"]
            df_titik["tahun"] = df_titik["YYYYMM"].str[:4].astype(int)
            df_titik["bulan"] = df_titik["YYYYMM"].str[4:6].astype(int)

            # Unit Transformation: konversi rata-rata hujan harian (mm/hari) ke akumulasi bulanan (mm/bulan)
            df_titik["hari"] = df_titik.apply(
                lambda r: calendar.monthrange(r["tahun"], r["bulan"])[1], axis=1
            )
            df_titik["hujan_bulanan_mm"] = pd.to_numeric(df_titik["PRECTOTCORR"]) * df_titik["hari"]

            tulis_header = not checkpoint_path.exists()
            df_titik.to_csv(checkpoint_path, mode="a", header=tulis_header, index=False)
            sudah_ada.add(kunci)

        time.sleep(0.35)

    print(f"    -> Selesai! Total tersimpan: {len(sudah_ada)}/{total} kabupaten/kota.")
    return checkpoint_path


# ==============================================================================
# 3. DATA COLLECTION: INDEKS ANOMALI IKLIM GLOBAL (NOAA ONI)
# ==============================================================================
def fetch_noaa_oni(start_year: int = 2018, end_year: int = 2024) -> Path:
    """Mengunduh dan menyaring indeks ENSO (Oceanic Nino Index) periode 2018–2024 dari NOAA CPC."""
    print("[3/3] Menarik indeks anomali iklim global NOAA ONI...")
    url_oni = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
    df_oni = pd.read_csv(url_oni, sep=r"\s+")
    df_oni = df_oni[(df_oni["YR"] >= start_year) & (df_oni["YR"] <= end_year)].copy()

    oni_path = INTERIM_DIR / "noaa_oni_bulanan_2018_2024.csv"
    df_oni.to_csv(oni_path, index=False)
    print(f"    -> Tersimpan {len(df_oni)} baris data ONI di {oni_path.name}.")
    return oni_path


# ==============================================================================
# EKSEKUSI PIPELINE PENARIKAN DATA EKSTERNAL
# ==============================================================================
if __name__ == "__main__":
    koord_csv = fetch_all_wilayah_coordinates()
    fetch_nasa_power_all(koord_csv)
    fetch_noaa_oni()
    print("\nSeluruh data eksternal berhasil disimpan di folder data/interim/.")