"""
Tahap 4 — Modeling, Validation, Evaluation & Interpretation (CRISP-DM: Modeling & Evaluation)

Skrip ini melatih, menyetel, mengevaluasi, dan mengekspor 3 algoritma regresi
(Ridge Regression, Random Forest, dan XGBoost) untuk memprediksi produktivitas padi (ku/ha):
1. Seleksi fitur bebas data leakage & preprocessing terintegrasi dalam sklearn Pipeline.
2. Pembagian data kronologis Out-of-Time (Latih 2018–2023 vs Uji 2024) + Leave-One-Year-Out CV.
3. Evaluasi komparatif (RMSE, MAE, MAPE, R²), analisis residual, dan Permutation Feature Importance.
4. Penyimpanan artefak model (versi evaluasi & refit penuh 2018–2024) serta 6 grafik formal (17–22).
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# ==============================================================================
# KONFIGURASI DIREKTORI, VISUALISASI & SELEKSI FITUR (ANTI-DATA LEAKAGE)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "outputs" / "figures"
METRIC_DIR = BASE_DIR / "outputs" / "metrics"

for folder in [MODELS_DIR, FIG_DIR, METRIC_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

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

# Feature Selection & Data Leakage Prevention:
# Kolom 'luas_panen_ha', 'produksi_ton', dan 'tahun' sengaja dikeluarkan dari matriks fitur (X)
# agar bebas kebocoran rumus identitas dan model murni mempelajari faktor wilayah serta iklim.
TARGET = "produktivitas_ku_ha"
FITUR_KATEGORIK = ["provinsi"]
FITUR_NUMERIK = [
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
SEMUA_FITUR = FITUR_KATEGORIK + FITUR_NUMERIK

LABEL_FITUR = {
    "provinsi": "Provinsi (Karakteristik Wilayah)",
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
# 1. DATA LOADING & UTILITAS METRIK
# ==============================================================================
def _rapikan_sumbu(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _make_ohe() -> OneHotEncoder:
    """Inisialisasi OneHotEncoder yang kompatibel lintas versi scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_data() -> pd.DataFrame:
    """Memuat dataset utama panel 34 provinsi (2018–2024)."""
    path = PROCESSED_DIR / "dataset_final_padi_iklim_2018_2024.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di {path}. Jalankan 02_prepare_dataset.py terlebih dahulu.")
    return pd.read_csv(path)


# ==============================================================================
# 2. PREPROCESSING PIPELINE & RUANG HYPERPARAMETER (3 ALGORITMA REGRESI)
# ==============================================================================
def build_model_configs() -> dict:
    """Mendefinisikan pipeline preprocessing (anti-leakage) dan grid hyperparameter 3 algoritma."""
    # Preprocessing Model Linear: StandardScaler (fitur iklim) + OneHotEncoder (fixed effect provinsi)
    prep_scaled = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FITUR_NUMERIK),
            ("cat", _make_ohe(), FITUR_KATEGORIK),
        ]
    )

    # Preprocessing Model Berbasis Pohon: passthrough (invarian skala) + OneHotEncoder (provinsi)
    prep_tree = ColumnTransformer(
        transformers=[
            ("num", "passthrough", FITUR_NUMERIK),
            ("cat", _make_ohe(), FITUR_KATEGORIK),
        ]
    )

    return {
        # Model 1: Linear dengan Regularisasi L2 (menangani multikolinearitas fitur iklim)
        "Ridge Regression": (
            Pipeline([("prep", prep_scaled), ("model", Ridge())]),
            {
                "model__alpha": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0],
            },
        ),
        # Model 2: Ensemble Bagging berbasis pohon keputusan
        "Random Forest": (
            Pipeline([
                ("prep", prep_tree),
                ("model", RandomForestRegressor(random_state=42, n_jobs=-1)),
            ]),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 10, 18],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [0.6, 1.0],
            },
        ),
        # Model 3: Ensemble Gradient Boosting berbasis pohon keputusan
        "XGBoost": (
            Pipeline([
                ("prep", prep_tree),
                ("model", XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                    verbosity=0,
                )),
            ]),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.03, 0.08],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
                "model__reg_lambda": [1.0, 5.0],
            },
        ),
    }


# ==============================================================================
# 3. PEMBAGIAN DATA, VALIDASI SILANG (LOYO-CV), TUNING & EVALUASI UJI 2024
# ==============================================================================
def train_and_evaluate(df: pd.DataFrame):
    """Melatih 3 algoritma pada 2018–2023 (LOYO-CV) dan mengevaluasi pada tahun uji 2024."""
    # Data Splitting (Out-of-Time Hold-Out): latih 2018–2023 (204 baris) vs uji 2024 (34 baris)
    train_df = df[df["tahun"] <= 2023].copy().reset_index(drop=True)
    test_df = df[df["tahun"] == 2024].copy().reset_index(drop=True)

    X_train = train_df[SEMUA_FITUR]
    y_train = train_df[TARGET]
    groups_train = train_df["tahun"]

    X_test = test_df[SEMUA_FITUR]
    y_test = test_df[TARGET]

    # Cross-Validation: Leave-One-Year-Out CV (GroupKFold 6-fold berbasis tahun untuk mencegah temporal leakage)
    cv = GroupKFold(n_splits=train_df["tahun"].nunique())
    configs = build_model_configs()

    hasil_ringkasan = []
    fitted_models = {}
    df_pred_2024 = test_df[["tahun", "provinsi", "luas_panen_ha", "produksi_ton", TARGET]].copy()
    df_pred_2024 = df_pred_2024.rename(columns={TARGET: "aktual_ku_ha"})

    print(f"Data Latih (2018–2023): {len(train_df)} baris | Data Uji (2024): {len(test_df)} baris")
    print("Memulai tuning hyperparameter (Leave-One-Year-Out CV) dan evaluasi uji 2024...\n")

    for nama_model, (pipeline, param_grid) in configs.items():
        print(f"-> Melatih & menyetel: {nama_model}...")

        # Hyperparameter Tuning: GridSearchCV meminimalkan RMSE pada skema LOYO-CV
        gs = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train, groups=groups_train)
        best_est = gs.best_estimator_

        # Validasi Kestabilan Cross-Validation (2018–2023): RMSE, MAE, dan R² lintas fold tahun
        cv_out = cross_validate(
            best_est,
            X_train,
            y_train,
            cv=cv,
            groups=groups_train,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )

        # Evaluasi Generalisasi pada Data Uji Out-of-Time (2024): RMSE, MAE, MAPE, dan R²
        y_pred_test = best_est.predict(X_test)
        rmse_test = _rmse(y_test, y_pred_test)
        mae_test = float(mean_absolute_error(y_test, y_pred_test))
        mape_test = float(mean_absolute_percentage_error(y_test, y_pred_test) * 100)
        r2_test = float(r2_score(y_test, y_pred_test))

        slug = nama_model.lower().replace(" ", "_")
        df_pred_2024[f"pred_{slug}"] = np.round(y_pred_test, 4)
        df_pred_2024[f"error_{slug}"] = np.round(y_pred_test - y_test.values, 4)

        hasil_ringkasan.append({
            "model": nama_model,
            "cv_rmse_2018_2023": round(float(-cv_out["test_rmse"].mean()), 4),
            "cv_rmse_std": round(float(cv_out["test_rmse"].std()), 4),
            "cv_mae_2018_2023": round(float(-cv_out["test_mae"].mean()), 4),
            "cv_r2_2018_2023": round(float(cv_out["test_r2"].mean()), 4),
            "test_rmse_2024": round(rmse_test, 4),
            "test_mae_2024": round(mae_test, 4),
            "test_mape_2024_pct": round(mape_test, 4),
            "test_r2_2024": round(r2_test, 4),
            "best_params": json.dumps(gs.best_params_),
        })
        fitted_models[nama_model] = {
            "estimator": best_est,
            "y_pred_test": y_pred_test,
            "best_params": gs.best_params_,
        }

    # Seleksi Model Terbaik berdasarkan nilai RMSE terendah pada data uji 2024
    df_eval = pd.DataFrame(hasil_ringkasan).sort_values("test_rmse_2024").reset_index(drop=True)
    df_eval.to_csv(METRIC_DIR / "model_komparasi_evaluasi.csv", index=False)
    df_pred_2024.to_csv(METRIC_DIR / "model_prediksi_uji_2024.csv", index=False)

    print("\n=== Ringkasan Komparasi 3 Algoritma Regresi ===")
    kolom_tampil = [
        "model", "cv_rmse_2018_2023", "cv_r2_2018_2023",
        "test_rmse_2024", "test_mae_2024", "test_mape_2024_pct", "test_r2_2024",
    ]
    print(df_eval[kolom_tampil].to_string(index=False))

    return df_eval, df_pred_2024, fitted_models, train_df, test_df


# ==============================================================================
# 4. INTERPRETABILITAS MODEL: PERMUTATION FEATURE IMPORTANCE
# ==============================================================================
def compute_feature_importance(best_est, df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung Permutation Feature Importance pada panel 2018–2024 agar variasi ENSO antar-tahun terbaca."""
    X_all = df[SEMUA_FITUR]
    y_all = df[TARGET]

    # Interpretabilitas model-agnostik: ukur kenaikan RMSE saat masing-masing fitur diacak (30 repetisi)
    perm = permutation_importance(
        best_est,
        X_all,
        y_all,
        n_repeats=30,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    df_imp = (
        pd.DataFrame({
            "fitur": SEMUA_FITUR,
            "label_fitur": [LABEL_FITUR.get(c, c) for c in SEMUA_FITUR],
            "importance_rmse_mean": perm.importances_mean,
            "importance_rmse_std": perm.importances_std,
        })
        .sort_values("importance_rmse_mean", ascending=False)
        .reset_index(drop=True)
    )
    df_imp.round(5).to_csv(METRIC_DIR / "model_feature_importance.csv", index=False)
    print(f"\n[Metrik] Permutation Feature Importance tersimpan di {METRIC_DIR / 'model_feature_importance.csv'}.")
    return df_imp


# ==============================================================================
# 5. MODEL PERSISTENCE & REFIT PRODUKSI (ARTEFAK DEPLOYMENT)
# ==============================================================================
def save_artifacts(df: pd.DataFrame, df_eval: pd.DataFrame, fitted_models: dict) -> None:
    """Menyimpan artefak ketiga model (versi evaluasi & refit penuh 2018–2024) serta metadata aplikasi."""
    best_row = df_eval.iloc[0]
    best_name = str(best_row["model"])
    best_params = fitted_models[best_name]["best_params"]

    available_models = {}
    for nama_model, info in fitted_models.items():
        slug = nama_model.lower().replace(" ", "_")

        # Model Evaluasi (latih 2018–2023): disimpan untuk audit & reproduksibilitas pengujian 2024
        joblib.dump(info["estimator"], MODELS_DIR / f"{slug}_eval_2018_2023.joblib")

        # Model Produksi (refit 2018–2024): dilatih ulang pasca-evaluasi untuk proyeksi skenario mendatang
        full_est = clone(info["estimator"])
        full_est.fit(df[SEMUA_FITUR], df[TARGET])
        file_name = f"{slug}.joblib"
        joblib.dump(full_est, MODELS_DIR / file_name)
        available_models[nama_model] = file_name

        if nama_model == best_name:
            joblib.dump(full_est, MODELS_DIR / "best_model.joblib")

    # Ekstraksi baseline 2024 & rata-rata iklim 7 tahun per provinsi sebagai referensi simulator
    baseline_prov = {}
    for prov, grp in df.groupby("provinsi"):
        row_2024 = grp.loc[grp["tahun"] == 2024].iloc[0]
        baseline_prov[prov] = {
            "luas_panen_ha_2024": round(float(row_2024["luas_panen_ha"]), 2),
            "produksi_ton_2024": round(float(row_2024["produksi_ton"]), 2),
            "produktivitas_rata2_ku_ha": round(float(grp["produktivitas_ku_ha"].mean()), 3),
            "produktivitas_2024_ku_ha": round(float(row_2024["produktivitas_ku_ha"]), 3),
            "iklim_rata2": {col: round(float(grp[col].mean()), 4) for col in FITUR_NUMERIK},
        }

    metadata = {
        "best_model_name": best_name,
        "best_params": best_params,
        "available_models": available_models,
        "target": TARGET,
        "categorical_features": FITUR_KATEGORIK,
        "numeric_features": FITUR_NUMERIK,
        "train_years": [2018, 2019, 2020, 2021, 2022, 2023],
        "test_year": 2024,
        "evaluation_summary": df_eval.to_dict(orient="records"),
        "provinces": sorted(df["provinsi"].unique().tolist()),
        "province_baselines": baseline_prov,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[Model] Ketiga model tersimpan di {MODELS_DIR}: {list(available_models.values())}")
    print(f"[Model] Model terbaik ({best_name}) juga disimpan sebagai best_model.joblib.")


# ==============================================================================
# 6. VISUALISASI EVALUASI, DIAGNOSTIK RESIDUAL & INTERPRETABILITAS (GRAFIK 17–22)
# ==============================================================================
def plot_17_komparasi_rmse_mae(df_eval: pd.DataFrame) -> None:
    """Grafik 17: Perbandingan RMSE dan MAE Data Uji 2024 Antar-Algoritma."""
    x = np.arange(len(df_eval))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    b1 = ax.bar(
        x - width / 2, df_eval["test_rmse_2024"], width,
        color="#4C72B0", edgecolor="#2F4B7C", linewidth=0.6, label="RMSE Uji 2024 (ku/ha)"
    )
    b2 = ax.bar(
        x + width / 2, df_eval["test_mae_2024"], width,
        color="#8C8C8C", edgecolor="#4D4D4D", linewidth=0.6, label="MAE Uji 2024 (ku/ha)"
    )

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(df_eval["model"])
    ax.set_xlabel("Algoritma Regresi")
    ax.set_ylabel("Nilai Galat (ku/ha)")
    ax.set_ylim(0, max(df_eval["test_rmse_2024"].max(), df_eval["test_mae_2024"].max()) * 1.2)
    ax.set_title("Perbandingan RMSE dan MAE pada Data Uji 2024 Antar-Algoritma Regresi", pad=12)
    ax.legend(loc="upper right", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "17_komparasi_rmse_mae_model.png", bbox_inches="tight")
    plt.close(fig)
    print("[17/22] 17_komparasi_rmse_mae_model.png tersimpan.")


def plot_18_komparasi_r2(df_eval: pd.DataFrame) -> None:
    """Grafik 18: Perbandingan Koefisien Determinasi (R²) CV 2018–2023 vs Uji 2024."""
    x = np.arange(len(df_eval))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    b1 = ax.bar(
        x - width / 2, df_eval["cv_r2_2018_2023"], width,
        color="#3B6E8C", edgecolor="#254A60", linewidth=0.6, label="R² Validasi Silang (2018–2023)"
    )
    b2 = ax.bar(
        x + width / 2, df_eval["test_r2_2024"], width,
        color="#55A868", edgecolor="#2E6B3E", linewidth=0.6, label="R² Data Uji (2024)"
    )

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            offset = 0.015 if h >= 0 else -0.04
            ax.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    y_min = min(0, df_eval["cv_r2_2018_2023"].min(), df_eval["test_r2_2024"].min()) - 0.05
    ax.set_xticks(x)
    ax.set_xticklabels(df_eval["model"])
    ax.set_xlabel("Algoritma Regresi")
    ax.set_ylabel("Koefisien Determinasi (R²)")
    ax.set_ylim(y_min, 1.08)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("Perbandingan Koefisien Determinasi (R²) Validasi Silang dan Data Uji 2024", pad=12)
    ax.legend(loc="lower right", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "18_komparasi_r2_model.png", bbox_inches="tight")
    plt.close(fig)
    print("[18/22] 18_komparasi_r2_model.png tersimpan.")


def plot_19_aktual_vs_prediksi(best_name: str, y_test: pd.Series, y_pred: np.ndarray, row_eval: pd.Series) -> None:
    """Grafik 19: Diagram Pencar Aktual vs Prediksi Tahun Uji 2024 (Model Terbaik)."""
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.scatter(
        y_test, y_pred,
        color="#4C72B0", alpha=0.82, s=55, edgecolor="#FFFFFF", linewidth=0.5,
        label="Observasi 34 Provinsi (2024)"
    )
    batas_min = min(float(y_test.min()), float(y_pred.min())) - 3
    batas_max = max(float(y_test.max()), float(y_pred.max())) + 3
    ax.plot(
        [batas_min, batas_max], [batas_min, batas_max],
        color="#C44E52", linestyle="--", linewidth=1.3, label="Garis Identitas (y = x)"
    )

    ax.set_xlim(batas_min, batas_max)
    ax.set_ylim(batas_min, batas_max)
    ax.set_xlabel("Produktivitas Aktual 2024 (ku/ha)")
    ax.set_ylabel("Produktivitas Prediksi 2024 (ku/ha)")
    ax.set_title(
        f"Aktual vs Prediksi Produktivitas Padi 2024 — {best_name} "
        f"(RMSE = {row_eval['test_rmse_2024']:.2f}; R² = {row_eval['test_r2_2024']:.3f})",
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "19_aktual_vs_prediksi_model_terbaik.png", bbox_inches="tight")
    plt.close(fig)
    print("[19/22] 19_aktual_vs_prediksi_model_terbaik.png tersimpan.")


def plot_20_residual_model_terbaik(best_name: str, y_test: pd.Series, y_pred: np.ndarray) -> None:
    """Grafik 20: Diagnostik Residual (Nilai Prediksi vs Residual) pada Data Uji 2024."""
    residual = y_test.values - y_pred

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.scatter(
        y_pred, residual,
        color="#4C72B0", alpha=0.82, s=52, edgecolor="#FFFFFF", linewidth=0.5,
        label="Residual Observasi (Aktual − Prediksi)"
    )
    ax.axhline(0, color="#C44E52", linestyle="--", linewidth=1.2, label="Garis Nol (Residual = 0)")
    std_res = float(np.std(residual, ddof=1))
    ax.axhline(2 * std_res, color="#8C8C8C", linestyle=":", linewidth=1.0, label=f"±2 SD ({2 * std_res:.2f} ku/ha)")
    ax.axhline(-2 * std_res, color="#8C8C8C", linestyle=":", linewidth=1.0)

    ax.set_xlabel("Produktivitas Prediksi 2024 (ku/ha)")
    ax.set_ylabel("Residual: Aktual − Prediksi (ku/ha)")
    ax.set_title(f"Sebaran Residual pada Data Uji 2024 — {best_name}", pad=12)
    ax.legend(loc="best", frameon=True)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "20_distribusi_residual_model_terbaik.png", bbox_inches="tight")
    plt.close(fig)
    print("[20/22] 20_distribusi_residual_model_terbaik.png tersimpan.")


def plot_21_error_per_provinsi(best_name: str, df_pred_2024: pd.DataFrame) -> None:
    """Grafik 21: Analisis Galat Prediksi per Provinsi pada Tahun Uji 2024."""
    slug = best_name.lower().replace(" ", "_")
    col_err = f"error_{slug}"
    df_plot = df_pred_2024[["provinsi", col_err]].sort_values(col_err)
    warna = ["#4C72B0" if v >= 0 else "#C44E52" for v in df_plot[col_err]]

    fig, ax = plt.subplots(figsize=(10, 10.5))
    ax.barh(df_plot["provinsi"], df_plot[col_err], color=warna, edgecolor="#333333", linewidth=0.45, height=0.72)
    ax.axvline(0, color="#333333", linewidth=0.9)

    max_abs = max(abs(df_plot[col_err].min()), abs(df_plot[col_err].max()), 1.0)
    for idx, val in enumerate(df_plot[col_err]):
        offset = max_abs * 0.02 if val >= 0 else -max_abs * 0.02
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.3)

    ax.set_xlim(-max_abs * 1.18, max_abs * 1.18)
    ax.set_xlabel("Galat Prediksi: Prediksi − Aktual (ku/ha)")
    ax.set_ylabel("Provinsi")
    ax.set_title(f"Galat Prediksi Produktivitas Padi 2024 per Provinsi — {best_name}", pad=12)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "21_error_prediksi_per_provinsi_2024.png", bbox_inches="tight")
    plt.close(fig)
    print("[21/22] 21_error_prediksi_per_provinsi_2024.png tersimpan.")


def plot_22_feature_importance_iklim(best_name: str, df_imp: pd.DataFrame) -> None:
    """Grafik 22: Permutation Feature Importance Khusus 19 Variabel Iklim dan Anomali."""
    df_iklim = df_imp[df_imp["fitur"] != "provinsi"].sort_values("importance_rmse_mean")

    fig, ax = plt.subplots(figsize=(10.2, 7.6))
    ax.barh(
        df_iklim["label_fitur"],
        df_iklim["importance_rmse_mean"],
        xerr=df_iklim["importance_rmse_std"],
        color="#4C72B0",
        edgecolor="#2F4B7C",
        linewidth=0.5,
        height=0.68,
        error_kw=dict(ecolor="#555555", elinewidth=0.9, capsize=2.5),
    )
    ax.axvline(0, color="#333333", linewidth=0.8)

    ax.set_xlabel("Kenaikan RMSE saat Fitur Diacak (ku/ha)")
    ax.set_ylabel("Variabel Iklim dan Anomali")
    ax.set_title(f"Permutation Feature Importance Variabel Iklim — {best_name} (2018–2024)", pad=12)
    _rapikan_sumbu(ax)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "22_feature_importance_iklim_model_terbaik.png", bbox_inches="tight")
    plt.close(fig)
    print("[22/22] 22_feature_importance_iklim_model_terbaik.png tersimpan.")


# ==============================================================================
# EKSEKUSI PIPELINE PEMODELAN, EVALUASI & VISUALISASI
# ==============================================================================
if __name__ == "__main__":
    df = load_data()
    df_eval, df_pred_2024, fitted_models, train_df, test_df = train_and_evaluate(df)

    best_row = df_eval.iloc[0]
    best_name = str(best_row["model"])
    best_eval_est = fitted_models[best_name]["estimator"]
    best_y_pred = fitted_models[best_name]["y_pred_test"]

    df_imp = compute_feature_importance(best_eval_est, df)
    save_artifacts(df, df_eval, fitted_models)

    plot_17_komparasi_rmse_mae(df_eval)
    plot_18_komparasi_r2(df_eval)
    plot_19_aktual_vs_prediksi(best_name, test_df[TARGET], best_y_pred, best_row)
    plot_20_residual_model_terbaik(best_name, test_df[TARGET], best_y_pred)
    plot_21_error_per_provinsi(best_name, df_pred_2024)
    plot_22_feature_importance_iklim(best_name, df_imp)

    print(f"\nTahap 4 selesai! Model terbaik pada data uji 2024: {best_name} (RMSE = {best_row['test_rmse_2024']:.4f} ku/ha, R² = {best_row['test_r2_2024']:.4f}).")