"""
Modul Utilitas Antarmuka & Gaya Visualisasi Dashboard (CRISP-DM: Deployment)

Menyediakan konfigurasi tema terpusat untuk seluruh halaman Streamlit:
1. Palet warna kategorikal dan aksen visual yang konsisten antar-halaman.
2. Pengaturan tema CSS antarmuka, kartu metrik KPI, dan navigasi sidebar.
3. Standardisasi tata letak grafik interaktif Plotly.
"""

import streamlit as st

# ==============================================================================
# 1. KONFIGURASI PALET WARNA VISUALISASI
# ==============================================================================
PALETTE_CATEGORICAL = [
    "#2563EB",
    "#EA580C",
    "#16A34A",
    "#9333EA",
    "#E11D48",
    "#0891B2",
    "#CA8A04",
    "#4F46E5",
    "#0D9488",
    "#DB2777",
]

COLOR_PRIMARY = "#2563EB"
COLOR_SKY = "#38BDF8"
COLOR_NAVY = "#1E3A8A"
COLOR_CORAL = "#E11D48"
COLOR_SLATE = "#64748B"


# ==============================================================================
# 2. TEMA ANTARMUKA & KOMPONEN UI (STREAMLIT CSS)
# ==============================================================================
def apply_modern_ui() -> None:
    """Menerapkan tema antarmuka, tata letak kartu, metrik KPI, dan navigasi kustom."""
    st.markdown(
        """
        <style>
        /* Navigasi Sidebar Kustom */
        [data-testid="stSidebarNav"] {
            display: none !important;
        }

        /* Latar & Tipografi Utama */
        .stApp {
            background-color: #F8FBFF;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #EFF6FF;
            border-right: 1px solid #DBEAFE;
        }
        [data-testid="stHeader"] {
            background-color: rgba(248, 251, 255, 0.88);
            backdrop-filter: blur(8px);
        }
        h1 {
            color: #0F172A !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            padding-bottom: 0.2rem;
        }
        h2, h3 {
            color: #1E3A8A !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em;
        }

        /* Tautan Navigasi Sidebar */
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.6rem 0.9rem;
            margin-bottom: 0.35rem;
            color: #1E293B !important;
            font-weight: 500;
            transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
            background-color: #DBEAFE !important;
            border-color: #BFDBFE !important;
            color: #1E3A8A !important;
            transform: translateX(3px);
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
            background-color: #D6E8FC !important;
            border: 1px solid #93C5FD !important;
            color: #1D4ED8 !important;
            font-weight: 600 !important;
        }

        /* Kontainer Kartu Visualisasi */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D6E8F8 !important;
            border-radius: 14px !important;
            padding: 1.2rem 1.4rem !important;
            margin-bottom: 1.15rem !important;
            box-shadow: 0 2px 10px rgba(30, 58, 138, 0.04) !important;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            transform: translateY(-4px) !important;
            border-color: #3B82F6 !important;
            box-shadow: 0 12px 28px rgba(37, 99, 235, 0.14) !important;
        }

        /* Kartu KPI Metrik */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            min-height: 118px;
            box-shadow: 0 2px 6px rgba(30, 58, 138, 0.03);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: #3B82F6;
            box-shadow: 0 10px 22px rgba(37, 99, 235, 0.12);
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricLabel"] p {
            color: #475569 !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            color: #0F172A !important;
            font-weight: 700 !important;
            font-size: clamp(1.2rem, 1.45vw, 1.65rem) !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            word-break: break-word !important;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.82rem !important;
        }

        /* Tab Navigasi */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.6rem;
            background-color: transparent !important;
            border-bottom: 1px solid #E2E8F0 !important;
            padding-bottom: 0;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: transparent !important;
            color: #475569 !important;
            border: none !important;
            border-bottom: 3px solid transparent !important;
            border-radius: 0 !important;
            padding: 0.65rem 0.2rem !important;
            font-weight: 500 !important;
            transition: color 0.2s ease, border-color 0.2s ease !important;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: transparent !important;
            color: #2563EB !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: transparent !important;
            color: #2563EB !important;
            border-bottom: 3px solid #2563EB !important;
            font-weight: 600 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #2563EB !important;
            height: 3px !important;
        }

        /* Komponen Notifikasi & Tombol Unduh */
        .stAlert {
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 12px !important;
            color: #1E3A8A !important;
        }
        .stDownloadButton button {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.55rem 1.2rem !important;
            font-weight: 500 !important;
            transition: background-color 0.2s ease, transform 0.15s ease !important;
        }
        .stDownloadButton button:hover {
            background-color: #1D4ED8 !important;
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 3. NAVIGASI SIDEBAR & STANDARDISASI GRAFIK PLOTLY
# ==============================================================================
def render_sidebar_nav() -> None:
    """Merender menu navigasi utama antar-halaman dashboard pada sidebar."""
    with st.sidebar:
        st.markdown(
            "<h2 style='margin-bottom:0.15rem; font-size:1.35rem; color:#0F172A;'>Navigasi Dashboard</h2>",
            unsafe_allow_html=True,
        )
        st.page_link("Home.py", label="Ringkasan Nasional")
        st.page_link("pages/1_Eksplorasi_Data.py", label="Eksplorasi Data")
        st.page_link("pages/2_Evaluasi_Model.py", label="Evaluasi Model")
        st.page_link("pages/3_Simulasi_Prediksi.py", label="Simulasi dan Proyeksi")
        st.divider()
        st.caption("Data: BPS (2018–2024), NASA POWER, dan NOAA ONI")


def style_plotly(fig, title: str, height: int = 440):
    """Menerapkan standardisasi tema, tipografi, grid, dan legenda pada grafik Plotly."""
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=title,
            font=dict(size=16, color="#0F172A"),
            x=0.0,
            xanchor="left",
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", size=12, color="#334155"),
        height=height,
        margin=dict(l=40, r=30, t=55, b=45),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#93C5FD",
            font=dict(size=12, color="#0F172A"),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="#EFF6FF", linecolor="#CBD5E1", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#EFF6FF", linecolor="#CBD5E1", zerolinecolor="#CBD5E1")
    return fig