import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

st.set_page_config(page_title="AgriMind · IFPRI", page_icon="🌾",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
*,html,body,[class*="css"],.stApp{font-family:'Inter',sans-serif!important;box-sizing:border-box;}
.stApp{background:#f0f4f2!important;}

/* ── SIDEBAR ── */
[data-testid="stSidebar"]{
  background:linear-gradient(175deg,#071a0f 0%,#0f2d1e 40%,#1b4332 75%,#2d6a4f 100%)!important;
  border-right:1px solid #2d6a4f44;
}
[data-testid="stSidebar"] *{color:#c8f0d8!important;}
[data-testid="stSidebar"] hr{border-color:#2d6a4f55!important;margin:.8rem 0!important;}
[data-testid="stSidebar"] .stRadio label{
  padding:10px 14px!important;border-radius:10px!important;
  font-size:.84rem!important;font-weight:500!important;
  transition:background .18s!important;cursor:pointer;display:block!important;
}
[data-testid="stSidebar"] .stRadio label:hover{background:rgba(255,255,255,.1)!important;}

/* Upload zone — dark green styled */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
  background:rgba(45,106,79,.35)!important;
  border:2px dashed #52b788!important;
  border-radius:14px!important;
  padding:1rem!important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{
  color:#a7f3d0!important;font-size:.8rem!important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg{
  fill:#52b788!important;stroke:#52b788!important;
}
[data-testid="stSidebar"] .stFileUploader label{
  color:#a7f3d0!important;font-weight:600!important;font-size:.82rem!important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInput"]{
  background:transparent!important;
}
[data-testid="stSidebar"] .stFileUploader small{color:#6ee7b7!important;}

/* ── CARDS ── */
.card{background:#fff;border-radius:18px;padding:1.4rem 1.6rem;
      border:1px solid #e0ede6;box-shadow:0 2px 16px rgba(15,45,30,.07);
      margin-bottom:.9rem;transition:transform .2s,box-shadow .2s;}
.card:hover{transform:translateY(-2px);box-shadow:0 8px 28px rgba(15,45,30,.12);}

/* ── HERO ── */
.hero{background:linear-gradient(125deg,#071a0f 0%,#1b4332 50%,#40916c 100%);
      border-radius:22px;padding:2.4rem 3rem 2.2rem;margin-bottom:1.8rem;
      color:#fff;box-shadow:0 16px 48px rgba(7,26,15,.45);
      position:relative;overflow:hidden;}
.hero::before{content:'🌾';position:absolute;right:2.5rem;top:50%;
              transform:translateY(-50%);font-size:7rem;opacity:.07;line-height:1;}
.hero h1{font-size:2rem;font-weight:800;margin:0;letter-spacing:-.03em;line-height:1.2;}
.hero p{font-size:.9rem;opacity:.72;margin:.5rem 0 0;}
.htag{display:inline-block;background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.2);
      border-radius:20px;padding:.2rem .75rem;font-size:.72rem;font-weight:600;
      margin:.6rem .25rem 0 0;letter-spacing:.04em;}

/* ── KPI ── */
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
          gap:.85rem;margin-bottom:1.4rem;}
.kpi{background:#fff;border:1px solid #e0ede6;border-radius:16px;padding:1.1rem 1rem;
     text-align:center;box-shadow:0 2px 12px rgba(15,45,30,.06);transition:transform .2s;}
.kpi:hover{transform:translateY(-3px);}
.kpi .em{font-size:1.5rem;margin-bottom:.25rem;}
.kpi .v{font-size:1.75rem;font-weight:800;color:#1b4332;line-height:1.05;}
.kpi .l{font-size:.67rem;color:#6b7280;margin-top:.25rem;font-weight:600;
        text-transform:uppercase;letter-spacing:.07em;}

/* ── SECTION HEADER ── */
.sh{font-size:.98rem;font-weight:700;color:#1b4332;border-left:4px solid #40916c;
    padding-left:.75rem;margin:1.6rem 0 .9rem;}

/* ── INSIGHT ── */
.insight{background:linear-gradient(135deg,#f0fdf4,#dcfce7);border:1px solid #86efac;
         border-radius:12px;padding:.8rem 1.1rem;font-size:.82rem;
         color:#065f46;margin:.6rem 0;line-height:1.75;}
.insight b{color:#1b4332;}

/* ── PREDICT BOX ── */
.pbox{background:linear-gradient(130deg,#071a0f 0%,#1b4332 55%,#2d6a4f 100%);
      border-radius:20px;padding:2.5rem 2.2rem;color:#fff;
      box-shadow:0 16px 48px rgba(7,26,15,.5);margin:1.2rem 0;}
.pbox .plabel{font-size:.72rem;opacity:.6;font-weight:600;
              letter-spacing:.08em;text-transform:uppercase;margin-bottom:.3rem;}
.pbox .pvalue{font-size:3.2rem;font-weight:800;letter-spacing:-.04em;line-height:1.1;margin-bottom:.15rem;}
.pbox .punit{font-size:.78rem;opacity:.55;margin-bottom:1rem;}
.pbox .pcontext{font-size:.87rem;opacity:.82;line-height:1.8;
                border-top:1px solid rgba(255,255,255,.12);padding-top:1rem;}
.pbox .pmean{font-size:.8rem;opacity:.55;margin-top:.9rem;
             border-top:1px solid rgba(255,255,255,.1);padding-top:.8rem;line-height:1.6;}

/* ── BUTTON ── */
.stButton>button{
  background:linear-gradient(135deg,#1b4332,#40916c)!important;
  color:#fff!important;border:none!important;border-radius:11px!important;
  font-weight:700!important;letter-spacing:.02em!important;
  padding:.6rem 1.3rem!important;transition:all .2s!important;
}
.stButton>button:hover{
  box-shadow:0 6px 20px rgba(27,67,50,.4)!important;transform:translateY(-1px)!important;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab"]{font-weight:600!important;font-size:.87rem!important;}
.stTabs [aria-selected="true"]{color:#1b4332!important;border-bottom-color:#40916c!important;}

/* ── DATAFRAME ── */
.stDataFrame{border-radius:14px!important;overflow:hidden!important;}

/* ── METRIC ── */
[data-testid="metric-container"]{background:#fff!important;border:1px solid #e0ede6!important;
  border-radius:14px!important;padding:.8rem 1rem!important;}

/* ── STEP ── */
.step-row{display:flex;align-items:flex-start;gap:1rem;margin-bottom:.85rem;}
.sdot{width:36px;height:36px;border-radius:50%;flex-shrink:0;
      background:linear-gradient(135deg,#40916c,#0f2d1e);
      display:flex;align-items:center;justify-content:center;
      color:#fff;font-weight:700;font-size:.84rem;box-shadow:0 3px 10px rgba(15,45,30,.3);}
.sc .st{font-weight:700;color:#1b4332;font-size:.93rem;}
.sc .sd{font-size:.8rem;color:#4b5563;margin-top:.13rem;line-height:1.6;}
</style>
""", unsafe_allow_html=True)

# ── Column rename ─────────────────────────────────────────────────────────────
COL_RENAME = {
    "FREQ_LABEL":"Survey Frequency","REF_AREA":"Country Code",
    "REF_AREA_LABEL":"Country / Region","INDICATOR_LABEL":"Research Indicator",
    "SEX_LABEL":"Gender","AGE_LABEL":"Age Group",
    "URBANISATION_LABEL":"Area Type","TIME_PERIOD":"Survey Year",
    "OBS_VALUE":"Observed Value","UNIT_MEASURE_LABEL":"Unit of Measure",
    "UNIT_TYPE_LABEL":"Unit Type",
}
def friendly(df):
    return df.rename(columns={c: COL_RENAME.get(c, c) for c in df.columns})

# ── Data helpers ──────────────────────────────────────────────────────────────
BUNDLED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IFPRI_ASTI.csv")

@st.cache_data
def load_data(src):
    df = pd.read_csv(src)
    drop = [c for c in [
        'COMMENT_OBS','OBS_STATUS_LABEL','UNIT_MULT_LABEL','STRUCTURE',
        'STRUCTURE_ID','ACTION','TIME_FORMAT','TIME_FORMAT_LABEL',
        'DATABASE_ID','OBS_STATUS','OBS_CONF','UNIT_MULT',
        'COMP_BREAKDOWN_1','COMP_BREAKDOWN_2','COMP_BREAKDOWN_3',
        'COMP_BREAKDOWN_1_LABEL','COMP_BREAKDOWN_2_LABEL','COMP_BREAKDOWN_3_LABEL',
        'DATABASE_ID_LABEL','OBS_CONF_LABEL','INDICATOR','SEX','AGE',
        'URBANISATION','FREQ','REF_AREA','UNIT_MEASURE','UNIT_TYPE',
    ] if c in df.columns]
    return df.drop(columns=drop)

@st.cache_data
def clean_data(df):
    q1, q3 = df['OBS_VALUE'].quantile([.25, .75])
    iqr = q3 - q1
    return df[(df['OBS_VALUE'] >= q1-1.5*iqr) & (df['OBS_VALUE'] <= q3+1.5*iqr)].copy()

@st.cache_data
def train_model(df):
    dml = pd.get_dummies(df.copy(), drop_first=True)
    X = dml.drop('OBS_VALUE', axis=1); y = dml['OBS_VALUE']
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=.2, random_state=42)
    rf = RandomForestRegressor(max_depth=10, min_samples_split=5,
                               min_samples_leaf=2, n_estimators=100, random_state=42)
    rf.fit(Xtr, ytr)
    return rf, sc, list(X.columns)

def splot(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)

G = ['#071a0f','#0f2d1e','#1b4332','#2d6a4f','#40916c','#52b788','#74c69d','#95d5b2']

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1.2rem 0 .7rem">
      <div style="font-size:2.8rem;line-height:1">🌾</div>
      <div style="font-size:1.1rem;font-weight:800;color:#a7f3d0;margin-top:.4rem">AgriMind</div>
      <div style="font-size:.68rem;color:#6ee7b7;opacity:.75;margin-top:.2rem">
        Agricultural Research Intelligence
      </div>
    </div><hr>
    """, unsafe_allow_html=True)

    if os.path.exists(BUNDLED):
        src = BUNDLED
        st.markdown("""
        <div style="background:rgba(64,145,108,.28);border:1px solid #40916c77;
                    border-radius:12px;padding:.7rem 1rem;font-size:.76rem;
                    color:#a7f3d0;margin-bottom:1rem;line-height:1.65;">
          ✅ <b>Dataset Loaded</b><br>
          <span style="opacity:.65;font-size:.7rem">IFPRI_ASTI.csv · 8,431 records · 50+ countries</span>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="font-size:.8rem;font-weight:700;color:#a7f3d0;
                    margin-bottom:.55rem;letter-spacing:.01em;">
          📂 Upload Dataset
        </div>""", unsafe_allow_html=True)
        up = st.file_uploader("", type=["csv"], label_visibility="collapsed")
        src = up
        if up:
            st.markdown("""
            <div style="background:rgba(64,145,108,.28);border:1px solid #52b788;
                        border-radius:10px;padding:.6rem .9rem;font-size:.74rem;
                        color:#a7f3d0;margin-top:.5rem;">
              ✅ File uploaded successfully
            </div>""", unsafe_allow_html=True)

    st.markdown("""<div style="font-size:.68rem;color:#6ee7b7;font-weight:700;
                letter-spacing:.1em;margin:.8rem 0 .4rem;opacity:.6">NAVIGATION</div>""",
                unsafe_allow_html=True)

    page = st.radio("", [
        "🏠  Overview",
        "📊  Data Explorer",
        "📈  Analytics",
        "🔮  Forecast",
    ], label_visibility="collapsed")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:.7rem;color:#6ee7b7;opacity:.65;line-height:1.9;">
      <div style="color:#a7f3d0;font-weight:700;margin-bottom:.3rem;">About</div>
      Analyzes agricultural researcher data across 50+ countries to surface
      trends and forecast research capacity by gender, region and area type.<br><br>
      <div style="color:#a7f3d0;font-weight:700;margin-bottom:.3rem;">Data Source</div>
      IFPRI-ASTI · World Bank DATA360
    </div>
    """, unsafe_allow_html=True)

# ── Guard ─────────────────────────────────────────────────────────────────────
if src is None:
    st.markdown("""<div class="hero">
      <h1>🌾 AgriMind</h1>
      <p>Agricultural Research Intelligence Platform · IFPRI-ASTI Dataset</p>
    </div>""", unsafe_allow_html=True)
    st.info("👈 Place IFPRI_ASTI.csv in the same folder as this script, or upload it from the sidebar.")
    st.stop()

df_raw   = load_data(src)
df_clean = clean_data(df_raw)
rf_model, scaler, ml_cols = train_model(df_clean)   # silent, no UI shown

# ════════════════════════════════════════════════════════════════════════════
# PAGE 0  —  OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if "Overview" in page:

    st.markdown("""<div class="hero">
      <h1>Agricultural Research Intelligence</h1>
      <p>Real-world data from 50+ countries · Researcher trends · Capacity forecasting</p>
      <div>
        <span class="htag">🌍 50+ Countries</span>
        <span class="htag">📅 Multi-Year</span>
        <span class="htag">👤 Gender Disaggregated</span>
        <span class="htag">🏘️ Urban & Rural</span>
        <span class="htag">🔮 AI Forecasting</span>
      </div>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""<div class="card">
          <div style="font-size:1.05rem;font-weight:800;color:#1b4332;margin-bottom:.65rem;">
            What does this platform do?
          </div>
          <div style="font-size:.88rem;color:#374151;line-height:1.9;">
            AgriMind analyzes data from the <b>IFPRI-ASTI database</b> — the world's most
            comprehensive tracker of agricultural researchers across developing nations.<br><br>
            It answers real questions like:<br>
            &nbsp;· How many researchers work in agriculture in a given country?<br>
            &nbsp;· Is that number growing or declining over time?<br>
            &nbsp;· Are women equally represented in agricultural research?<br>
            &nbsp;· Which countries are investing the most in research capacity?<br>
            &nbsp;· What will researcher numbers look like in future years?
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("""<div class="card">
          <div style="font-size:1.05rem;font-weight:800;color:#1b4332;margin-bottom:.65rem;">
            Why does this matter?
          </div>
          <div style="font-size:.88rem;color:#374151;line-height:1.9;">
            Agricultural researchers are the backbone of food security.
            More researchers means better crop varieties, smarter pest control,
            and higher yields — which directly impacts what millions of people eat and earn.<br><br>
            This platform helps <b>governments</b> decide where to invest,
            helps <b>organizations</b> identify gaps, and helps <b>researchers</b>
            understand the global landscape they work in.
          </div>
        </div>""", unsafe_allow_html=True)

    with c2:
        ny = int(df_raw['TIME_PERIOD'].max()) - int(df_raw['TIME_PERIOD'].min()) + 1 \
             if 'TIME_PERIOD' in df_raw.columns else "—"
        nc = df_raw['REF_AREA_LABEL'].nunique() if 'REF_AREA_LABEL' in df_raw.columns else "—"
        yr_min = int(df_raw['TIME_PERIOD'].min()) if 'TIME_PERIOD' in df_raw.columns else "—"
        yr_max = int(df_raw['TIME_PERIOD'].max()) if 'TIME_PERIOD' in df_raw.columns else "—"
        ni = df_raw['INDICATOR_LABEL'].nunique() if 'INDICATOR_LABEL' in df_raw.columns else "—"

        st.markdown(f"""<div class="card"
          style="background:linear-gradient(135deg,#f0fdf4,#dcfce7);border-color:#86efac;">
          <div style="font-size:.73rem;font-weight:700;color:#065f46;text-transform:uppercase;
                      letter-spacing:.07em;margin-bottom:.9rem;">Dataset at a Glance</div>
          <div style="font-size:.85rem;color:#1b4332;line-height:2.1;">
            📋 <b>{len(df_raw):,}</b> total records<br>
            🌍 <b>{nc}</b> countries & regions<br>
            📅 <b>{ny}</b> years of data ({yr_min} – {yr_max})<br>
            🔬 <b>{ni}</b> research indicators<br>
            👤 Gender: Male · Female · Total<br>
            🏘️ Area: Urban · Rural · Total<br>
            📏 Units: FTE · % · Per 100K farmers
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("""<div class="card"
          style="background:linear-gradient(135deg,#eff6ff,#dbeafe);border-color:#93c5fd;">
          <div style="font-size:.73rem;font-weight:700;color:#1e40af;text-transform:uppercase;
                      letter-spacing:.07em;margin-bottom:.9rem;">What FTE Means</div>
          <div style="font-size:.83rem;color:#1e3a8a;line-height:1.8;">
            <b>FTE = Full-Time Equivalent</b><br>
            If 4 researchers each work half-time on agriculture,
            that equals 2 FTE.<br><br>
            It is the global standard to count research capacity
            fairly across countries, regardless of employment structure.
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sh">How to use this platform</div>', unsafe_allow_html=True)
    steps = [
        ("📊","Data Explorer",
         "Browse the full dataset with filters by country, indicator and year. "
         "Understand what each column represents with plain-language descriptions."),
        ("📈","Analytics",
         "Explore visual trends — how researcher numbers change over time, gender gaps, "
         "country comparisons, urban vs rural splits and indicator breakdowns."),
        ("🔮","Forecast",
         "Select a country, year, gender and area type. The platform forecasts the "
         "expected researcher count and explains what the result means in plain language."),
    ]
    cols = st.columns(3)
    for i, (em, title, desc) in enumerate(steps):
        with cols[i]:
            st.markdown(f"""<div class="card" style="height:100%;">
              <div class="step-row">
                <div class="sdot">{i+1}</div>
                <div class="sc">
                  <div class="st">{em} {title}</div>
                  <div class="sd">{desc}</div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 1  —  DATA EXPLORER
# ════════════════════════════════════════════════════════════════════════════
elif "Data Explorer" in page:

    st.markdown("""<div class="hero">
      <h1>📊 Data Explorer</h1>
      <p>Browse and filter the IFPRI-ASTI dataset · 8,431 records · 50+ countries</p>
    </div>""", unsafe_allow_html=True)

    nc = df_raw['REF_AREA_LABEL'].nunique() if 'REF_AREA_LABEL' in df_raw.columns else "—"
    ny = df_raw['TIME_PERIOD'].nunique() if 'TIME_PERIOD' in df_raw.columns else "—"
    ni = df_raw['INDICATOR_LABEL'].nunique() if 'INDICATOR_LABEL' in df_raw.columns else "—"

    st.markdown(f"""<div class="kpi-grid">
      <div class="kpi"><div class="em">📋</div><div class="v">{len(df_raw):,}</div>
        <div class="l">Total Records</div></div>
      <div class="kpi"><div class="em">🌍</div><div class="v">{nc}</div>
        <div class="l">Countries</div></div>
      <div class="kpi"><div class="em">📅</div><div class="v">{ny}</div>
        <div class="l">Survey Years</div></div>
      <div class="kpi"><div class="em">🔬</div><div class="v">{ni}</div>
        <div class="l">Indicators</div></div>
    </div>""", unsafe_allow_html=True)

    # Filters
    st.markdown('<div class="sh">Filter Records</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        ctries = ["All Countries"] + sorted(df_raw['REF_AREA_LABEL'].dropna().unique().tolist()) \
                 if 'REF_AREA_LABEL' in df_raw.columns else ["All Countries"]
        sel_c = st.selectbox("🌍 Country / Region", ctries)
    with f2:
        inds = ["All Indicators"] + sorted(df_raw['INDICATOR_LABEL'].dropna().unique().tolist()) \
               if 'INDICATOR_LABEL' in df_raw.columns else ["All Indicators"]
        sel_i = st.selectbox("🔬 Research Indicator", inds)
    with f3:
        if 'TIME_PERIOD' in df_raw.columns:
            yr = st.slider("📅 Year Range",
                           int(df_raw['TIME_PERIOD'].min()),
                           int(df_raw['TIME_PERIOD'].max()),
                           (int(df_raw['TIME_PERIOD'].min()), int(df_raw['TIME_PERIOD'].max())))

    filt = df_raw.copy()
    if sel_c != "All Countries" and 'REF_AREA_LABEL' in filt.columns:
        filt = filt[filt['REF_AREA_LABEL'] == sel_c]
    if sel_i != "All Indicators" and 'INDICATOR_LABEL' in filt.columns:
        filt = filt[filt['INDICATOR_LABEL'] == sel_i]
    if 'TIME_PERIOD' in filt.columns:
        filt = filt[(filt['TIME_PERIOD'] >= yr[0]) & (filt['TIME_PERIOD'] <= yr[1])]

    st.markdown(f"<div class='insight'>Showing <b>{len(filt):,} records</b> matching your filters.</div>",
                unsafe_allow_html=True)

    show_cols = [c for c in ['REF_AREA_LABEL','INDICATOR_LABEL','SEX_LABEL','AGE_LABEL',
                              'URBANISATION_LABEL','TIME_PERIOD','OBS_VALUE',
                              'UNIT_MEASURE_LABEL','FREQ_LABEL'] if c in filt.columns]
    st.dataframe(friendly(filt[show_cols].head(300)), use_container_width=True, height=320)

    # Column guide
    st.markdown('<div class="sh">Column Guide</div>', unsafe_allow_html=True)
    col_guide = [
        ("Country / Region",
         "The country or region where the survey was conducted."),
        ("Research Indicator",
         "The specific metric being measured — e.g. number of FTE researchers, "
         "percentage with a PhD, or researchers per 100K farmers."),
        ("Gender",
         "Whether the figure refers to male, female, or all researchers combined."),
        ("Age Group",
         "The age bracket of the researchers being counted."),
        ("Area Type",
         "Whether researchers are based in urban areas, rural areas, or counted as a total."),
        ("Survey Year",
         "The year the data was collected from each country."),
        ("Observed Value",
         "The actual measured number. This is what the platform analyzes and forecasts."),
        ("Unit of Measure",
         "How the value is expressed: FTE (Full-Time Equivalent), percentage, "
         "or per 100,000 farmers."),
    ]
    cg1, cg2 = st.columns(2)
    for i, (col, desc) in enumerate(col_guide):
        with [cg1, cg2][i % 2]:
            st.markdown(f"""<div class="card" style="padding:1rem 1.2rem;">
              <div style="font-size:.82rem;font-weight:700;color:#1b4332;margin-bottom:.2rem">
                {col}
              </div>
              <div style="font-size:.78rem;color:#4b5563;line-height:1.65">{desc}</div>
            </div>""", unsafe_allow_html=True)

    # Summary stats for filtered view
    if len(filt) > 0 and 'OBS_VALUE' in filt.columns:
        st.markdown('<div class="sh">Summary Statistics</div>', unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        with s1: st.metric("Average Value", f"{filt['OBS_VALUE'].mean():.1f}")
        with s2: st.metric("Median Value",  f"{filt['OBS_VALUE'].median():.1f}")
        with s3: st.metric("Maximum",       f"{filt['OBS_VALUE'].max():.1f}")
        with s4: st.metric("Minimum",       f"{filt['OBS_VALUE'].min():.1f}")

# ════════════════════════════════════════════════════════════════════════════
# PAGE 2  —  ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif "Analytics" in page:

    st.markdown("""<div class="hero">
      <h1>📈 Analytics</h1>
      <p>Visual trends across countries, years, gender and area types</p>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs([
        "📅 Trends Over Time", "👥 Gender & Area",
        "🌍 Country View", "🔗 Relationships"
    ])

    with t1:
        if 'TIME_PERIOD' in df_clean.columns:
            st.markdown('<div class="sh">How has agricultural research capacity changed over time?</div>',
                        unsafe_allow_html=True)
            yr = df_clean.groupby('TIME_PERIOD')['OBS_VALUE'].agg(['mean','median']).reset_index()
            fig, ax = plt.subplots(figsize=(12, 4.5))
            ax.plot(yr['TIME_PERIOD'], yr['mean'], marker='o', color='#1b4332',
                    linewidth=2.5, label='Average', markersize=5)
            ax.plot(yr['TIME_PERIOD'], yr['median'], marker='s', color='#74c69d',
                    linewidth=2, label='Median', linestyle='--', markersize=4)
            ax.fill_between(yr['TIME_PERIOD'], yr['mean'], alpha=.08, color='#40916c')
            ax.set_title("Average Researcher Metric by Survey Year",
                         fontweight='bold', fontsize=11, pad=12)
            ax.set_xlabel("Survey Year", fontsize=9)
            ax.set_ylabel("Observed Value", fontsize=9)
            ax.legend(frameon=False); splot(ax)
            fig.tight_layout(); st.pyplot(fig); plt.close()

            st.markdown("""<div class="insight">
              📌 Each point is the average across all countries for that year.
              An upward trend means global research capacity is growing.
              When average and median diverge, a few high-performing countries
              are pulling the average up — the median gives a truer picture of
              what a typical country looks like.
            </div>""", unsafe_allow_html=True)

        if 'INDICATOR_LABEL' in df_clean.columns:
            st.markdown('<div class="sh">Which research indicators have the highest values?</div>',
                        unsafe_allow_html=True)
            ia = df_clean.groupby('INDICATOR_LABEL')['OBS_VALUE'].mean().sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(11, max(4, len(ia) * .55)))
            ax.barh(ia.index, ia.values, color='#40916c', edgecolor='white', height=.65)
            ax.set_title("Average Observed Value by Research Indicator",
                         fontweight='bold', fontsize=11, pad=12)
            ax.set_xlabel("Average Value", fontsize=9)
            splot(ax); ax.invert_yaxis()
            fig.tight_layout(); st.pyplot(fig); plt.close()

    with t2:
        if 'SEX_LABEL' in df_clean.columns:
            st.markdown('<div class="sh">Gender breakdown of agricultural researchers</div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                vc = df_raw['SEX_LABEL'].value_counts()
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.bar(vc.index, vc.values, color=G[2:2+len(vc)], edgecolor='white', width=.5)
                ax.set_title("Records by Gender Category",
                             fontweight='bold', fontsize=10, pad=10)
                ax.set_ylabel("Number of Records", fontsize=9)
                splot(ax); fig.tight_layout(); st.pyplot(fig); plt.close()
            with c2:
                ga = df_clean.groupby('SEX_LABEL')['OBS_VALUE'].mean().reset_index()
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.bar(ga['SEX_LABEL'], ga['OBS_VALUE'],
                       color=G[2:2+len(ga)], edgecolor='white', width=.5)
                ax.set_title("Average Value by Gender",
                             fontweight='bold', fontsize=10, pad=10)
                ax.set_ylabel("Average Observed Value", fontsize=9)
                splot(ax); fig.tight_layout(); st.pyplot(fig); plt.close()

        if 'SEX_LABEL' in df_clean.columns and 'TIME_PERIOD' in df_clean.columns:
            st.markdown('<div class="sh">Gender gap trend over time</div>',
                        unsafe_allow_html=True)
            gyr = df_clean.groupby(['TIME_PERIOD','SEX_LABEL'])['OBS_VALUE'].mean().unstack(fill_value=0)
            fig, ax = plt.subplots(figsize=(12, 4.5))
            for i, c in enumerate(gyr.columns):
                ax.plot(gyr.index, gyr[c], marker='o', label=c,
                        color=G[i+2], linewidth=2, markersize=4)
            ax.set_title("Researcher Metric by Gender — Trend Over Years",
                         fontweight='bold', fontsize=11, pad=12)
            ax.set_xlabel("Survey Year", fontsize=9)
            ax.set_ylabel("Average Observed Value", fontsize=9)
            ax.legend(title="Gender", frameon=False)
            splot(ax); fig.tight_layout(); st.pyplot(fig); plt.close()

            st.markdown("""<div class="insight">
              📌 A narrowing gap between Male and Female lines over time indicates
              progress toward gender equality in agricultural research.
              A persistent gap signals where policy support or targeted investment
              could make the most difference.
            </div>""", unsafe_allow_html=True)

        if 'URBANISATION_LABEL' in df_clean.columns:
            st.markdown('<div class="sh">Urban vs Rural researcher distribution</div>',
                        unsafe_allow_html=True)
            ua = df_clean.groupby('URBANISATION_LABEL')['OBS_VALUE'].mean().reset_index()
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.barh(ua['URBANISATION_LABEL'], ua['OBS_VALUE'],
                    color=G[3:3+len(ua)], edgecolor='white', height=.45)
            ax.set_title("Average Value by Area Type",
                         fontweight='bold', fontsize=10, pad=10)
            ax.set_xlabel("Average Observed Value", fontsize=9)
            splot(ax); fig.tight_layout(); st.pyplot(fig); plt.close()

    with t3:
        if 'REF_AREA_LABEL' in df_raw.columns:
            top_n = st.slider("Number of countries to display", 5, 40, 20)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="sh">Top {top_n} countries by average researcher metric</div>',
                            unsafe_allow_html=True)
                ct = df_clean.groupby('REF_AREA_LABEL')['OBS_VALUE'].mean() \
                             .nlargest(top_n).reset_index()
                fig, ax = plt.subplots(figsize=(6, max(5, top_n * .42)))
                ax.barh(ct['REF_AREA_LABEL'], ct['OBS_VALUE'],
                        color='#40916c', edgecolor='white', height=.7)
                ax.set_title(f"Top {top_n} Countries",
                             fontweight='bold', fontsize=10, pad=10)
                ax.set_xlabel("Avg Observed Value", fontsize=9)
                splot(ax); ax.invert_yaxis()
                fig.tight_layout(); st.pyplot(fig); plt.close()
            with c2:
                st.markdown('<div class="sh">Countries with most data coverage</div>',
                            unsafe_allow_html=True)
                rc = df_raw['REF_AREA_LABEL'].value_counts().head(top_n).reset_index()
                rc.columns = ['Country','Records']
                fig, ax = plt.subplots(figsize=(6, max(5, top_n * .42)))
                ax.barh(rc['Country'], rc['Records'],
                        color='#52b788', edgecolor='white', height=.7)
                ax.set_title("Records per Country",
                             fontweight='bold', fontsize=10, pad=10)
                ax.set_xlabel("Number of Records", fontsize=9)
                splot(ax); ax.invert_yaxis()
                fig.tight_layout(); st.pyplot(fig); plt.close()

    with t4:
        st.markdown('<div class="sh">How do variables relate to each other?</div>',
                    unsafe_allow_html=True)
        nd = friendly(df_clean.select_dtypes(include=np.number))
        if len(nd.columns) >= 2:
            fig, ax = plt.subplots(figsize=(9, 6))
            mask = np.triu(np.ones_like(nd.corr(), dtype=bool))
            sns.heatmap(nd.corr(), annot=True, fmt=".2f", cmap='Greens',
                        mask=mask, ax=ax, linewidths=.5,
                        cbar_kws={'shrink':.7}, annot_kws={'size': 9})
            ax.set_title("Correlation Between Numeric Variables",
                         fontweight='bold', fontsize=11, pad=14)
            fig.tight_layout(); st.pyplot(fig); plt.close()
            st.markdown("""<div class="insight">
              📌 Values close to 1.0 (dark green) mean two variables move together.
              Values near 0 mean they are unrelated.
              This helps identify which factors most influence researcher counts.
            </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 3  —  FORECAST
# ════════════════════════════════════════════════════════════════════════════
elif "Forecast" in page:

    st.markdown("""<div class="hero">
      <h1>🔮 Research Capacity Forecast</h1>
      <p>Select a country, year and researcher profile — get an evidence-based projection</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""<div class="insight">
      This tool uses patterns from real survey data across 50+ countries and multiple decades
      to estimate expected researcher numbers for any combination you select.
      Results are expressed in the same units used by the original IFPRI-ASTI surveys.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sh">Set your parameters</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        area_opts = sorted(df_raw['REF_AREA_LABEL'].dropna().unique()) \
                    if 'REF_AREA_LABEL' in df_raw.columns else ["—"]
        sel_area = st.selectbox("🌍 Country / Region", area_opts)
        if 'TIME_PERIOD' in df_raw.columns:
            sel_yr = st.slider("📅 Year",
                               int(df_raw['TIME_PERIOD'].min()),
                               int(df_raw['TIME_PERIOD'].max()),
                               int(df_raw['TIME_PERIOD'].max()))
    with c2:
        sex_opts = sorted(df_raw['SEX_LABEL'].dropna().unique()) \
                   if 'SEX_LABEL' in df_raw.columns else ["Total"]
        age_opts = sorted(df_raw['AGE_LABEL'].dropna().unique()) \
                   if 'AGE_LABEL' in df_raw.columns else ["All"]
        sel_sex = st.selectbox("👤 Gender", sex_opts)
        sel_age = st.selectbox("🎂 Age Group", age_opts)
    with c3:
        urb_opts = sorted(df_raw['URBANISATION_LABEL'].dropna().unique()) \
                   if 'URBANISATION_LABEL' in df_raw.columns else ["Total"]
        ind_opts = sorted(df_raw['INDICATOR_LABEL'].dropna().unique()) \
                   if 'INDICATOR_LABEL' in df_raw.columns else ["—"]
        sel_urb  = st.selectbox("🏘️ Area Type", urb_opts)
        sel_ind  = st.selectbox("🔬 Research Indicator", ind_opts)

    if st.button("🔮  Generate Forecast", type="primary", use_container_width=True):
        try:
            smp = df_clean.sample(1, random_state=1).copy()
            for col, val in [('SEX_LABEL', sel_sex), ('AGE_LABEL', sel_age),
                             ('URBANISATION_LABEL', sel_urb), ('REF_AREA_LABEL', sel_area),
                             ('INDICATOR_LABEL', sel_ind), ('TIME_PERIOD', sel_yr)]:
                if col in smp.columns:
                    smp[col] = val
            smp['OBS_VALUE'] = 0
            enc = pd.get_dummies(smp, drop_first=True)
            for c in ml_cols:
                if c not in enc.columns:
                    enc[c] = 0
            enc    = enc[ml_cols]
            pred   = rf_model.predict(scaler.transform(enc))[0]

            # Unit label
            unit_label = ""
            if 'UNIT_MEASURE_LABEL' in df_raw.columns:
                u = df_raw[df_raw['INDICATOR_LABEL'] == sel_ind]['UNIT_MEASURE_LABEL'].dropna()
                unit_label = u.iloc[0] if len(u) > 0 else ""

            # Historical context
            sim = df_raw.copy()
            if 'REF_AREA_LABEL' in sim.columns:
                sim = sim[sim['REF_AREA_LABEL'] == sel_area]
            if 'INDICATOR_LABEL' in sim.columns:
                sim = sim[sim['INDICATOR_LABEL'] == sel_ind]
            if 'SEX_LABEL' in sim.columns:
                sim = sim[sim['SEX_LABEL'] == sel_sex]
            if 'URBANISATION_LABEL' in sim.columns:
                sim = sim[sim['URBANISATION_LABEL'] == sel_urb]

            has_history = len(sim) > 0
            if has_history:
                latest_row  = sim.sort_values('TIME_PERIOD').iloc[-1]
                hist_val    = latest_row['OBS_VALUE']
                hist_yr     = int(latest_row['TIME_PERIOD'])
                delta       = pred - hist_val
                direction   = "increase" if delta >= 0 else "decrease"
                pct         = abs(delta / hist_val * 100) if hist_val != 0 else 0
                trend_line  = (
                    f"This is a projected <b>{direction} of {pct:.1f}%</b> "
                    f"from the last recorded value of <b>{hist_val:.1f} {unit_label}</b> "
                    f"in <b>{hist_yr}</b>."
                )
                global_avg  = df_raw[df_raw['INDICATOR_LABEL'] == sel_ind]['OBS_VALUE'].mean()
                vs_global   = (
                    f"The global average for this indicator is <b>{global_avg:.1f} {unit_label}</b>. "
                    f"{sel_area} is forecasted to be "
                    f"{'<b>above</b>' if pred >= global_avg else '<b>below</b>'} that average."
                )
            else:
                trend_line = "No historical records found for this exact combination."
                vs_global  = ""

            # Plain-language meaning
            if "FTE" in unit_label.upper() or unit_label == "":
                meaning = (
                    f"In practical terms, {pred:,.1f} FTE means that the equivalent of "
                    f"approximately <b>{int(round(pred))} full-time researchers</b> "
                    f"are expected to be working in agricultural science in {sel_area} "
                    f"{'in' if sel_urb == 'Total' else f'in {sel_urb.lower()} areas of'} "
                    f"{sel_area} in {sel_yr}. "
                    f"{'A growing researcher base strengthens food security and rural livelihoods.' if delta >= 0 else 'A declining researcher base is a signal that investment or policy attention may be needed.'}"
                ) if has_history else (
                    f"An estimated <b>{int(round(pred))} full-time equivalent researchers</b> "
                    f"are projected for {sel_area} in {sel_yr} for this indicator. "
                    f"A stronger researcher base directly supports better crop outcomes and food security."
                )
            elif "%" in unit_label:
                meaning = (
                    f"This means approximately <b>{pred:.1f}%</b> of agricultural researchers "
                    f"in {sel_area} are expected to meet the criteria for this indicator in {sel_yr}. "
                    f"Higher percentages generally reflect a more qualified and capable research workforce."
                )
            else:
                meaning = (
                    f"The forecasted value of <b>{pred:,.1f} {unit_label}</b> represents "
                    f"the projected research capacity for {sel_area} in {sel_yr} "
                    f"for {sel_sex.lower()} researchers in {sel_urb.lower()} areas."
                )

            st.markdown(f"""<div class="pbox">
              <div style="display:flex;align-items:flex-start;gap:2.5rem;flex-wrap:wrap;">
                <div style="min-width:180px;">
                  <div class="plabel">Forecasted Value</div>
                  <div class="pvalue">{pred:,.1f}</div>
                  <div class="punit">{unit_label}</div>
                </div>
                <div style="flex:2;min-width:260px;
                            border-left:1px solid rgba(255,255,255,.12);
                            padding-left:1.8rem;">
                  <div class="pcontext">
                    <b>{sel_area}</b> is forecast to have <b>{pred:,.1f} {unit_label}</b>
                    for <b>{sel_ind}</b> among <b>{sel_sex.lower()}</b> researchers
                    in <b>{sel_urb.lower()}</b> areas in <b>{sel_yr}</b>.<br><br>
                    {trend_line}<br>
                    {vs_global}
                  </div>
                </div>
              </div>
              <div class="pmean">💡 {meaning}</div>
            </div>""", unsafe_allow_html=True)

            # Historical table
            if has_history:
                st.markdown('<div class="sh">Historical records — same country & indicator</div>',
                            unsafe_allow_html=True)
                show = [c for c in ['TIME_PERIOD','SEX_LABEL','URBANISATION_LABEL',
                                    'AGE_LABEL','OBS_VALUE','UNIT_MEASURE_LABEL']
                        if c in sim.columns]
                st.dataframe(
                    friendly(sim[show].sort_values('TIME_PERIOD', ascending=False).head(15)),
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"Forecast could not be generated: {e}")