"""
Pneumonia Detection Dashboard — Streamlit UI
Run:  streamlit run dashboard.py
"""

import os, glob
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
FEAT   = os.path.join(BASE, "output", "features", "xray_features")
CLS    = os.path.join(BASE, "output", "results", "classification")
CLU    = os.path.join(BASE, "output", "results", "clustering")
PNG    = os.path.join(CLU,  "clusters_pca.png")
PDF    = os.path.join(BASE, "output", "Pneumonia_Detection_Report.pdf")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pneumonia Detection — MMDS Project",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (IEEE-inspired dark header) ───────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #F8F9FA; }
.main-title {
    background: linear-gradient(135deg, #1B2631, #2E4057);
    color: white; padding: 28px 36px; border-radius: 12px;
    margin-bottom: 24px;
}
.main-title h1 { color: white !important; margin: 0; font-size: 2rem; }
.main-title p  { color: #AEB6BF; margin: 6px 0 0; font-size: 1rem; }
.metric-card {
    background: white; border-radius: 10px; padding: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08); text-align: center;
}
.metric-card .val { font-size: 2.2rem; font-weight: 700; color: #2E4057; }
.metric-card .lbl { font-size: 0.82rem; color: #7F8C8D; margin-top: 2px; }
.section-header {
    font-size: 1.1rem; font-weight: 700; color: #2E4057;
    border-left: 4px solid #E74C3C; padding-left: 10px;
    margin: 20px 0 12px;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1b/X-ray.jpg/200px-X-ray.jpg",
             width=120, caption="Chest X-Ray (sample)")
    st.markdown("## 🫁 Navigation")
    page = st.radio("", [
        "🏠 Overview",
        "📊 Classification Results",
        "🔵 Clustering Results",
        "🖼️ PCA Visualisation",
        "📁 Dataset & Pipeline",
        "📄 Download Report",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Dataset:** NIH ChestX-ray14")
    st.markdown("**Images:** 112,120")
    st.markdown("**Features:** DenseNet121 (1,024-d)")
    st.markdown("**Framework:** Apache Spark MLlib")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-title">
  <h1>🫁 Large-Scale Pneumonia Detection from Chest X-Rays</h1>
  <p>Mining of Massive Datasets (MMDS) Project &nbsp;|&nbsp;
     DenseNet121 Feature Extraction &nbsp;+&nbsp; Apache Spark MLlib
     Classification &amp; Clustering &nbsp;|&nbsp; 112,120 NIH Chest X-Rays</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    # Key metric cards
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("112,120", "Total X-Ray Images"),
        ("1,024",   "DenseNet121 Features"),
        ("87.3%",   "Best Accuracy (GBT)"),
        ("0.913",   "Best F1-Score (GBT)"),
        ("k = 2",   "Optimal KMeans Clusters"),
    ]
    for col, (val, lbl) in zip([c1,c2,c3,c4,c5], cards):
        col.markdown(f"""
        <div class="metric-card">
          <div class="val">{val}</div>
          <div class="lbl">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Pipeline flow diagram
    st.markdown('<div class="section-header">Pipeline Architecture</div>',
                unsafe_allow_html=True)
    cols = st.columns(4)
    stages = [
        ("1️⃣ Feature Extraction",
         "DenseNet121 (ImageNet pretrained)\n112,120 PNGs → 1,024-d vectors\nIncremental archive processing\n839 MB Parquet output"),
        ("2️⃣ Spark DataFrame",
         "Apache Spark 4.3\nParquet → DataFrame\n112,120 rows × 1,024 cols\nInverse-frequency class weights"),
        ("3️⃣ Classification",
         "Spark MLlib\nLogistic Regression\nRandom Forest\nGradient-Boosted Trees"),
        ("4️⃣ Clustering",
         "Spark MLlib\nStandardScaler + KMeans\nk = 2…8, Silhouette eval\nPCA 2-D visualisation"),
    ]
    clrs = ["#3498DB","#2ECC71","#E74C3C","#9B59B6"]
    for col, (title, desc), clr in zip(cols, stages, clrs):
        col.markdown(f"""
        <div style="background:{clr};color:white;border-radius:10px;
                    padding:16px;text-align:center;height:180px">
          <b style="font-size:0.95rem">{title}</b>
          <hr style="border-color:rgba(255,255,255,0.3);margin:8px 0">
          <p style="font-size:0.78rem;margin:0;white-space:pre-line">{desc}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Dataset class distribution
    st.markdown('<div class="section-header">Dataset Class Distribution</div>',
                unsafe_allow_html=True)
    dc1, dc2 = st.columns([1, 2])
    with dc1:
        fig_pie = px.pie(
            values=[110689, 1431],
            names=["Normal (No Pneumonia)", "Pneumonia"],
            color_discrete_sequence=["#3498DB", "#E74C3C"],
            hole=0.45,
        )
        fig_pie.update_layout(
            margin=dict(t=10, b=10, l=10, r=10), height=280,
            legend=dict(orientation="h", y=-0.15),
            annotations=[dict(text="112,120", x=0.5, y=0.5,
                              font_size=16, showarrow=False)]
        )
        st.plotly_chart(fig_pie, width='stretch')
    with dc2:
        st.markdown("### Class Imbalance")
        st.markdown("""
        | Class | Count | Percentage |
        |---|---|---|
        | **Normal** (No Pneumonia) | 110,689 | **98.7 %** |
        | **Pneumonia** | 1,431 | **1.3 %** |
        | **Total** | **112,120** | 100 % |

        > ⚠️ The dataset has a severe **77:1 class imbalance**.
        > The pipeline handles this with **inverse-frequency class weighting**
        > so classifiers do not simply predict Normal for every image.
        """)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CLASSIFICATION RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Classification Results":
    st.markdown("## 📊 Classification Results")
    st.markdown("Three Spark MLlib classifiers trained on 86,524 images, "
                "evaluated on 25,596 test images.")

    df_cls = pd.DataFrame({
        "Model":     ["Logistic Regression", "Random Forest", "GBT"],
        "AUC":       [0.600, 0.591, 0.574],
        "Accuracy":  [0.692, 0.759, 0.873],
        "F1":        [0.799, 0.844, 0.913],
        "Precision": [0.962, 0.960, 0.959],
        "Recall":    [0.692, 0.759, 0.873],
    })

    # Metric cards
    best = df_cls.loc[df_cls["Accuracy"].idxmax()]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🏆 Best Model",      best["Model"])
    m2.metric("✅ Best Accuracy",   f"{best['Accuracy']*100:.1f}%")
    m3.metric("📈 Best F1-Score",   f"{best['F1']:.3f}")
    m4.metric("🎯 Best AUC",        f"{df_cls['AUC'].max():.3f}")

    st.markdown("---")
    ta, tb = st.columns([1.2, 1])

    with ta:
        st.markdown("### Model Comparison Table")
        display = df_cls.copy()
        display["Accuracy"] = display["Accuracy"].apply(lambda x: f"{x*100:.1f}%")
        display["AUC"] = display["AUC"].apply(lambda x: f"{x:.3f}")
        display["F1"] = display["F1"].apply(lambda x: f"{x:.3f}")
        display["Precision"] = display["Precision"].apply(lambda x: f"{x:.3f}")
        display["Recall"] = display["Recall"].apply(lambda x: f"{x:.3f}")
        st.dataframe(display, width='stretch', hide_index=True)

        st.info("""
        **Key Observations:**
        - **GBT** achieves the highest Accuracy (87.3%) and F1 (0.913)
        - **Logistic Regression** has the highest AUC (0.600) — better at ranking Pneumonia cases
        - High Precision (≥0.959) across all models reflects the dominant Normal class
        - Moderate AUC (0.57–0.60) is expected with frozen (not fine-tuned) DenseNet121 features
        """)

    with tb:
        st.markdown("### Metric Comparison")
        metrics = ["AUC", "Accuracy", "F1", "Precision", "Recall"]
        fig_bar = go.Figure()
        clrs_bar = ["#3498DB", "#2ECC71", "#E74C3C"]
        for i, row in df_cls.iterrows():
            fig_bar.add_trace(go.Bar(
                name=row["Model"],
                x=metrics,
                y=[row["AUC"], row["Accuracy"], row["F1"],
                   row["Precision"], row["Recall"]],
                marker_color=clrs_bar[i],
            ))
        fig_bar.update_layout(
            barmode="group", height=340,
            yaxis=dict(range=[0, 1.05], title="Score"),
            legend=dict(orientation="h", y=-0.25),
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_bar, width='stretch')

    st.markdown("---")
    st.markdown("### Radar Chart — All Metrics per Model")
    categories = ["AUC", "Accuracy", "F1", "Precision", "Recall"]
    fig_radar = go.Figure()
    for i, row in df_cls.iterrows():
        vals = [row[c] for c in categories] + [row[categories[0]]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=categories + [categories[0]],
            fill="toself", name=row["Model"], opacity=0.6,
            line_color=clrs_bar[i],
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=380, margin=dict(t=20, b=20),
        legend=dict(orientation="h", y=-0.1),
    )
    st.plotly_chart(fig_radar, width='stretch')

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CLUSTERING RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔵 Clustering Results":
    st.markdown("## 🔵 Clustering Results (Unsupervised)")
    st.markdown("KMeans clustering on 112,120 images — **true labels never used for training**.")

    df_sil = pd.DataFrame({
        "k":          [2,      3,      4,      5,      6,      8],
        "Silhouette": [0.1529, 0.0815, 0.0800, 0.0637, 0.0634, 0.0385],
    })

    ca1, ca2 = st.columns(2)
    ca1.metric("🏆 Best k",               "k = 2")
    ca2.metric("📐 Best Silhouette Score", "0.1529")

    st.markdown("---")
    cb1, cb2 = st.columns([1.3, 1])

    with cb1:
        st.markdown("### Silhouette Score vs k")
        fig_sil = px.line(
            df_sil, x="k", y="Silhouette", markers=True,
            color_discrete_sequence=["#E74C3C"],
        )
        fig_sil.add_scatter(
            x=[2], y=[0.1529], mode="markers",
            marker=dict(size=16, color="#E74C3C", symbol="star"),
            name="Best k=2",
        )
        fig_sil.update_layout(
            height=300, margin=dict(t=10, b=10),
            yaxis_title="Silhouette Score",
            xaxis=dict(tickvals=[2,3,4,5,6,8]),
        )
        st.plotly_chart(fig_sil, width='stretch')

    with cb2:
        st.markdown("### Silhouette Score Table")
        df_show = df_sil.copy()
        df_show["Best?"] = df_show["k"].apply(lambda x: "⭐ Best" if x == 2 else "")
        st.dataframe(df_show, width='stretch', hide_index=True)

    st.markdown("---")
    st.markdown("### Cluster vs True Label Cross-Tabulation (k = 2)")
    st.markdown("*Labels are used here for analysis only — not for training.*")

    df_ct = pd.DataFrame({
        "Cluster":       ["Cluster 0", "Cluster 1", "Total"],
        "Normal (0)":    [69968, 40721, 110689],
        "Pneumonia (1)": [664,   767,   1431],
        "Total":         [70632, 41488, 112120],
    })
    st.dataframe(df_ct, width='stretch', hide_index=True)

    # Stacked bar cross-tab
    fig_ct = go.Figure(data=[
        go.Bar(name="Normal",    x=["Cluster 0","Cluster 1"],
               y=[69968, 40721], marker_color="#3498DB"),
        go.Bar(name="Pneumonia", x=["Cluster 0","Cluster 1"],
               y=[664, 767],     marker_color="#E74C3C"),
    ])
    fig_ct.update_layout(
        barmode="stack", height=320, margin=dict(t=10, b=10),
        yaxis_title="Image Count",
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_ct, width='stretch')

    st.info("""
    **Interpretation:** Pneumonia cases are distributed across both clusters
    (664 in Cluster 0, 767 in Cluster 1) with no strong alignment to the
    true Pneumonia/Normal boundary. This is expected — the frozen DenseNet121
    features capture general radiographic patterns (view angle, contrast, anatomy)
    rather than pneumonia-specific infiltrates, since the model was not fine-tuned
    on this dataset.
    """)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PCA VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🖼️ PCA Visualisation":
    st.markdown("## 🖼️ PCA Cluster Visualisation")
    st.markdown(
        "2-D PCA projection of all **112,120** DenseNet121 feature vectors, "
        "coloured by KMeans cluster (k = 2). Marker shape shows true label "
        "*(for analysis only — not used in clustering)*.")

    if os.path.isfile(PNG):
        img = Image.open(PNG)
        st.image(img, caption="Fig 1. KMeans clusters (k=2) on PCA-projected "
                 "DenseNet121 features. ○ = Normal, ✕ = Pneumonia.",
                 width='stretch')
    else:
        st.error(f"PNG not found: {PNG}")

    st.markdown("---")
    pc1, pc2 = st.columns(2)
    pc1.metric("PC1 Explained Variance", "10.2%")
    pc2.metric("PC2 Explained Variance", "6.1%")

    # Interactive scatter if PCA parquet is available
    pca_files = glob.glob(os.path.join(CLU, "pca_projection", "*.parquet"))
    if pca_files:
        st.markdown("### Interactive Scatter Plot (sample of 5,000 points)")
        with st.spinner("Loading PCA data..."):
            dfs = [pd.read_parquet(f, columns=["pca_x","pca_y","prediction","label"])
                   for f in pca_files]
            df_pca = pd.concat(dfs, ignore_index=True).sample(
                min(5000, len(pd.concat(dfs))), random_state=42)
            df_pca["Cluster"]      = df_pca["prediction"].map({0:"Cluster 0", 1:"Cluster 1"})
            df_pca["True Label"]   = df_pca["label"].map({0:"Normal", 1:"Pneumonia"})

        fig_scatter = px.scatter(
            df_pca, x="pca_x", y="pca_y",
            color="Cluster", symbol="True Label",
            color_discrete_map={"Cluster 0":"#3498DB","Cluster 1":"#E74C3C"},
            symbol_map={"Normal":"circle","Pneumonia":"x"},
            opacity=0.5, height=500,
            labels={"pca_x":"Principal Component 1",
                    "pca_y":"Principal Component 2"},
            title="Interactive PCA Scatter (5,000 sample points)",
        )
        fig_scatter.update_traces(marker=dict(size=5))
        fig_scatter.update_layout(margin=dict(t=40, b=10), legend_title_text="")
        st.plotly_chart(fig_scatter, width='stretch')

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATASET & PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📁 Dataset & Pipeline":
    st.markdown("## 📁 Dataset & Pipeline Details")

    t1, t2 = st.tabs(["📦 Dataset", "⚙️ Pipeline"])

    with t1:
        st.markdown("### NIH ChestX-ray14")
        da, db = st.columns(2)
        da.markdown("""
        | Attribute | Value |
        |---|---|
        | Total images | **112,120** |
        | Unique patients | 30,805 |
        | Image format | PNG (1024×1024) |
        | Disease labels | 14 (multi-label) |
        | Label method | NLP from radiology reports |
        | Train/Val images | 86,524 |
        | Test images | 25,596 |
        """)
        db.markdown("""
        | Pneumonia Stats | Value |
        |---|---|
        | Pneumonia images | 1,431 |
        | Normal images | 110,689 |
        | Class imbalance ratio | **77 : 1** |
        | Feature vector size | 1,024 dimensions |
        | Parquet features size | **839 MB** |
        | Archives (compressed) | ~42 GB (12 files) |
        """)

        st.markdown("### Disease Label Distribution (Top 6)")
        df_dis = pd.DataFrame({
            "Disease":  ["No Finding","Infiltration","Atelectasis","Effusion","Nodule","Pneumothorax"],
            "Count":    [60361, 19894, 11559, 13317, 6331, 5302],
            "Percent":  [53.8, 17.7, 10.3, 11.9, 5.6, 4.7],
        })
        fig_dis = px.bar(df_dis, x="Disease", y="Count",
                         color="Count", color_continuous_scale="Blues",
                         height=300)
        fig_dis.update_layout(margin=dict(t=10, b=10), showlegend=False)
        st.plotly_chart(fig_dis, width='stretch')

    with t2:
        st.markdown("### Technology Stack")
        st.markdown("""
        | Component | Technology | Version |
        |---|---|---|
        | Deep Feature Extraction | PyTorch + DenseNet121 | torch 2.15.0 |
        | Data Storage | Apache Parquet | pyarrow 26.0.1 |
        | Distributed Processing | Apache Spark | PySpark 4.3.0 |
        | Classification | Spark MLlib | LR / RF / GBT |
        | Clustering | Spark MLlib | KMeans + PCA |
        | Visualisation | Matplotlib + Plotly | — |
        | Dashboard | Streamlit | — |
        | Java Runtime | OpenJDK | 25.0.2 |
        | Python | CPython | 3.15.2 |
        """)

        st.markdown("### Feature Extraction Stats")
        parts = glob.glob(os.path.join(FEAT, "part_*.parquet"))
        if parts:
            sizes = [os.path.getsize(p)/1e6 for p in sorted(parts)]
            fig_parts = px.bar(
                x=[f"Archive {i+1:02d}" for i in range(len(sizes))],
                y=sizes,
                labels={"x":"Archive","y":"Part File Size (MB)"},
                color=sizes, color_continuous_scale="Viridis", height=280,
            )
            fig_parts.update_layout(margin=dict(t=10,b=10), showlegend=False)
            st.plotly_chart(fig_parts, width='stretch')
            st.caption(f"Total: {sum(sizes):.0f} MB across {len(parts)} part files")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DOWNLOAD REPORT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📄 Download Report":
    st.markdown("## 📄 IEEE Project Report")

    if os.path.isfile(PDF):
        st.success("✅ Report is ready for download!")
        with open(PDF, "rb") as f:
            st.download_button(
                label="📥 Download IEEE Report (PDF)",
                data=f,
                file_name="Pneumonia_Detection_MMDS_Report.pdf",
                mime="application/pdf",
                width='stretch',
            )
        size_kb = os.path.getsize(PDF) // 1024
        st.caption(f"File size: {size_kb} KB")
    else:
        st.error("PDF not found. Run `python generate_report.py` first.")

    st.markdown("---")
    st.markdown("### Report Contents")
    st.markdown("""
    | Section | Content |
    |---|---|
    | Abstract | Pipeline overview and key results |
    | I. Introduction | Problem motivation, contributions |
    | II. Related Work | CheXNet, NIH dataset, distributed deep learning |
    | III. Dataset | NIH ChestX-ray14 statistics, label strategy |
    | IV. Methodology | DenseNet121, Spark classification, clustering |
    | V. Results | Tables + PCA scatter plot figure |
    | VI. Discussion | Analysis of results, limitations |
    | VII. Conclusion | Summary + future work |
    | References | 10 IEEE-formatted citations |
    """)

    if os.path.isfile(PNG):
        st.markdown("### Cluster PCA Plot (embedded in report)")
        st.image(PNG, width=500)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#95A5A6;font-size:0.8rem'>"
    "MMDS Project — Pneumonia Detection from Chest X-Rays using Apache Spark &amp; DenseNet121 &nbsp;|&nbsp;"
    "NIH ChestX-ray14 Dataset (112,120 images)"
    "</p>",
    unsafe_allow_html=True,
)
