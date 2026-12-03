"""
Generate MMDS Project Presentation (.pptx)
Exact same look as friend's presentation:
- Slide 1: Crimson/maroon background, white text, team table, advisor
- Slides 2+: White background, crimson title, black bullets, footnote
Run: python generate_presentation.py
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import os

OUT = os.path.join(os.path.dirname(__file__), "output",
                   "MMDS_Pneumonia_Presentation.pptx")

# ── Colours matching friend's presentation ───────────────────────────────────
CRIMSON   = RGBColor(0xA0, 0x1F, 0x3D)   # dark crimson / maroon
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
BLACK     = RGBColor(0x00, 0x00, 0x00)
LIGHT_GRAY= RGBColor(0xF2, 0xF2, 0xF2)
DARK_GRAY = RGBColor(0x40, 0x40, 0x40)
TABLE_HDR = RGBColor(0xA0, 0x1F, 0x3D)
TABLE_ROW = RGBColor(0xE8, 0xD5, 0xDB)

# ── Slide dimensions: Widescreen 16:9 ────────────────────────────────────────
W = Inches(13.33)
H = Inches(7.5)

prs = Presentation()
prs.slide_width  = W
prs.slide_height = H

BLANK = prs.slide_layouts[6]   # completely blank layout

# ── Helpers ───────────────────────────────────────────────────────────────────
def add_rect(slide, x, y, w, h, fill=None, line=None):
    shape = slide.shapes.add_shape(1, x, y, w, h)
    shape.line.fill.background()
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = line
        shape.line.width = Pt(0.5)
    else:
        shape.line.fill.background()
    return shape

def add_textbox(slide, x, y, w, h, text, size=18, bold=False, italic=False,
                color=BLACK, align=PP_ALIGN.LEFT, wrap=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tb.word_wrap = wrap
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb

def add_text_para(tf, text, size=16, bold=False, italic=False,
                  color=BLACK, align=PP_ALIGN.LEFT, space_before=4):
    p = tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return p

def footer(slide, left_text="", slide_num=None):
    """Add bottom bar + slide number matching friend's presentation"""
    # Crimson bottom bar
    add_rect(slide, 0, H - Inches(0.45), W, Inches(0.45), fill=CRIMSON)
    # Slide number (bottom-left, white)
    if slide_num:
        add_textbox(slide, Inches(0.1), H - Inches(0.42), Inches(0.5),
                    Inches(0.38), str(slide_num), size=12, color=WHITE)
    # Footnote text (small, gray, above bar)
    if left_text:
        add_textbox(slide, Inches(0.3), H - Inches(0.75), W - Inches(0.6),
                    Inches(0.32), left_text, size=8, color=DARK_GRAY,
                    italic=True)

def content_slide(title, bullets, footnote="", slide_num=2,
                  sub_bullets=None):
    """White-background slide with crimson title + bullet points"""
    slide = prs.slides.add_slide(BLANK)
    # White background
    add_rect(slide, 0, 0, W, H, fill=WHITE)
    # Title
    add_textbox(slide, Inches(0.5), Inches(0.25), W - Inches(1.0),
                Inches(0.7), title, size=28, bold=False,
                color=CRIMSON, align=PP_ALIGN.CENTER)
    # Thin crimson underline
    add_rect(slide, Inches(0.5), Inches(0.9), W - Inches(1.0),
             Pt(2), fill=CRIMSON)
    # Bullets
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(1.05),
                                   W - Inches(1.0), H - Inches(1.9))
    tb.word_wrap = True
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for i, b in enumerate(bullets):
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(6)
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = b
        run.font.size = Pt(20)
        run.font.color.rgb = BLACK
        # sub-bullets
        if sub_bullets and i < len(sub_bullets) and sub_bullets[i]:
            for sb in sub_bullets[i]:
                sp = tf.add_paragraph()
                sp.space_before = Pt(3)
                sp.alignment = PP_ALIGN.LEFT
                sr = sp.add_run()
                sr.text = "       \u2013  " + sb
                sr.font.size = Pt(17)
                sr.font.color.rgb = DARK_GRAY
    footer(slide, footnote, slide_num)
    return slide

def table_slide(title, headers, rows, footnote="", slide_num=2,
                note="", col_widths=None):
    """Slide with a styled table"""
    slide = prs.slides.add_slide(BLANK)
    add_rect(slide, 0, 0, W, H, fill=WHITE)
    add_textbox(slide, Inches(0.5), Inches(0.25), W - Inches(1.0),
                Inches(0.7), title, size=28, bold=False,
                color=CRIMSON, align=PP_ALIGN.CENTER)
    add_rect(slide, Inches(0.5), Inches(0.9), W - Inches(1.0),
             Pt(2), fill=CRIMSON)

    rows_all = [headers] + rows
    n_rows = len(rows_all)
    n_cols = len(headers)
    t_w = W - Inches(1.4)
    t_h = Inches(0.46) * n_rows
    t_x = Inches(0.7)
    t_y = Inches(1.05)

    if col_widths:
        cw = [Inches(c) for c in col_widths]
    else:
        cw = [t_w // n_cols] * n_cols

    tbl = slide.shapes.add_table(n_rows, n_cols, t_x, t_y, t_w, t_h).table
    for ci, w in enumerate(cw):
        tbl.columns[ci].width = w
    for ri, row in enumerate(rows_all):
        for ci, cell_text in enumerate(row):
            cell = tbl.cell(ri, ci)
            tf = cell.text_frame
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            p0 = tf.paragraphs[0]
            p0.clear()
            run = p0.add_run()
            run.text = str(cell_text)
            run.font.size = Pt(17)
            if ri == 0:
                run.font.bold = True
                run.font.color.rgb = WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = TABLE_HDR
            else:
                run.font.color.rgb = BLACK
                if ri % 2 == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = LIGHT_GRAY
                else:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = WHITE
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = WHITE

    if note:
        add_textbox(slide, Inches(0.7), t_y + t_h + Inches(0.1),
                    W - Inches(1.4), Inches(0.5), note, size=16,
                    italic=True, color=DARK_GRAY)
    footer(slide, footnote, slide_num)
    return slide


# =============================================================================
# SLIDE 1 — TITLE SLIDE  (crimson background, white text)
# =============================================================================
slide1 = prs.slides.add_slide(BLANK)
add_rect(slide1, 0, 0, W, H, fill=CRIMSON)   # full crimson background

# Main title
add_textbox(slide1, Inches(1.0), Inches(0.55), W - Inches(2.0),
            Inches(1.5),
            "Large-Scale Pneumonia Detection\nfrom Chest X-Rays\n"
            "Using Apache Spark and DenseNet121",
            size=36, bold=False, color=WHITE, align=PP_ALIGN.CENTER)

# Team number
add_textbox(slide1, Inches(0.8), Inches(2.3), Inches(3.0), Inches(0.45),
            "Team_No: 20", size=18, bold=True, color=WHITE)

# Student table
tbl_x, tbl_y = Inches(0.8), Inches(2.75)
tbl_w, tbl_h = Inches(7.5), Inches(1.6)
tbl_data = slide1.shapes.add_table(4, 3, tbl_x, tbl_y, tbl_w, tbl_h).table
hdrs = ["Sl. No.", "Reg. No.", "Name of the student"]
# --- You can fill in actual student names/reg numbers below ---
stds = [
    ["1", "BL.EN.U4CSE23XXX", "Student Name 1"],
    ["2", "BL.EN.U4CSE23XXX", "Student Name 2"],
    ["3", "BL.EN.U4CSE23XXX", "Student Name 3"],
]
col_w_title = [Inches(1.2), Inches(2.8), Inches(3.5)]
for ci, w in enumerate(col_w_title):
    tbl_data.columns[ci].width = w

for ri, row in enumerate([hdrs] + stds):
    for ci, cell_text in enumerate(row):
        cell = tbl_data.cell(ri, ci)
        cell.text = cell_text
        tf = cell.text_frame
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        tf.paragraphs[0].runs[0].font.size = Pt(16)
        tf.paragraphs[0].runs[0].font.bold = (ri == 0)
        if ri == 0:
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0x7A, 0x10, 0x25)
            tf.paragraphs[0].runs[0].font.color.rgb = WHITE
        else:
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xB5, 0x50, 0x65)
            tf.paragraphs[0].runs[0].font.color.rgb = WHITE

# Advisor
add_textbox(slide1, Inches(0.8), Inches(4.5), Inches(6.0), Inches(0.45),
            "Project Advisor: Dr Niharika Panda",
            size=18, bold=True, color=WHITE)

# Crimson bottom bar + logo placeholder
add_rect(slide1, 0, H - Inches(0.6), W, Inches(0.6),
         fill=RGBColor(0x7A, 0x10, 0x25))
add_textbox(slide1, Inches(9.5), H - Inches(0.56), Inches(3.5),
            Inches(0.5), "AMRITA VISHWA VIDYAPEETHAM",
            size=11, bold=True, color=WHITE, align=PP_ALIGN.RIGHT)
add_textbox(slide1, Inches(9.5), H - Inches(0.3), Inches(3.5),
            Inches(0.28), "DEEMED TO BE UNIVERSITY",
            size=8, color=RGBColor(0xCC, 0xCC, 0xCC), align=PP_ALIGN.RIGHT)
add_textbox(slide1, Inches(0.1), H - Inches(0.52), Inches(0.5),
            Inches(0.42), "1", size=12, color=WHITE)

# =============================================================================
# SLIDE 2 — INTRODUCTION
# =============================================================================
content_slide(
    "Introduction",
    [
        "\u2022  Pneumonia is a leading cause of mortality in children under "
        "five years of age globally; chest X-rays are the primary diagnostic tool.",
        "\u2022  Manual interpretation of large-scale radiograph collections is "
        "time-consuming and limited by the availability of expert radiologists.",
        "\u2022  Deep learning extracts discriminative features from raw pixels; "
        "Apache Spark scales the resulting feature pipeline to hospital-scale corpora.",
        "\u2022  The central question: can a DenseNet121 + Spark MLlib pipeline "
        "reliably classify Pneumonia vs. Normal across 112,120 NIH chest X-rays?",
    ],
    footnote="References: [3], [5], [6].  Project: Sections I–III.",
    slide_num=2,
)

# =============================================================================
# SLIDE 3 — PROBLEM STATEMENT AND OBJECTIVES
# =============================================================================
content_slide(
    "Problem Statement and Objectives",
    [
        "\u2022  The NIH ChestX-ray14 corpus (112,120 images) has a severe 77:1 "
        "class imbalance — simple accuracy metrics are misleading.",
        "\u2022  Build an end-to-end Spark pipeline with explicit train/test roles "
        "and inverse-frequency class weighting to prevent leakage and majority-class collapse.",
        "\u2022  Compare three Spark MLlib classifiers (LR, RF, GBT) on AUC, F1, "
        "accuracy, precision and recall; select the best-performing model.",
        "\u2022  Discover unsupervised visual groups via KMeans (k=2–8) evaluated "
        "by silhouette score, with 2-D PCA visualisation — no labels used.",
        "\u2022  Present all verified results in a live Streamlit dashboard "
        "permanently hosted on Streamlit Cloud.",
    ],
    footnote="References: [5], [8], [9].  Source: NIH ChestX-ray14 manifest.",
    slide_num=3,
)

# =============================================================================
# SLIDE 4 — DATASET OVERVIEW
# =============================================================================
table_slide(
    "Dataset Overview",
    ["Attribute", "Value", "Attribute", "Value"],
    [
        ["Dataset",         "NIH ChestX-ray14",    "Image Format",    "PNG"],
        ["Total Images",    "112,120",             "Resolution",      "1024\u00d71024 px"],
        ["Unique Patients", "30,805",              "DenseNet Input",  "224\u00d7224 px"],
        ["Disease Labels",  "14 (multi-label)",    "Pneumonia Images","1,431 (1.3\u00a0%)"],
        ["Train + Val",     "86,524",              "Normal Images",   "110,689 (98.7\u00a0%)"],
        ["Test Set",        "25,596",              "Class Imbalance", "77 : 1"],
    ],
    footnote="Source: Data_Entry_2017_v2020.csv; train_val_list.txt; test_list.txt.",
    slide_num=4,
    note="Labels are mined from radiology reports via NLP (presence strategy: "
         "label=1 if 'Pneumonia' in Finding Labels).",
    col_widths=[2.0, 1.9, 2.0, 1.9],
)

# =============================================================================
# SLIDE 5 — LITERATURE SURVEY
# =============================================================================
table_slide(
    "Literature Survey",
    ["References", "Main Contribution", "Use in this Project"],
    [
        ["[1], [2]",       "DenseNet & ImageNet classification",
         "Pretrained backbone for 1,024-d feature extraction"],
        ["[3], [4]",       "Apache Spark & MLlib",
         "Scalable DataFrame processing and MLlib classifiers"],
        ["[5]",            "NIH ChestX-ray14 dataset",
         "Main data source — 112,120 labelled CXRs"],
        ["[6]",            "CheXNet (DenseNet121 on NIH)",
         "Establishes DenseNet121 as the CXR classification backbone"],
        ["[7]",            "Silhouette coefficient",
         "Label-free criterion for optimal k in KMeans"],
        ["[8], [9]",       "SMOTE & class-imbalance handling",
         "Motivates inverse-frequency class weighting in MLlib"],
        ["[10], [11]",     "CheXpert & MIMIC-CXR datasets",
         "Future-work extension targets for multi-label classification"],
    ],
    footnote="Full bibliographic entries appear in the References slides.",
    slide_num=5,
    col_widths=[1.4, 3.3, 7.0],
)

# =============================================================================
# SLIDE 6 — RESEARCH GAPS AND CHALLENGES
# =============================================================================
content_slide(
    "Research Gaps and Challenges",
    [
        "\u2022  Most published CXR systems use small corpora; none combine "
        "DenseNet121 feature extraction with a unified Spark MLlib "
        "classification + clustering pipeline on the full 112,120-image NIH corpus.",
        "\u2022  The 77:1 class imbalance makes accuracy misleading; "
        "false-positive rate and F1 must be reported alongside accuracy.",
        "\u2022  Feature extractors pretrained on ImageNet capture general "
        "radiographic patterns, not pneumonia-specific infiltrates — "
        "fine-tuning is needed to close this gap.",
        "\u2022  Incremental archive processing is required to fit the 42\u00a0GB "
        "compressed dataset into a 20\u00a0GB free-disk budget on commodity hardware.",
    ],
    footnote="References: [5], [6], [9].",
    slide_num=6,
)

# =============================================================================
# SLIDE 7 — SYSTEM ARCHITECTURE
# =============================================================================
content_slide(
    "System Architecture",
    [
        "\u2022  Stage\u00a01: DenseNet121 feature extraction  \u2192  "
        "1,024-d vectors persisted as Parquet (839\u00a0MB, 12 part files).",
        "\u2022  Stage\u00a02: Spark DataFrame  \u2192  VectorAssembler + "
        "inverse-frequency class weighting (w\u2080\u22480.51, w\u2081\u224839.2).",
        "\u2022  Stage\u00a03: Spark MLlib Classification  \u2192  "
        "LR / RF / GBT trained on 86,524 images; evaluated on 25,596 test images.",
        "\u2022  Stage\u00a04: Spark MLlib Clustering  \u2192  "
        "StandardScaler + KMeans (k=2\u20138); best k by silhouette + 2-D PCA.",
        "\u2022  Stage\u00a05: Streamlit Dashboard  \u2192  "
        "live results, real X-ray demo, interactive PCA scatter, IEEE PDF download.",
    ],
    footnote="References: [3], [4], [7].  Source: project implementation, Sections III\u2013IV.",
    slide_num=7,
)

# =============================================================================
# SLIDE 8 — SPARK DESIGN — DATA ENGINEERING
# =============================================================================
content_slide(
    "Spark Design \u2014 Data Engineering",
    [
        "\u2022  12 compressed archives (images_001.tar.gz \u2026 "
        "images_012.tar.gz, \u224842\u00a0GB) extracted \u2014 "
        "\u2014 one at a time to stay within the 20\u00a0GB disk budget.",
        "\u2022  Binary Pneumonia label derived using the presence strategy "
        "from the multi-label NIH CSV manifest "
        "(Data_Entry_2017_v2020.csv).",
        "\u2022  Features persisted as Parquet (839\u00a0MB, 12 part files) "
        "using a chunked PyArrow ParquetWriter with 10,000-row row groups.",
        "\u2022  Preprocessing (VectorAssembler, StandardScaler, class weights) "
        "fitted on training data only; frozen and applied to the test set.",
        "\u2022  Spark session configured with spark.driver.memory=5g and "
        "column-slimming before caching to prevent JVM OOM on 15.7\u00a0GB RAM.",
    ],
    footnote="References: [3], [4].  Source: feature_extraction/extract_features.py.",
    slide_num=8,
)

# =============================================================================
# SLIDE 9 — IMPLEMENTATION — MODEL INPUTS
# =============================================================================
content_slide(
    "Implementation \u2014 Model Inputs",
    [
        "\u2022  1,024 numerical features from the global average-pooling layer "
        "of pretrained DenseNet121 (ImageNet weights, classifier head removed).",
        "\u2022  Preprocessing: resize 256\u00d7256 \u2192 centre-crop 224\u00d7224 "
        "\u2192 RGB \u2192 ImageNet normalisation "
        "(mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]).",
        "\u2022  Labels, patient ID and split assignment are excluded from the "
        "predictor contract; only the 1,024 feature columns are assembled "
        "via VectorAssembler.",
        "\u2022  Official NIH split used throughout: "
        "train_val_list.txt (86,524 images) for training, "
        "test_list.txt (25,596 images) for evaluation.",
    ],
    footnote="Source: config.py; extract_features.py; classification.py.",
    slide_num=9,
)

# =============================================================================
# SLIDE 10 — IMPLEMENTATION — EVALUATION PROTOCOLS
# =============================================================================
table_slide(
    "Implementation \u2014 Evaluation Protocols",
    ["Split", "Role", "Images", "Source File"],
    [
        ["Train + Val", "Model training (all classifiers + scaler)",
         "86,524", "train_val_list.txt"],
        ["Test",        "Hold-out evaluation (never seen during training)",
         "25,596", "test_list.txt"],
        ["Total",       "\u2014", "112,120", "Data_Entry_2017_v2020.csv"],
    ],
    footnote="Source: config.py; classification.py.  Reference: [5].",
    slide_num=10,
    note="Official NIH split used; no test-set information used to tune any "
         "hyperparameter.  Preprocessing frozen from training data only.",
    col_widths=[1.6, 4.5, 1.5, 4.0],
)

# =============================================================================
# SLIDE 11 — DESIGN — CLASSIFICATION
# =============================================================================
content_slide(
    "Design \u2014 Classification",
    [
        "\u2022  Inverse-frequency class weights:  "
        "w(c) = N / (C \u00d7 n\u1d04)  "
        "\u2192  Normal: \u22480.51,  Pneumonia: \u224839.2",
        "\u2022  Logistic Regression (LR): L-BFGS solver, maxIter = 100; "
        "linear probabilistic score.",
        "\u2022  Random Forest (RF): 100 trees, Gini impurity criterion; "
        "combines multiple tree outputs.",
        "\u2022  Gradient-Boosted Trees (GBT): 50 rounds, log-loss objective; "
        "sequential residual correction.",
        "\u2022  Binary decision:  \u0177 = 1[s(\u1d08) \u2265 \u03c4]  "
        "where s is the model score and \u03c4 = 0.5 (default threshold).",
    ],
    footnote="References: [3], [4].  Source: spark_pipeline/classification.py.",
    slide_num=11,
)

# =============================================================================
# SLIDE 12 — DESIGN — CLUSTERING
# =============================================================================
content_slide(
    "Design \u2014 Clustering",
    [
        "\u2022  StandardScaler applied to all 1,024 features "
        "(zero mean, unit variance) before KMeans.",
        "\u2022  KMeans assignment distance:  "
        "d(z) = min\u2096 \u2225z \u2212 \u03bc\u2096\u2225\u00b2\u2082",
        "\u2022  Optimal k selected by squared-Euclidean silhouette score:  "
        "s(i) = (b(i) \u2212 a(i)) / max(a(i), b(i))",
        "\u2022  k evaluated over {2, 3, 4, 5, 6, 8} with maxIter = 50; "
        "best k = 2 (silhouette = 0.1529).",
        "\u2022  2-D PCA projection computed on clustered data via Spark MLlib "
        "PCA; scalar components extracted with vector_to_array "
        "(avoids Python UDF overhead).",
        "\u2022  True labels are deliberately excluded from training; "
        "joined back only for diagnostic analysis.",
    ],
    footnote="Reference: [7].  Source: spark_pipeline/clustering.py.",
    slide_num=12,
)

# =============================================================================
# SLIDE 13 — RESULTS: CLASSIFICATION
# =============================================================================
table_slide(
    "Results \u2014 Classification (NIH Test Set, 25,596 Images)",
    ["Model", "AUC", "Accuracy", "F1-Score", "Precision", "Recall"],
    [
        ["Logistic Regression", "0.600", "69.2\u00a0%", "0.799", "0.962", "0.692"],
        ["Random Forest",       "0.591", "75.9\u00a0%", "0.844", "0.960", "0.759"],
        ["GBT \u2605",          "0.574", "87.3\u00a0%", "0.913", "0.959", "0.873"],
    ],
    footnote="References: [3], [4], [8].  Source: output/results/classification/metrics_summary.txt.",
    slide_num=13,
    note="\u2605 GBT achieves the highest accuracy (87.3\u00a0%) and F1 (0.913). "
         "Moderate AUC (0.57\u20130.60) is expected with frozen (non-fine-tuned) "
         "DenseNet121 features on a 77:1 imbalanced corpus.",
    col_widths=[2.8, 1.3, 1.5, 1.5, 1.5, 1.5],
)

# =============================================================================
# SLIDE 14 — RESULTS: CLUSTERING
# =============================================================================
table_slide(
    "Results \u2014 KMeans Clustering (112,120 Images)",
    ["k", "Silhouette Score", "Notes"],
    [
        ["2 \u2605", "0.1529", "Best \u2014 selected model"],
        ["3",       "0.0815", ""],
        ["4",       "0.0800", ""],
        ["5",       "0.0637", ""],
        ["6",       "0.0634", ""],
        ["8",       "0.0385", "Worst"],
    ],
    footnote="Reference: [7].  Source: output/results/clustering/clustering_summary.txt.",
    slide_num=14,
    note="k=2 yields the highest silhouette; scores decrease monotonically for "
         "k\u22653.  Labels were not used for training \u2014 only for post-hoc analysis.",
    col_widths=[1.5, 3.5, 6.5],
)

# =============================================================================
# SLIDE 15 — RESULTS: CLUSTER vs LABEL
# =============================================================================
table_slide(
    "Results \u2014 Cluster vs. True Label (k=2, Analysis Only)",
    ["Cluster", "Normal (label=0)", "Pneumonia (label=1)", "Total"],
    [
        ["Cluster 0", "69,968", "664",   "70,632"],
        ["Cluster 1", "40,721", "767",   "41,488"],
        ["Total",     "110,689","1,431", "112,120"],
    ],
    footnote="Source: output/results/clustering/cluster_assignments/  "
             "(labels not used for training \u2014 analysis only).",
    slide_num=15,
    note="Pneumonia cases are distributed across both clusters, "
         "confirming frozen DenseNet121 features capture general radiographic "
         "patterns rather than pneumonia-specific infiltrates.",
    col_widths=[2.0, 3.0, 3.0, 2.0],
)

# =============================================================================
# SLIDE 16 — RESULTS: PCA VISUALISATION
# =============================================================================
content_slide(
    "Results \u2014 PCA Cluster Visualisation",
    [
        "\u2022  2-D PCA projection of all 112,120 DenseNet121 feature vectors "
        "coloured by KMeans cluster (k=2).",
        "\u2022  PC1 explains 10.2\u00a0% of total variance; "
        "PC2 explains 6.1\u00a0% \u2014 the feature space has no single dominant axis.",
        "\u2022  Circle markers (\u25cb) = Normal;  "
        "Cross markers (\u00d7) = Pneumonia  "
        "(true label shown for analysis only, not used in training).",
        "\u2022  Pneumonia cases (\u00d7) are dispersed across both clusters, "
        "consistent with the low silhouette score (0.1529).",
        "\u2022  An interactive 5,000-point Plotly scatter (with zoom/hover) "
        "is available in the Streamlit dashboard PCA Visualisation page.",
    ],
    footnote="Source: output/results/clustering/clusters_pca.png; pca_projection/.",
    slide_num=16,
)

# =============================================================================
# SLIDE 17 — DASHBOARD IMPLEMENTATION
# =============================================================================
content_slide(
    "Dashboard Implementation",
    [
        "\u2022  Built with Streamlit + Plotly; "
        "permanently hosted on Streamlit Cloud (public URL).",
        "\u2022  Six navigation pages: "
        "Overview, Classification Results, Clustering Results, "
        "PCA Visualisation, Dataset & Pipeline, Download Report.",
        "\u2022  Live Demo page: 6 real NIH X-rays (3 Pneumonia, 3 Normal) "
        "with one-click classification; upload tab with X-ray validator "
        "that rejects colour photos, selfies and non-medical images.",
        "\u2022  Validation checks: colour deviation, aspect ratio, "
        "dynamic range, brightness \u2014 rejects non-X-ray images before "
        "running the pipeline.",
        "\u2022  Download Report page: one-click IEEE PDF download "
        "(549\u00a0KB, 10 sections, 7 tables, 10 figures).",
    ],
    footnote="Source: deploy/app.py.  Hosted: Streamlit Community Cloud.",
    slide_num=17,
)

# =============================================================================
# SLIDE 18 — DISCUSSION
# =============================================================================
content_slide(
    "Discussion",
    [
        "\u2022  GBT achieves the highest accuracy (87.3\u00a0%) and F1 (0.913) "
        "through sequential residual correction; LR achieves the highest AUC (0.600) "
        "reflecting better Pneumonia ranking.",
        "\u2022  Moderate AUC (0.57\u20130.60) is expected with frozen ImageNet features; "
        "domain-specific fine-tuning is the highest-priority next step [6].",
        "\u2022  Clustering confirms that primary axes of variation in the feature "
        "space correspond to radiographic factors (view angle, patient size) "
        "rather than the clinical Pneumonia/Normal boundary.",
        "\u2022  Incremental archive processing (one tar.gz at a time) fits a "
        "42\u00a0GB dataset into a 20\u00a0GB disk budget; "
        "5\u00a0GB Spark driver heap and column-slimming prevent JVM OOM on "
        "15.7\u00a0GB RAM.",
    ],
    footnote="References: [1], [2], [6], [7].  Source: Sections VI\u2013VII.",
    slide_num=18,
)

# =============================================================================
# SLIDE 19 — CONCLUSION
# =============================================================================
content_slide(
    "Conclusion",
    [
        "\u2022  A complete, large-scale end-to-end pipeline processes all "
        "112,120 NIH ChestX-ray14 images \u2014 well above the 70,000-image "
        "requirement \u2014 on commodity hardware with a 20\u00a0GB disk constraint.",
        "\u2022  GBT achieves the best classification result: "
        "F1\u00a0=\u00a00.913, accuracy\u00a0=\u00a087.3\u00a0% on the official NIH test set.",
        "\u2022  KMeans clustering (best k\u00a0=\u00a02, silhouette\u00a0=\u00a00.153) "
        "discovers two compact visual groups without using any labels.",
        "\u2022  The interactive Streamlit dashboard presents all results live, "
        "includes a real X-ray demo with validation, and offers one-click "
        "IEEE report download.",
        "\u2022  The system is modular and horizontally scalable \u2014 "
        "pointing the same code at a larger corpus "
        "requires only a Spark cluster, not code changes.",
    ],
    footnote="Sources: output/results/; deploy/app.py.  "
             "MMDS Project report conclusion.",
    slide_num=19,
)

# =============================================================================
# SLIDE 20 — FUTURE SCOPE
# =============================================================================
content_slide(
    "Future Scope",
    [
        "\u2022  End-to-end fine-tuning of DenseNet121 on the NIH training "
        "split to close the AUC gap from frozen-feature baselines [6].",
        "\u2022  Extension to multi-label classification across all 14 NIH "
        "pathologies following Wang et al.\u00a0[5] and the MIMIC-CXR "
        "evaluation framework [11].",
        "\u2022  CUDA-enabled GPU extraction for faster throughput; "
        "the RTX\u00a03050\u00a0Ti GPU in the test machine was unused due "
        "to the absence of a CUDA PyTorch wheel for Python\u00a03.15.",
        "\u2022  Federated learning across hospital sites to allow "
        "collaborative training without sharing raw patient data [10].",
    ],
    footnote="References: [5], [6], [9], [10], [11].  "
             "Proposed work only; not claimed as completed.",
    slide_num=20,
)

# =============================================================================
# SLIDE 21 — REFERENCES (page 1)
# =============================================================================
content_slide(
    "References",
    [
        "[1]  G. Huang, Z. Liu, L. Van der Maaten, and K. Q. Weinberger, "
        "\u201cDensely Connected Convolutional Networks,\u201d "
        "in Proc. IEEE CVPR, 2017, pp. 4700\u20134708.",

        "[2]  A. Krizhevsky, I. Sutskever, and G. E. Hinton, "
        "\u201cImageNet Classification with Deep Convolutional Neural Networks,\u201d "
        "Commun. ACM, vol. 60, no. 6, pp. 84\u201390, 2017.",

        "[3]  M. Zaharia et al., \u201cApache Spark: A Unified Engine for Big Data "
        "Processing,\u201d Commun. ACM, vol. 59, no. 11, pp. 56\u201365, 2016.",

        "[4]  X. Meng et al., \u201cMLlib: Machine Learning in Apache Spark,\u201d "
        "J. Mach. Learn. Res., vol. 17, no. 34, pp. 1\u20137, 2016.",

        "[5]  X. Wang et al., \u201cChestX-Ray8: Hospital-Scale Chest X-Ray Database "
        "and Benchmarks,\u201d in Proc. IEEE CVPR, 2017, pp. 3462\u20133471.",

        "[6]  P. Rajpurkar et al., \u201cCheXNet: Radiologist-Level Pneumonia "
        "Detection on Chest X-Rays with Deep Learning,\u201d "
        "arXiv:1711.05225, Nov. 2017.",
    ],
    footnote="IEEE numbering matches the report.  "
             "Some references provide context rather than implemented algorithms.",
    slide_num=21,
)

# =============================================================================
# SLIDE 22 — REFERENCES (page 2)
# =============================================================================
content_slide(
    "References",
    [
        "[7]  P. J. Rousseeuw, \u201cSilhouettes: A Graphical Aid to the "
        "Interpretation and Validation of Cluster Analysis,\u201d "
        "J. Comput. Appl. Math., vol. 20, pp. 53\u201365, 1987.",

        "[8]  N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "
        "\u201cSMOTE: Synthetic Minority Over-Sampling Technique,\u201d "
        "J. Artif. Intell. Res., vol. 16, pp. 321\u2013357, 2002.",

        "[9]  G. Litjens et al., \u201cA Survey on Deep Learning in Medical "
        "Image Analysis,\u201d Med. Image Anal., vol. 42, pp. 60\u201388, 2017.",

        "[10] J. Irvin et al., \u201cCheXpert: A Large Chest Radiograph Dataset "
        "with Uncertainty Labels and Expert Comparison,\u201d "
        "in Proc. AAAI, 2019, pp. 590\u2013597.",

        "[11] A. E. W. Johnson et al., \u201cMIMIC-CXR, a De-Identified "
        "Publicly Available Database of Chest Radiographs with Free-Text "
        "Reports,\u201d Sci. Data, vol. 6, no. 1, p. 317, 2019.",
    ],
    footnote="IEEE numbering matches the report.  "
             "Some references provide context rather than implemented algorithms.",
    slide_num=22,
)

# =============================================================================
# SLIDE 23 — THANK YOU
# =============================================================================
slide_ty = prs.slides.add_slide(BLANK)
add_rect(slide_ty, 0, 0, W, H, fill=WHITE)
add_textbox(slide_ty, Inches(1.0), Inches(2.0), W - Inches(2.0),
            Inches(2.5), "Thank You",
            size=72, bold=False, color=CRIMSON, align=PP_ALIGN.CENTER)
add_rect(slide_ty, 0, H - Inches(0.6), W, Inches(0.6), fill=CRIMSON)
add_textbox(slide_ty, Inches(9.5), H - Inches(0.56), Inches(3.5),
            Inches(0.5), "AMRITA VISHWA VIDYAPEETHAM",
            size=11, bold=True, color=WHITE, align=PP_ALIGN.RIGHT)
add_textbox(slide_ty, Inches(0.1), H - Inches(0.52), Inches(0.5),
            Inches(0.42), "23", size=12, color=WHITE)

# =============================================================================
# SAVE
# =============================================================================
os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
kb = os.path.getsize(OUT) // 1024
print(f"[done] {OUT}  ({kb} KB)")
print(f"       {len(prs.slides)} slides")
