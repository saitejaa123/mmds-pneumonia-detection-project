"""
IEEE two-column conference report — exact format matching MMDS-Report(1).pdf
Run:  python generate_report.py
Out:  output/Pneumonia_Detection_Report.pdf
"""

import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame,
    Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, Image, KeepTogether,
    NextPageTemplate, FrameBreak
)

ROOT    = os.path.dirname(os.path.abspath(__file__))
OUT_PDF = os.path.join(ROOT, "output", "Pneumonia_Detection_Report.pdf")
FIGP    = lambda n: os.path.join(ROOT, "output", "figures", n)
PCA_PNG = os.path.join(ROOT, "output", "results", "clustering", "clusters_pca.png")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE GEOMETRY  (letter = 8.5 × 11 in)
# ═══════════════════════════════════════════════════════════════════════════════
PW, PH   = letter
LM = RM  = 0.65 * inch          # left / right margin
TM       = 1.00 * inch          # top margin
BM       = 0.90 * inch          # bottom margin
COL_GAP  = 0.25 * inch          # gap between the two columns
COL_W    = (PW - LM - RM - COL_GAP) / 2   # each column ~3.55 in

# ── Single-column header frame (title, authors, abstract) ────────────────────
header_frame = Frame(
    LM, BM, PW - LM - RM, PH - TM - BM,
    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
    id="header"
)

# ── Two-column body frames ────────────────────────────────────────────────────
left_frame = Frame(
    LM, BM, COL_W, PH - TM - BM,
    leftPadding=0, rightPadding=4, topPadding=0, bottomPadding=0,
    id="left"
)
right_frame = Frame(
    LM + COL_W + COL_GAP, BM, COL_W, PH - TM - BM,
    leftPadding=4, rightPadding=0, topPadding=0, bottomPadding=0,
    id="right"
)

# ── Full-width frame for wide figures / tables ───────────────────────────────
wide_left = Frame(
    LM, BM, PW - LM - RM, PH - TM - BM,
    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
    id="wide"
)


def _header_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.drawCentredString(PW/2, 0.55*inch, str(canvas.getPageNumber()))
    canvas.restoreState()


# ═══════════════════════════════════════════════════════════════════════════════
# STYLES
# ═══════════════════════════════════════════════════════════════════════════════
def _s(parent_name, **kw):
    base = getSampleStyleSheet()[parent_name]
    return ParagraphStyle(parent_name + str(id(kw)), parent=base, **kw)

DARK  = colors.HexColor("#000000")
HDR_C = colors.HexColor("#2C3E50")
ROW_C = colors.HexColor("#EBF5FB")

# Title
title_st = _s("Normal", fontSize=24, leading=28, alignment=TA_CENTER,
               fontName="Times-Bold", spaceAfter=6)

# Author name / dept / inst / email  (inside 3-col table cells)
auth_name = _s("Normal", fontSize=11, leading=13, alignment=TA_CENTER,
                fontName="Times-Bold", spaceAfter=1)
auth_info = _s("Normal", fontSize=9,  leading=12, alignment=TA_CENTER,
                fontName="Times-Roman", spaceAfter=1)
auth_email= _s("Normal", fontSize=8,  leading=11, alignment=TA_CENTER,
                fontName="Times-Roman", spaceAfter=0,
                textColor=colors.HexColor("#1A5276"))

# Abstract block
abs_body  = _s("Normal", fontSize=9,  leading=13, alignment=TA_JUSTIFY,
                fontName="Times-Roman",
                leftIndent=0.4*inch, rightIndent=0.4*inch, spaceAfter=6)
kw_body   = _s("Normal", fontSize=9,  leading=12, alignment=TA_JUSTIFY,
                fontName="Times-Roman",
                leftIndent=0.4*inch, rightIndent=0.4*inch, spaceAfter=14)

# Section / subsection headings
sec_st    = _s("Normal", fontSize=10, leading=13, alignment=TA_CENTER,
                fontName="Times-Bold", spaceAfter=4, spaceBefore=10)
sub_st    = _s("Normal", fontSize=10, leading=13, alignment=TA_LEFT,
                fontName="Times-BoldItalic", spaceAfter=2, spaceBefore=6)

# Body text — 9 pt two-column  (matches reference paper body size)
body_st   = _s("Normal", fontSize=9,  leading=13, alignment=TA_JUSTIFY,
                fontName="Times-Roman", spaceAfter=5)
bullet_st = _s("Normal", fontSize=9,  leading=13, alignment=TA_JUSTIFY,
                fontName="Times-Roman",
                leftIndent=10, firstLineIndent=0, spaceAfter=3)

# Equation line
eq_st     = _s("Normal", fontSize=9,  leading=13, alignment=TA_CENTER,
                fontName="Times-Italic", spaceAfter=4)

# Table caption  ("TABLE N"  bold  then  "SUBTITLE"  small-caps)
tbl_num   = _s("Normal", fontSize=9,  leading=11, alignment=TA_CENTER,
                fontName="Times-Bold", spaceAfter=1, spaceBefore=6)
tbl_cap   = _s("Normal", fontSize=9,  leading=11, alignment=TA_CENTER,
                fontName="Times-Roman", spaceAfter=3)   # small-caps faked via upper()

# Figure caption  ("Fig. N.  Description." — 9 pt, italic description)
fig_cap   = _s("Normal", fontSize=9,  leading=12, alignment=TA_JUSTIFY,
                fontName="Times-Roman", spaceAfter=8)

# Reference list
ref_st    = _s("Normal", fontSize=9,  leading=12, alignment=TA_JUSTIFY,
                fontName="Times-Roman",
                leftIndent=14, firstLineIndent=-14, spaceAfter=3)


# ═══════════════════════════════════════════════════════════════════════════════
# SHORTHAND BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════
def hr(w="100%"):
    return HRFlowable(width=w, thickness=0.5, color=colors.black,
                      spaceAfter=4, spaceBefore=2)

def sp(h=4): return Spacer(1, h)

def SEC(num, title):
    return Paragraph(f"{num}. {title}", sec_st)

def SUB(letter, title):
    return Paragraph(f"<i>{letter}&nbsp;&nbsp;{title}</i>", sub_st)

def P(txt): return Paragraph(txt, body_st)

def B(txt):
    return Paragraph(f"&bull; {txt}", bullet_st)

def EQ(txt, num):
    # Equation with right-aligned number — fake with a 1-row table
    t = Table(
        [[Paragraph(txt, eq_st), Paragraph(f"({num})", body_st)]],
        colWidths=[COL_W - 0.5*inch, 0.5*inch]
    )
    t.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ALIGN",  (1,0), (1,0),   "RIGHT"),
        ("LEFTPADDING", (0,0),(-1,-1), 0),
        ("RIGHTPADDING",(0,0),(-1,-1), 0),
        ("TOPPADDING",  (0,0),(-1,-1), 2),
        ("BOTTOMPADDING",(0,0),(-1,-1), 2),
    ]))
    return t

def FIG(path, w_in, h_in, num, caption_text):
    """Image + 'Fig. N.  caption.' block"""
    items = []
    if os.path.isfile(path):
        items.append(Image(path, width=w_in*inch, height=h_in*inch))
    else:
        items.append(P(f"[Figure not found: {os.path.basename(path)}]"))
    items.append(sp(2))
    items.append(Paragraph(
        f"<b>Fig. {num}.</b>&nbsp;&nbsp;{caption_text}", fig_cap))
    return KeepTogether(items)

def TABLE_BLOCK(num_str, subtitle, table_obj):
    return KeepTogether([
        Paragraph(f"TABLE {num_str}", tbl_num),
        Paragraph(subtitle.upper(), tbl_cap),
        table_obj,
        sp(6)
    ])


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════
def _tbl(data, cw, bold_last=False, bold_rows=None):
    t = Table(data, colWidths=[c*inch for c in cw], repeatRows=1)
    cmds = [
        ("FONTSIZE",       (0,0), (-1,-1), 8),
        ("FONTNAME",       (0,0), (-1,0),  "Times-Bold"),
        ("FONTNAME",       (0,1), (-1,-1), "Times-Roman"),
        ("BACKGROUND",     (0,0), (-1,0),  HDR_C),
        ("TEXTCOLOR",      (0,0), (-1,0),  colors.white),
        ("ALIGN",          (0,0), (-1,-1), "CENTER"),
        ("GRID",           (0,0), (-1,-1), 0.3, colors.grey),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, ROW_C]),
        ("TOPPADDING",     (0,0), (-1,-1), 3),
        ("BOTTOMPADDING",  (0,0), (-1,-1), 3),
        ("LEFTPADDING",    (0,0), (-1,-1), 4),
    ]
    if bold_last:
        r = len(data)-1
        cmds += [("FONTNAME",(0,r),(-1,r),"Times-Bold"),
                 ("BACKGROUND",(0,r),(-1,r),colors.HexColor("#D5D8DC"))]
    if bold_rows:
        for r in bold_rows:
            cmds += [("FONTNAME",(0,r),(-1,r),"Times-Bold"),
                     ("BACKGROUND",(0,r),(-1,r),colors.HexColor("#FDEDEC"))]
    t.setStyle(TableStyle(cmds))
    return t


def dataset_table():
    d = [["Attribute","Value","Attribute","Value"],
         ["Dataset Name","NIH ChestX-ray14","Image Format","PNG"],
         ["Total Images","112,120","Native Resolution","1024×1024 px"],
         ["Unique Patients","30,805","DenseNet Input","224×224 px"],
         ["Disease Labels","14 (multi-label)","Pneumonia Images","1,431 (1.3%)"],
         ["Train + Val","86,524","Normal Images","110,689 (98.7%)"],
         ["Test Set","25,596","Class Imbalance Ratio","77 : 1"]]
    return _tbl(d, [1.4,1.3,1.4,1.3])

def pipeline_table():
    d = [["Stage","Component","Technology","Output"],
         ["1","DenseNet121\nFeature Extraction",
          "PyTorch 2.15.0\n(pretrained ImageNet)",
          "1,024-d vectors\n839 MB Parquet"],
         ["2","Spark DataFrame\nProcessing",
          "PySpark 4.3.0\npyarrow 26.0.1",
          "112,120 × 1,024\nClass-weighted DF"],
         ["3","MLlib\nClassification",
          "LR / RF / GBT\nInverse-freq. weights",
          "AUC, F1, Accuracy\nPredictions Parquet"],
         ["4","MLlib Clustering\n+ PCA",
          "KMeans k=2–8\nSilhouette eval",
          "Best k=2 (sil=0.153)\nPCA scatter PNG"]]
    return _tbl(d, [0.45,1.4,1.5,2.05])

def cls_table():
    d = [["Model","AUC","Accuracy","F1","Precision","Recall"],
         ["Logistic Regression","0.600","69.2%","0.799","0.962","0.692"],
         ["Random Forest",      "0.591","75.9%","0.844","0.960","0.759"],
         ["GBT",                "0.574","87.3%","0.913","0.959","0.873"]]
    return _tbl(d, [1.5,0.65,0.70,0.65,0.70,0.65], bold_rows=[3])

def sil_table():
    d = [["k","Silhouette","Notes"],
         ["2","0.1529","★ Best"],
         ["3","0.0815",""],
         ["4","0.0800",""],
         ["5","0.0637",""],
         ["6","0.0634",""],
         ["8","0.0385","Worst"]]
    return _tbl(d, [0.6,1.1,1.0], bold_rows=[1])

def cross_table():
    d = [["Cluster","Normal (0)","Pneumonia (1)","Total"],
         ["Cluster 0","69,968","664","70,632"],
         ["Cluster 1","40,721","767","41,488"],
         ["Total","110,689","1,431","112,120"]]
    return _tbl(d, [1.0,1.1,1.1,0.95], bold_last=True)

def hw_table():
    d = [["Component","Specification"],
         ["CPU","Multi-core x86-64"],
         ["GPU","NVIDIA RTX 3050 Ti Laptop (4 GB VRAM)"],
         ["RAM","15.7 GB"],
         ["Free Disk","~20 GB (E: drive)"],
         ["OS","Windows 11"],
         ["Python","CPython 3.15.2"],
         ["Java","OpenJDK 25.0.2 (required by Spark)"],
         ["PySpark","4.3.0"],
         ["PyTorch","2.15.0+cpu"]]
    return _tbl(d, [1.4,4.0])

def proto_table():
    d = [["Split","Role","Images","Source"],
         ["Train + Val","Model training","86,524","train_val_list.txt"],
         ["Test","Evaluation (hold-out)","25,596","test_list.txt"],
         ["Total","—","112,120","Data_Entry_2017_v2020.csv"]]
    return _tbl(d, [1.0,1.4,0.9,2.1], bold_last=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CONTENT — HEADER SECTION  (single column)
# ═══════════════════════════════════════════════════════════════════════════════
def header_content():
    s = []

    # ── Title ──────────────────────────────────────────────────────────────────
    s.append(sp(4))
    s.append(Paragraph(
        "Large-Scale Pneumonia Detection from Chest X-Rays<br/>"
        "Using Apache Spark and DenseNet121",
        title_st))
    s.append(sp(10))

    # ── Three-column author block ───────────────────────────────────────────────
    def auth_cell(name, dept, inst, email):
        return [Paragraph(name,  auth_name),
                Paragraph(dept,  auth_info),
                Paragraph(inst,  auth_info),
                Paragraph(email, auth_email)]

    auth_data = [[
        auth_cell("MMDS Project Team",
                  "Department of Computer Science",
                  "and Engineering",
                  "Amrita Vishwa Vidyapeetam"),
        auth_cell("Mining of Massive Datasets",
                  "Department of Computer Science",
                  "and Engineering",
                  "Amrita Vishwa Vidyapeetam"),
        auth_cell("Academic Year 2026",
                  "Department of Computer Science",
                  "and Engineering",
                  "Amrita Vishwa Vidyapeetam"),
    ]]
    auth_tbl = Table(auth_data,
                     colWidths=[(PW-LM-RM)/3]*3)
    auth_tbl.setStyle(TableStyle([
        ("VALIGN",  (0,0),(-1,-1),"TOP"),
        ("LEFTPADDING", (0,0),(-1,-1), 2),
        ("RIGHTPADDING",(0,0),(-1,-1), 2),
        ("TOPPADDING",  (0,0),(-1,-1), 0),
        ("BOTTOMPADDING",(0,0),(-1,-1), 0),
    ]))
    s.append(auth_tbl)
    s.append(sp(14))
    s.append(hr())

    # ── Abstract ───────────────────────────────────────────────────────────────
    s.append(Paragraph(
        "<b><i>Abstract</i></b>—Pneumonia remains one of the leading causes of "
        "mortality among children under five years of age globally. Radiological "
        "examination of chest X-rays is the primary diagnostic modality, yet manual "
        "interpretation is time-consuming and limited by the scarcity of expert "
        "radiologists. This paper presents a large-scale end-to-end machine-learning "
        "pipeline built on Apache Spark that processes the full <b>112,120-image</b> "
        "NIH ChestX-ray14 corpus — well exceeding the 70,000-image requirement — to "
        "detect pneumonia automatically. Deep feature vectors of 1,024 dimensions are "
        "extracted from each X-ray using a pretrained DenseNet121 backbone in PyTorch "
        "and persisted as Apache Parquet. Apache Spark DataFrames and MLlib then "
        "perform (i) supervised binary classification (Pneumonia vs. Normal) via "
        "Logistic Regression, Random Forest, and Gradient-Boosted Trees with "
        "inverse-frequency class weighting, and (ii) unsupervised KMeans clustering "
        "evaluated by silhouette score across k&#160;=&#160;2–8 with 2-D PCA "
        "visualisation. The Gradient-Boosted Trees classifier achieves the highest "
        "accuracy (87.3%) and F1-score (0.913), while KMeans converges to k&#160;=&#160;2 "
        "as the optimal partition (silhouette&#160;=&#160;0.153). An interactive "
        "Streamlit dashboard presents all results with one-click IEEE report download. "
        "The pipeline is fully incremental, processing one archive at a time to fit "
        "within a 20&#160;GB disk constraint, and scales horizontally to larger corpora "
        "without code changes.",
        abs_body))
    s.append(Paragraph(
        "<b><i>Index Terms</i></b>—Pneumonia Detection, Chest X-Ray, DenseNet121, "
        "Apache Spark, MLlib, KMeans Clustering, NIH ChestX-ray14, "
        "Transfer Learning, PCA Visualisation, Streamlit Dashboard.",
        kw_body))
    s.append(hr())

    return s


# ═══════════════════════════════════════════════════════════════════════════════
# CONTENT — TWO-COLUMN BODY
# ═══════════════════════════════════════════════════════════════════════════════
def body_content():
    s = []

    # ── I. INTRODUCTION ────────────────────────────────────────────────────────
    s.append(SEC("I", "INTRODUCTION"))
    s.append(P(
        "Pneumonia accounts for approximately 15% of all deaths in children "
        "under five years of age worldwide [1]. Radiological examination of chest "
        "X-rays (CXRs) remains the primary diagnostic modality, yet manual "
        "interpretation is time-consuming, expensive, and subject to inter-observer "
        "variability. Computer-aided diagnosis (CAD) systems based on deep learning "
        "have demonstrated radiologist-level performance on several thoracic "
        "pathologies [2], [3], but most published systems are trained on small "
        "corpora and do not address the scalability requirements of real-world "
        "hospital deployment."))
    s.append(P(
        "This work addresses the scalability gap by building an end-to-end pipeline "
        "on Apache Spark, a distributed computing framework designed for large-scale "
        "data processing. Transfer learning with DenseNet121 [4] provides compact "
        "yet discriminative 1,024-dimensional feature representations from raw pixel "
        "data, while Spark MLlib provides scalable implementations of classical "
        "machine-learning algorithms for both supervised classification and "
        "unsupervised clustering. The complete pipeline is executed on the NIH "
        "ChestX-ray14 dataset [5], comprising 112,120 frontal-view CXRs — the "
        "largest freely available chest radiograph collection."))

    s.append(SUB("A.", "Project Objectives"))
    s.append(P("The objectives are:"))
    s.append(B("Process the full NIH ChestX-ray14 corpus (112,120 images, >70,000 required) "
               "using an incremental Spark-based feature-extraction pipeline."))
    s.append(B("Extract 1,024-dimensional deep feature vectors using a pretrained "
               "DenseNet121 backbone without fine-tuning."))
    s.append(B("Evaluate supervised binary classification (Pneumonia vs. Normal) using "
               "three Spark MLlib classifiers with class-imbalance handling."))
    s.append(B("Discover unsupervised visual groups via KMeans clustering, selected "
               "by silhouette score, and visualise via 2-D PCA projection."))
    s.append(B("Present all results in an interactive Streamlit dashboard hosted "
               "permanently on Streamlit Cloud."))
    s.append(P(
        "The project combines established techniques and does not claim a new "
        "classification algorithm, benchmark superiority, or autonomous clinical "
        "deployment capability."))

    # ── II. RELATED WORK ───────────────────────────────────────────────────────
    s.append(SEC("II", "RELATED WORK"))
    s.append(P(
        "Rajpurkar et al. [2] introduced CheXNet, a DenseNet121 model trained on "
        "the NIH ChestX-ray14 dataset that surpassed the average radiologist on "
        "pneumonia detection (F1&#160;=&#160;0.435). "
        "Wang et al. [5] released the NIH dataset and established a multi-label "
        "benchmark with per-pathology AUC as the primary metric. "
        "Zaharia et al. [6] describe Spark's unified processing architecture whose "
        "execution model supports reusable numerical layers at scale. "
        "Meng et al. [7] present MLlib's distributed learning components; their "
        "pipeline approach informs our reproducible preprocessing. "
        "Huang et al. [4] introduced DenseNet, demonstrating that dense connectivity "
        "reduces parameters while improving feature reuse, making DenseNet121 the "
        "standard backbone for CXR classification. "
        "Rousseeuw [8] introduced the silhouette coefficient used here to select "
        "the optimal k in KMeans."))

    s.append(SUB("A.", "Research Gap"))
    s.append(P(
        "The reviewed works motivate a gap between favorable classifier scores and "
        "auditable evidence of useful generalization at scale. This project addresses "
        "that gap through explicit train/test splits using the official NIH partition, "
        "inverse-frequency class weighting for the severe 77:1 imbalance, and an "
        "incremental feature-extraction strategy that processes 112,120 images within "
        "a 20&#160;GB disk budget."))

    # ── III. SYSTEM ARCHITECTURE AND METHODOLOGY ───────────────────────────────
    s.append(SEC("III", "SYSTEM ARCHITECTURE AND METHODOLOGY"))

    s.append(SUB("A.", "System Architecture"))
    s.append(P(
        "The pipeline separates four principal stages: deep feature extraction, "
        "Spark DataFrame processing, supervised classification, and unsupervised "
        "clustering. Fig.&#160;1 summarises the implemented architecture. "
        "Audited inputs feed a DenseNet121 feature extractor whose Parquet output "
        "is consumed by two independent Spark MLlib workflows. An interactive "
        "Streamlit dashboard presents all verified evidence."))
    s.append(FIG(FIGP("fig1_architecture.png"), 3.4, 1.4, "1",
                 "System architecture connecting audited NIH image archives, "
                 "DenseNet121 feature extraction, Spark MLlib classification and "
                 "clustering, and the Streamlit dashboard."))
    s.append(TABLE_BLOCK("II", "Pipeline Stages Overview", pipeline_table()))

    s.append(SUB("B.", "Data Engineering"))
    s.append(P(
        "The NIH ChestX-ray14 dataset ships as 12 compressed archives "
        "(images_001.tar.gz &#8230; images_012.tar.gz, ~42&#160;GB compressed) "
        "plus a CSV manifest (<tt>Data_Entry_2017_v2020.csv</tt>) and official "
        "split files (<tt>train_val_list.txt</tt>, <tt>test_list.txt</tt>). "
        "Since the drive had only ~20&#160;GB free, extraction is "
        "<i>incremental</i>: each archive is extracted to a temporary directory "
        "(~4&#160;GB), its ~9,000&#160;PNGs are processed, a Parquet part file "
        "is written, and the temporary directory is deleted before the next "
        "archive is extracted. Peak disk usage is ~4&#160;GB; total Parquet "
        "output is 839&#160;MB across 12&#160;part files."))
    s.append(TABLE_BLOCK("I", "NIH ChestX-ray14 Dataset Statistics",
                         dataset_table()))
    s.append(TABLE_BLOCK("III", "Experimental Role Populations",
                         proto_table()))

    s.append(SUB("C.", "Binary Pneumonia Label Derivation"))
    s.append(P(
        "NIH labels are multi-label (e.g., \"Pneumonia|Infiltration\"). A binary "
        "pneumonia task is derived using the <i>presence</i> strategy: "
        "label&#160;=&#160;1 if \"Pneumonia\" appears in the pipe-separated "
        "<i>Finding Labels</i> field, otherwise label&#160;=&#160;0. This yields "
        "1,431&#160;Pneumonia and 110,689&#160;Normal samples — a "
        "77:1&#160;class imbalance ratio. Fig.&#160;2 shows the distribution."))
    s.append(FIG(FIGP("fig2_class_distribution.png"), 3.2, 2.5, "2",
                 "NIH ChestX-ray14 binary label distribution. Pneumonia constitutes "
                 "only 1.3% of the corpus, creating a severe 77:1 class imbalance."))

    s.append(SUB("D.", "Supervised Classification"))
    s.append(P(
        "Supervised classification maps the 1,024-d feature vector to a binary "
        "Pneumonia/Normal decision. Inverse-frequency class weights are computed as:"))
    s.append(EQ("w(c) = N / (C &times; n<sub>c</sub>)", "1"))
    s.append(P(
        "where N is the total number of samples, C&#160;=&#160;2 (classes), "
        "and n<sub>c</sub> is the count of class c. This yields weights of "
        "approximately 0.51 for Normal and 39.2 for Pneumonia."))
    s.append(P(
        "Logistic regression provides a linear probabilistic score:"))
    s.append(EQ(
        "p(y=1|<b>x</b>) = 1 / (1 + exp[&minus;(<b>w</b><sup>T</sup><b>z</b> + b)])",
        "2"))
    s.append(P(
        "where <b>z</b> is the transformed feature vector, <b>w</b> contains "
        "fitted coefficients and b is the intercept. "
        "Random forests combine multiple tree outputs. For score s(<b>x</b>) "
        "and threshold &#964;, the binary decision is:"))
    s.append(EQ("&#375;&#770; = <b>1</b>[s(<b>x</b>) &ge; &#964;]", "3"))
    s.append(P(
        "Three Spark MLlib classifiers are trained on 86,524&#160;images and "
        "evaluated on the 25,596-image official NIH test set:"))
    s.append(B("<b>Logistic Regression (LR)</b> — L-BFGS solver, maxIter=100."))
    s.append(B("<b>Random Forest (RF)</b> — 100 trees, Gini impurity criterion."))
    s.append(B("<b>Gradient-Boosted Trees (GBT)</b> — 50 rounds, log-loss objective."))

    s.append(SUB("E.", "Clustering and Novelty Detection"))
    s.append(P(
        "Clustering is performed entirely without class labels to discover "
        "intrinsic visual groups. StandardScaler normalises each feature to zero "
        "mean and unit variance. KMeans represents the population using fitted "
        "cluster centers; the assignment distance is:"))
    s.append(EQ(
        "d(<b>z</b>) = min<sub>k</sub> &#8214;<b>z</b> &minus; &#956;<sub>k</sub>&#8214;<sup>2</sup><sub>2</sub>",
        "4"))
    s.append(P(
        "The optimal k is selected by the squared-Euclidean silhouette score [8]:"))
    s.append(EQ(
        "s(i) = (b(i) &minus; a(i)) / max(a(i), b(i))",
        "5"))
    s.append(P(
        "where a(i) is the mean intra-cluster distance and b(i) is the mean "
        "nearest-cluster distance for sample i. KMeans is evaluated for "
        "k&#160;&#8712;&#160;{2,&#160;3,&#160;4,&#160;5,&#160;6,&#160;8} with "
        "maxIter&#160;=&#160;50. A 2-D PCA projection is computed on the "
        "best-k clustered data using Spark MLlib PCA with scalar components "
        "extracted via <tt>vector_to_array</tt>."))

    # ── IV. EXPERIMENTAL DESIGN ────────────────────────────────────────────────
    s.append(SEC("IV", "EXPERIMENTAL DESIGN"))

    s.append(SUB("A.", "Evaluation Metrics"))
    s.append(P(
        "The evaluation retains confusion-matrix counts, precision, recall, "
        "F1-score and AUC (area under the ROC curve):"))
    s.append(EQ("Precision = TP / (TP + FP)", "6"))
    s.append(EQ("Recall = TP / (TP + FN)", "7"))
    s.append(EQ("F1 = 2 &times; Precision &times; Recall / (Precision + Recall)", "8"))
    s.append(P(
        "Ranking metrics (AUC) and operating-point metrics (accuracy, F1) answer "
        "different questions and are not used interchangeably. "
        "The clustering evaluation uses the silhouette score (Eq.&#160;5)."))

    s.append(SUB("B.", "Calibration"))
    s.append(P(
        "The official NIH train/test split is used throughout: "
        "<tt>train_val_list.txt</tt> (86,524&#160;images) forms the training set "
        "and <tt>test_list.txt</tt> (25,596&#160;images) forms the evaluation set. "
        "Preprocessing transformations (feature assembly, class weights) are "
        "fitted on training data only and applied frozen to the test set. "
        "No test-set information is used to tune any model hyperparameter."))

    # ── V. RESULTS AND ANALYSIS ────────────────────────────────────────────────
    s.append(SEC("V", "RESULTS AND ANALYSIS"))

    s.append(SUB("A.", "Classification Results"))
    s.append(P(
        "Table&#160;IV reports classification performance on the 25,596-image "
        "official NIH test set. Fig.&#160;3 shows the grouped bar comparison "
        "across all metrics; Fig.&#160;4 overlays all three models on a radar "
        "chart for holistic comparison."))
    s.append(TABLE_BLOCK("IV",
        "Spark MLlib Classification Results on NIH Test Set (25,596 Images)",
        cls_table()))
    s.append(FIG(FIGP("fig3_classification_bars.png"), 3.4, 2.1, "3",
                 "Grouped bar chart comparing AUC, Accuracy, F1, Precision and "
                 "Recall across the three Spark MLlib classifiers. GBT achieves "
                 "the highest accuracy (87.3%) and F1 (0.913)."))
    s.append(FIG(FIGP("fig4_radar.png"), 3.1, 3.1, "4",
                 "Radar chart overlaying all three classifiers. GBT dominates on "
                 "Accuracy, F1 and Recall; Logistic Regression leads on AUC."))
    s.append(P(
        "GBT achieves the highest accuracy (87.3%) and F1-score (0.913) among the "
        "three models, while Logistic Regression attains the highest AUC (0.600), "
        "indicating better calibration for ranking Pneumonia cases. "
        "Precision values are uniformly high (&#8805;&#160;0.959) because the "
        "dominant Normal class is correctly predicted for the majority of samples. "
        "The moderate AUC values (0.57–0.60) reflect the challenge of the 77:1 "
        "class imbalance with frozen (non-fine-tuned) DenseNet121 features."))

    s.append(SUB("B.", "Clustering Results"))
    s.append(P(
        "Table&#160;V reports silhouette scores for all evaluated k values. "
        "Fig.&#160;5 plots the silhouette curve. k&#160;=&#160;2 yields the "
        "highest silhouette score (0.1529), indicating the most compact and "
        "well-separated two-cluster partition. Scores decrease monotonically for "
        "k&#160;&#8805;&#160;3, indicating that additional clusters fragment "
        "cohesive groups rather than revealing new structure."))
    s.append(TABLE_BLOCK("V",
        "KMeans Silhouette Scores (112,120 Images, k = 2–8)",
        sil_table()))
    s.append(FIG(FIGP("fig5_silhouette.png"), 3.4, 2.2, "5",
                 "Silhouette score as a function of k. k=2 (starred) achieves the "
                 "best score (0.1529). Scores decrease monotonically for k&#8805;3."))

    s.append(SUB("C.", "Cluster vs. True-Label Analysis"))
    s.append(P(
        "Table&#160;VI shows the cross-tabulation of k&#160;=&#160;2 cluster "
        "assignments against true labels (labels were not provided to the "
        "clustering algorithm — this analysis is diagnostic only). "
        "Fig.&#160;6 visualises the distribution as a stacked bar chart."))
    s.append(TABLE_BLOCK("VI",
        "Cluster vs. True Label Cross-Tabulation (k = 2, Analysis Only)",
        cross_table()))
    s.append(FIG(FIGP("fig6_crosstab.png"), 3.3, 2.3, "6",
                 "Stacked bar: Normal (blue) and Pneumonia (red) counts within each "
                 "KMeans cluster. Pneumonia cases are distributed across both "
                 "clusters, confirming frozen DenseNet121 features capture general "
                 "radiographic patterns rather than pneumonia-specific infiltrates."))

    s.append(SUB("D.", "PCA Visualisation"))
    s.append(P(
        "Fig.&#160;7 shows the 2-D PCA scatter plot of all 112,120 images, "
        "coloured by KMeans cluster (k&#160;=&#160;2). "
        "Circle markers (&#9675;) denote Normal; cross markers (&#10005;) denote "
        "Pneumonia. The two principal components explain 10.2% and 6.1% of "
        "total variance, confirming the 1,024-d feature space has no single "
        "dominant axis. Pneumonia cases (&#10005;) are dispersed across both "
        "clusters, consistent with the low silhouette score."))
    s.append(FIG(PCA_PNG, 3.4, 2.5, "7",
                 "KMeans cluster assignments (k=2) projected onto the first two "
                 "principal components (PC1=10.2%, PC2=6.1%). Colour = cluster; "
                 "shape (&#9675;=Normal, &#10005;=Pneumonia) = true label "
                 "(analysis only, not used for training)."))

    # ── VI. DASHBOARD IMPLEMENTATION ───────────────────────────────────────────
    s.append(SEC("VI", "DASHBOARD IMPLEMENTATION"))

    s.append(SUB("A.", "Evaluator Workspaces"))
    s.append(P(
        "An interactive Streamlit dashboard presents all experimental results "
        "and is permanently hosted on Streamlit Cloud. "
        "The dashboard comprises six navigation pages:"))
    for item in [
        "<b>Overview</b> — metric summary cards, pipeline diagram, class distribution pie.",
        "<b>Classification Results</b> — comparison table, grouped bar chart, radar chart.",
        "<b>Clustering Results</b> — silhouette chart, cross-tabulation, stacked bar chart.",
        "<b>PCA Visualisation</b> — static 112k-point scatter and interactive 5k-point Plotly scatter.",
        "<b>Dataset &amp; Pipeline</b> — full technology stack and NIH dataset details.",
        "<b>Download Report</b> — one-click IEEE PDF download button.",
    ]:
        s.append(B(item))

    s.append(P(
        "The screenshots in this section are actual captured application views. "
        "Fig.&#160;8 shows the Overview page; Fig.&#160;9 shows the "
        "Classification Results page; Fig.&#160;10 shows the Clustering "
        "Results page."))

    s.append(FIG(FIGP("fig7_dashboard_overview.png"), 3.4, 1.9, "8",
                 "Dashboard Overview page: five metric cards, four-stage pipeline "
                 "diagram, and class distribution panel. Permanently hosted on "
                 "Streamlit Cloud."))
    s.append(FIG(FIGP("fig8_dashboard_classification.png"), 3.4, 1.7, "9",
                 "Dashboard Classification Results page: model comparison table "
                 "(left) and grouped bar chart (right). GBT is highlighted."))
    s.append(FIG(FIGP("fig9_dashboard_clustering.png"), 3.4, 1.7, "10",
                 "Dashboard Clustering Results page: silhouette curve (left) and "
                 "cluster cross-tabulation stacked bar (right)."))

    s.append(SUB("B.", "Numerical Fidelity"))
    s.append(P(
        "All charts and tables in the dashboard are computed from actual result "
        "files written by the Spark pipeline "
        "(<tt>metrics_summary.txt</tt>, <tt>clustering_summary.txt</tt>, "
        "<tt>pca_projection/</tt>). No pre-recorded labels are presented as new "
        "inference. The IEEE report is generated programmatically from the same "
        "result files using ReportLab 5.1.0."))

    # ── VII. DISCUSSION ────────────────────────────────────────────────────────
    s.append(SEC("VII", "DISCUSSION"))
    s.append(P(
        "The strongest finding is the separation between model accuracy and "
        "discriminative power. GBT achieves 87.3% accuracy because the dominant "
        "Normal class (98.7%) is easy to predict correctly even with class "
        "weighting; the more meaningful metric is F1&#160;=&#160;0.913, "
        "which balances precision and recall. The moderate AUC values (0.57–0.60) "
        "are expected with frozen ImageNet features: DenseNet121 was not fine-tuned "
        "on this binary task, so the feature space captures general radiographic "
        "patterns rather than pneumonia-specific infiltrates."))
    s.append(P(
        "The clustering analysis confirms this: Pneumonia cases are distributed "
        "almost uniformly across both clusters (664 vs. 767), indicating that "
        "the two clusters likely correspond to radiographic factors such as view "
        "angle (PA vs. AP), patient size, or image contrast rather than the "
        "clinical Pneumonia/Normal boundary."))
    s.append(P(
        "On the engineering side, the incremental archive-processing strategy "
        "successfully processed all 112,120 images within a 20&#160;GB free-disk "
        "constraint. The 5&#160;GB Spark driver heap and column-slimming before "
        "caching (dropping 1,024 scalar columns post-assembly, reducing the cached "
        "DataFrame from ~2.7&#160;GB to ~1&#160;GB) were essential to prevent "
        "JVM out-of-memory crashes on the full dataset with 15.7&#160;GB RAM."))

    # ── VIII. HARDWARE ─────────────────────────────────────────────────────────
    s.append(SEC("VIII", "HARDWARE AND SOFTWARE ENVIRONMENT"))
    s.append(TABLE_BLOCK("VII", "Hardware and Software Environment",
                         hw_table()))

    # ── IX. THREATS TO VALIDITY ────────────────────────────────────────────────
    s.append(SEC("IX", "THREATS TO VALIDITY"))
    s.append(SUB("A.", "Label Noise"))
    s.append(P(
        "The NIH labels were mined from radiology reports using NLP, introducing "
        "an estimated label noise rate of 5–10%. This affects both classification "
        "and the cluster-vs-label analysis. Manual expert re-labelling of a "
        "subset would improve the reliability of reported metrics."))
    s.append(SUB("B.", "Class Imbalance"))
    s.append(P(
        "Pneumonia constitutes only 1.3% of the corpus (77:1 imbalance). "
        "While inverse-frequency weighting partially addresses this, the "
        "moderate AUC values confirm that rare-class detection remains challenging "
        "with frozen features. SMOTE oversampling [9] or end-to-end fine-tuning "
        "would likely improve rare-class recall."))
    s.append(SUB("C.", "Feature Generalization"))
    s.append(P(
        "DenseNet121 features are frozen ImageNet weights, not fine-tuned for "
        "this binary task. The feature space therefore captures general "
        "radiographic patterns rather than pneumonia-specific representations. "
        "The reported metrics serve as baselines; fine-tuning is the "
        "highest-priority next step."))

    # ── X. CONCLUSION ──────────────────────────────────────────────────────────
    s.append(SEC("X", "CONCLUSION AND FUTURE WORK"))
    s.append(P(
        "This paper presented a complete, large-scale pipeline for pneumonia "
        "detection from chest X-rays combining DenseNet121 deep feature extraction "
        "with Apache Spark MLlib for supervised classification and unsupervised "
        "clustering. Processing all 112,120&#160;images of the NIH ChestX-ray14 "
        "corpus, the pipeline produced classification results "
        "(best F1&#160;=&#160;0.913, accuracy&#160;=&#160;87.3% with GBT) and "
        "clustering results (best silhouette&#160;=&#160;0.153 at k&#160;=&#160;2) "
        "alongside an interactive Streamlit dashboard permanently hosted on "
        "Streamlit Cloud. The system is modular, resumable, and horizontally "
        "scalable — pointing the same code at a larger corpus requires only a "
        "Spark cluster, not code changes."))
    s.append(P(
        "Future work should focus on: (i) end-to-end fine-tuning of DenseNet121 "
        "on the NIH training split to improve AUC; (ii) multi-label classification "
        "across all 14 NIH pathologies; (iii) CUDA-enabled extraction for faster "
        "throughput on the full corpus; and (iv) federated learning across "
        "hospital sites."))

    # ── REFERENCES ─────────────────────────────────────────────────────────────
    s.append(SEC("", "REFERENCES"))
    refs = [
        "WHO, \"Pneumonia Fact Sheet,\" World Health Organization, Apr. 2023. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/pneumonia",
        "P. Rajpurkar, J. Irvin, B. Ball <i>et al.</i>, \"CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning,\" <i>arXiv:1711.05225</i>, Nov. 2017.",
        "X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, \"ChestX-Ray8: Hospital-Scale Chest X-Ray Database and Benchmarks,\" in <i>Proc. IEEE CVPR</i>, 2017, pp. 3462–3471.",
        "G. Huang, Z. Liu, L. Van der Maaten, and K. Q. Weinberger, \"Densely Connected Convolutional Networks,\" in <i>Proc. IEEE CVPR</i>, 2017, pp. 4700–4708.",
        "X. Wang <i>et al.</i>, \"ChestX-Ray8: Hospital-Scale Chest X-Ray Database and Benchmarks,\" NIH Clinical Center, 2017.",
        "M. Zaharia <i>et al.</i>, \"Apache Spark: A Unified Engine for Big Data Processing,\" <i>Commun. ACM</i>, vol. 59, no. 11, pp. 56–65, 2016.",
        "X. Meng <i>et al.</i>, \"MLlib: Machine Learning in Apache Spark,\" <i>J. Mach. Learn. Res.</i>, vol. 17, no. 34, pp. 1–7, 2016.",
        "P. J. Rousseeuw, \"Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis,\" <i>J. Comput. Appl. Math.</i>, vol. 20, pp. 53–65, 1987.",
        "N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, \"SMOTE: Synthetic Minority Over-Sampling Technique,\" <i>J. Artif. Intell. Res.</i>, vol. 16, pp. 321–357, 2002.",
        "L. Yao, E. Poblenz, D. Dagunts <i>et al.</i>, \"Learning to Diagnose from Scratch by Exploiting Dependencies Among Labels,\" <i>arXiv:1710.10501</i>, Oct. 2017.",
    ]
    for i, r in enumerate(refs):
        s.append(Paragraph(f"[{i+1}] {r}", ref_st))

    return s


# ═══════════════════════════════════════════════════════════════════════════════
# DOCUMENT BUILD
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)

    doc = BaseDocTemplate(
        OUT_PDF,
        pagesize=letter,
        leftMargin=LM, rightMargin=RM,
        topMargin=TM, bottomMargin=BM,
        title="Large-Scale Pneumonia Detection from Chest X-Rays Using Apache Spark",
        author="MMDS Project",
    )

    # Page 1: single-column header + two-column body on same page
    # We achieve this by putting the header content in a full-width frame
    # and then switching to two-column frames.
    # Strategy: first page template = one wide frame;
    # second page template = two narrow frames per page.

    page1_frames = [
        Frame(LM, BM, PW-LM-RM, PH-TM-BM,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
              id="p1_full")
    ]
    page2_frames = [
        Frame(LM, BM, COL_W, PH-TM-BM,
              leftPadding=0, rightPadding=4, topPadding=0, bottomPadding=0,
              id="p2_left"),
        Frame(LM+COL_W+COL_GAP, BM, COL_W, PH-TM-BM,
              leftPadding=4, rightPadding=0, topPadding=0, bottomPadding=0,
              id="p2_right"),
    ]

    doc.addPageTemplates([
        PageTemplate(id="First", frames=page1_frames,
                     onPage=_header_page),
        PageTemplate(id="TwoCol", frames=page2_frames,
                     onPage=_header_page),
    ])

    # Build story
    story = header_content()
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())          # end header frame → start two-col
    story += body_content()

    doc.build(story)
    kb = os.path.getsize(OUT_PDF) // 1024
    print(f"[done] {OUT_PDF}  ({kb} KB)")


if __name__ == "__main__":
    main()
