"""Genere les figures haute resolution (300 DPI) et le rapport PDF academique EMSI complet."""

from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics_outputs"
CAPTURES_DIR = PROJECT_ROOT / "rapport" / "captures"
HTML_PATH = PROJECT_ROOT / "rapport" / "rapport_pro.html"
PDF_PATH = PROJECT_ROOT / "rapport" / "Rapport_Projet_BigData_EMSI.pdf"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

LOGO_EMSI = PROJECT_ROOT / "rapport" / "logo-emsi.webp"
LOGO_HONORIS = PROJECT_ROOT / "rapport" / "Honoris_United_Universities'_Logo.jpg"


def generate_charts() -> None:
    """Genere les figures analytiques et MLlib a partir des sorties Spark."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    rep_df = pd.DataFrame(json.loads((ANALYTICS_DIR / "repartition_region_cycle_milieu.json").read_text(encoding="utf-8")))
    ratio_df = pd.DataFrame(json.loads((ANALYTICS_DIR / "ratio_secondaire_provinces.json").read_text(encoding="utf-8")))
    clf_metrics = json.loads((ANALYTICS_DIR / "classification_metrics.json").read_text(encoding="utf-8"))
    clusters_payload = json.loads((ANALYTICS_DIR / "clusters_provinces.json").read_text(encoding="utf-8"))
    clusters_df = pd.DataFrame(clusters_payload["provinces"])

    # Figure 1 : Repartition globale par Cycle & Cycle x Milieu
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    cycle_agg = rep_df.groupby("CYCLE")["nb_etablissements"].sum().reindex(["Primaire", "Collegial", "Qualifiant"])
    colors_cycle = ["#007A3D", "#1E88E5", "#F59E0B"]
    _, _, autotexts = ax1.pie(
        cycle_agg.values,
        labels=cycle_agg.index,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * cycle_agg.sum() / 100)):,})".replace(",", " "),
        colors=colors_cycle,
        startangle=140,
        wedgeprops={"width": 0.48, "edgecolor": "white"},
        textprops={"fontsize": 9},
    )
    for at in autotexts:
        at.set_color("#111827")
        at.set_fontweight("bold")
    ax1.set_title("Répartition globale par Cycle (N = 10 331)", fontweight="bold", pad=12)

    piv = rep_df.pivot_table(index="CYCLE", columns="milieu", values="nb_etablissements", aggfunc="sum").reindex(
        ["Primaire", "Collegial", "Qualifiant"]
    )
    x = np.arange(len(piv.index))
    w = 0.35
    b1 = ax2.bar(x - w / 2, piv["Urbain"], width=w, label="Urbain", color="#1E88E5")
    b2 = ax2.bar(x + w / 2, piv["Rural"], width=w, label="Rural", color="#007A3D")
    ax2.set_xticks(x)
    ax2.set_xticklabels(piv.index)
    ax2.set_ylabel("Nombre d'établissements")
    ax2.set_title("Répartition Cycle × Milieu (Urbain vs Rural)", fontweight="bold", pad=12)
    ax2.legend(frameon=False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig1_cycle_milieu.png", dpi=300)
    plt.close(fig)

    # Figure 2 : Regions x Cycle & Top 12 provinces deficitaires
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.1), dpi=300)
    reg_piv = rep_df.pivot_table(index="REGION", columns="CYCLE", values="nb_etablissements", aggfunc="sum").fillna(0)
    reg_piv["total"] = reg_piv.sum(axis=1)
    reg_piv = reg_piv.sort_values("total", ascending=True)
    y = np.arange(len(reg_piv))
    ax1.barh(y, reg_piv["Primaire"], color="#007A3D", label="Primaire")
    ax1.barh(y, reg_piv["Collegial"], left=reg_piv["Primaire"], color="#1E88E5", label="Collégial")
    ax1.barh(y, reg_piv["Qualifiant"], left=reg_piv["Primaire"] + reg_piv["Collegial"], color="#F59E0B", label="Qualifiant")
    ax1.set_yticks(y)
    ax1.set_yticklabels(reg_piv.index, fontsize=8)
    ax1.set_xlabel("Nombre d'établissements")
    ax1.set_title("Distribution par Région et Cycle (16 régions)", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    top_def = ratio_df.sort_values("ratio_secondaire_primaire", ascending=True).head(12).iloc[::-1]
    y2 = np.arange(len(top_def))
    bars = ax2.barh(y2, top_def["ratio_secondaire_primaire"], color="#DC2626", alpha=0.85)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(top_def["PROVINCE"], fontsize=8.5)
    ax2.set_xlabel("Ratio Secondaire / Primaire")
    ax2.set_title("Top 12 Provinces les plus déficitaires", fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in bars:
        w_val = bar.get_width()
        ax2.annotate(f"{w_val:.3f}", (w_val + 0.005, bar.get_y() + bar.get_height() / 2), va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig2_regions_deficit.png", dpi=300)
    plt.close(fig)

    # Figure 3 : Clustering KMeans (k=3)
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=300)
    palette = {
        "Forte densite primaire & deficit secondaire": "#DC2626",
        "Provinces intermediaires equilibrees": "#1E88E5",
        "Poles urbains & fort acces secondaire": "#007A3D",
    }
    for prof, grp in clusters_df.groupby("profil_decisionnel"):
        ax.scatter(
            grp["nb_primaire"],
            grp["ratio_secondaire_primaire"],
            s=grp["total_etab"] * 1.1,
            color=palette.get(prof, "#6B7280"),
            alpha=0.78,
            edgecolors="white",
            linewidth=0.8,
            label=f"{prof} ({len(grp)} prov.)",
        )
    highlights = ["Chichaoua", "Al Haouz", "Ain Chok", "Skhirate Temara", "Casablanca Anfa", "Agadir Ida Outanane"]
    for _, row in clusters_df[clusters_df["PROVINCE"].isin(highlights)].iterrows():
        ax.annotate(
            row["PROVINCE"],
            (row["nb_primaire"], row["ratio_secondaire_primaire"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xlabel("Nombre d'écoles primaires par province")
    ax.set_ylabel("Ratio d'accès au secondaire (Collégial + Qualifiant) / Primaire")
    ax.set_title(
        f"Segmentation K-Means des 82 provinces (k = 3, Score Silhouette = {clusters_payload['silhouette_score']:.4f})",
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=True, facecolor="#F9FAFB", edgecolor="#E5E7EB", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig3_kmeans_clusters.png", dpi=300)
    plt.close(fig)

    # Figure 4 : Matrice de confusion RandomForestClassifier
    cm = np.array(clf_metrics["confusion_matrix"])
    labels = clf_metrics["labels"]
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300)
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Cycle prédit", fontweight="bold")
    ax.set_ylabel("Cycle réel", fontweight="bold")
    ax.set_title(
        f"Matrice de confusion RandomForest\n(Accuracy = {clf_metrics['accuracy']*100:.2f}% | Weighted F1 = {clf_metrics['weighted_f1']*100:.2f}%)",
        fontweight="bold",
        pad=10,
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#111827",
                fontweight="bold",
                fontsize=11,
            )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig4_confusion_matrix.png", dpi=300)
    plt.close(fig)


def build_html_report() -> None:
    """Construit un rapport academique complet (page de garde, remerciements, abstract, chapitres)."""
    emsi_logo_uri = LOGO_EMSI.resolve().as_uri()
    honoris_logo_uri = LOGO_HONORIS.resolve().as_uri()

    fig1_uri = (CAPTURES_DIR / "fig1_cycle_milieu.png").resolve().as_uri()
    fig2_uri = (CAPTURES_DIR / "fig2_regions_deficit.png").resolve().as_uri()
    fig4_uri = (CAPTURES_DIR / "fig4_confusion_matrix.png").resolve().as_uri()
    ui_tab1_uri = (CAPTURES_DIR / "ui_tab1_streaming.png").resolve().as_uri()
    ui_tab2_uri = (CAPTURES_DIR / "ui_tab2_sql.png").resolve().as_uri()
    ui_tab3_km_uri = (CAPTURES_DIR / "ui_tab3_kmeans.png").resolve().as_uri()
    ui_tab3_sim_uri = (CAPTURES_DIR / "ui_tab3_simulator.png").resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport de Projet - Processus Décisionnel Big Data (EMSI)</title>
<style>
  @page {{
    size: A4;
    margin: 23mm 18mm 22mm 18mm;
    @top-left {{
      content: "EMSI — Filière Intelligence Artificielle & Data";
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #6B7280;
      border-bottom: 0.5pt solid #D1D5DB;
      padding-bottom: 3pt;
    }}
    @top-right {{
      content: "Processus Décisionnel Big Data";
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #007A3D;
      font-weight: 600;
      border-bottom: 0.5pt solid #D1D5DB;
      padding-bottom: 3pt;
    }}
    @bottom-left {{
      content: "Mokadami Zouhair & Mhamdi Alaoui Hamza — Année 2026/2027";
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #6B7280;
    }}
    @bottom-right {{
      content: "Page " counter(page) " / " counter(pages);
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #374151;
      font-weight: 600;
    }}
  }}
  @page :first {{
    margin: 15mm 18mm 15mm 18mm;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    color: #1F2937;
    line-height: 1.6;
    font-size: 10.5pt;
    margin: 0;
    padding: 0;
  }}
  h1, h2, h3, .sans, .toc-box, table, .kpi-grid, .figure-caption {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  }}

  /* PAGE DE GARDE */
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 262mm;
    text-align: center;
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  }}
  .cover-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    width: 100%;
    padding-bottom: 8mm;
    border-bottom: 1.5pt solid #007A3D;
  }}
  .logo-left {{
    text-align: left;
  }}
  .logo-left img {{
    height: 70px;
    width: auto;
    object-fit: contain;
  }}
  .logo-right {{
    text-align: right;
  }}
  .logo-right img {{
    height: 62px;
    width: auto;
    object-fit: contain;
  }}

  .cover-center {{
    margin: auto 0;
    padding: 6mm 0;
  }}
  .school-name {{
    font-size: 14.5pt;
    font-weight: 700;
    color: #111827;
    margin-bottom: 5px;
  }}
  .filiere {{
    font-size: 11pt;
    color: #374151;
    margin-bottom: 18mm;
  }}
  .report-label {{
    font-size: 21pt;
    font-weight: 800;
    color: #007A3D;
    letter-spacing: 1.2px;
    margin-bottom: 9mm;
  }}
  .project-title {{
    font-size: 18.5pt;
    font-weight: 800;
    color: #111827;
    line-height: 1.35;
    margin-bottom: 6mm;
  }}
  .project-subtitle {{
    font-size: 11.5pt;
    color: #374151;
    font-weight: 500;
    margin-bottom: 5mm;
  }}
  .module-name {{
    font-size: 11pt;
    color: #4B5563;
    margin-bottom: 20mm;
  }}
  .authors-block {{
    font-size: 11.5pt;
    color: #111827;
    line-height: 1.85;
  }}
  .cover-footer {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #111827;
    padding-top: 6mm;
    border-top: 1pt solid #E5E7EB;
  }}

  /* STRUCTURE ACADEMIQUE */
  .page-break {{
    page-break-before: always;
  }}
  h1 {{
    color: #007A3D;
    font-size: 15pt;
    border-bottom: 2px solid #007A3D;
    padding-bottom: 4px;
    margin-top: 8px;
    margin-bottom: 12px;
    page-break-after: avoid;
  }}
  h2 {{
    color: #111827;
    font-size: 12pt;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin-top: 0;
    margin-bottom: 9px;
  }}
  ul {{
    margin-top: 4px;
    margin-bottom: 10px;
    padding-left: 22px;
  }}
  li {{
    margin-bottom: 5px;
    text-align: justify;
  }}
  code {{
    font-family: "Menlo", "Consolas", monospace;
    font-size: 9pt;
    background: #F3F4F6;
    padding: 1px 4px;
    border-radius: 3px;
    color: #111827;
  }}

  .abstract-box {{
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-left: 4px solid #007A3D;
    padding: 14px 16px;
    border-radius: 4px;
    margin-bottom: 16px;
    page-break-inside: avoid;
  }}
  .abstract-title {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-weight: 700;
    color: #007A3D;
    font-size: 11pt;
    margin-bottom: 6px;
  }}
  .keywords {{
    font-size: 9.2pt;
    color: #374151;
    margin-top: 8px;
  }}

  .toc-box {{
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-left: 4px solid #007A3D;
    padding: 12px 16px;
    border-radius: 4px;
    margin-bottom: 16px;
  }}
  .toc-item {{
    display: flex;
    justify-content: space-between;
    padding: 5px 0;
    border-bottom: 1px dashed #D1D5DB;
    font-size: 9.8pt;
  }}
  .toc-item:last-child {{
    border-bottom: none;
  }}
  .toc-sub {{
    padding-left: 22px;
    font-size: 9.2pt;
    color: #374151;
  }}
  .table-caption {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 9pt;
    font-weight: 700;
    color: #1F2937;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}

  .kpi-grid {{
    display: flex;
    gap: 10px;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .kpi-card {{
    flex: 1;
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-top: 3px solid #007A3D;
    border-radius: 4px;
    padding: 10px;
    text-align: center;
  }}
  .kpi-val {{
    font-size: 14pt;
    font-weight: 800;
    color: #007A3D;
  }}
  .kpi-lbl {{
    font-size: 8.3pt;
    color: #374151;
    margin-top: 2px;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.8pt;
    page-break-inside: avoid;
  }}
  th {{
    background-color: #007A3D;
    color: #FFFFFF;
    text-align: left;
    padding: 7px 8px;
    font-weight: 700;
  }}
  td {{
    padding: 6px 8px;
    border-bottom: 1px solid #E5E7EB;
  }}
  tr:nth-child(even) td {{
    background-color: #F9FAFB;
  }}

  .figure {{
    text-align: center;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #D1D5DB;
    border-radius: 4px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
  }}
  .figure-caption {{
    font-size: 8.6pt;
    color: #4B5563;
    font-style: italic;
    margin-top: 5px;
  }}

  .callout {{
    background: #F9FAFB;
    border-left: 4px solid #007A3D;
    padding: 10px 14px;
    margin: 10px 0;
    font-size: 9.5pt;
    page-break-inside: avoid;
  }}
  pre {{
    background: #111827;
    color: #E5E7EB;
    padding: 10px 12px;
    border-radius: 4px;
    font-size: 7.8pt;
    line-height: 1.4;
    overflow-x: auto;
    white-space: pre-wrap;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE DE GARDE ==================== -->
<div class="cover-page">
  <div class="cover-header">
    <!-- Logo EMSI en haut a GAUCHE -->
    <div class="logo-left">
      <img src="{emsi_logo_uri}" alt="Logo EMSI">
    </div>
    <!-- Logo HONORIS en haut a DROITE -->
    <div class="logo-right">
      <img src="{honoris_logo_uri}" alt="Logo Honoris United Universities">
    </div>
  </div>

  <div class="cover-center">
    <div class="school-name">École Marocaine des Sciences de l'Ingénieur</div>
    <div class="filiere">Filière : Intelligence Artificielle &amp; Data (5<sup>e</sup> année)</div>

    <div class="report-label">RAPPORT DE PROJET</div>

    <div class="project-title">
      Processus Décisionnel Big Data :<br>
      Analyse et Prédiction du Réseau Scolaire Public Marocain
    </div>
    <div class="project-subtitle">
      Apache Spark (Structured Streaming, Spark SQL, Catalyst, MLlib) &amp; Dashboard Streamlit
    </div>
    <div class="module-name">Module : Processus décisionnel Big Data</div>

    <div class="authors-block">
      <strong>Réalisé par :</strong><br>
      Mokadami Zouhair<br>
      Mhamdi Alaoui Hamza
    </div>
  </div>

  <div class="cover-footer">Année universitaire : 2026–2027</div>
</div>

<!-- ==================== REMERCIEMENTS ==================== -->
<h1>Remerciements</h1>
<p>
  Nous tenons tout d'abord à exprimer notre profonde gratitude à notre professeur encadrant du module <strong>Processus décisionnel Big Data</strong> à l'<strong>École Marocaine des Sciences de l'Ingénieur (EMSI)</strong>, pour la qualité de son enseignement, ses conseils avisés tout au long des travaux pratiques et son accompagnement dans la maîtrise des architectures distribuées sous Apache Spark.
</p>
<p>
  Nos remerciements s'adressent également à l'ensemble du corps professoral et administratif de la filière <strong>Intelligence Artificielle &amp; Data</strong>, qui nous fournit les bases théoriques et techniques indispensables pour mener à bien des projets d'ingénierie à forte valeur ajoutée.
</p>
<p>
  Enfin, nous remercions nos familles et nos collègues de promotion pour leur soutien constant, leur esprit d'entraide et les échanges constructifs qui ont contribué à l'aboutissement de ce travail.
</p>

<!-- ==================== RESUME (PAGE DEDIEE) ==================== -->
<div class="page-break"></div>
<h1>Résumé</h1>

<div class="abstract-box">
  <p>
    La planification des infrastructures scolaires publiques au Maroc exige une vision consolidée et actualisée de l'offre éducative sur l'ensemble du territoire national. Ce projet met en œuvre une architecture décisionnelle Big Data de bout en bout basée sur <strong>Apache Spark 3.5.5</strong>, exploitant les données ouvertes officielles du Ministère de l'Éducation Nationale, du Préscolaire et des Sports (MENPS) issues du portail <code>data.gov.ma</code>.
  </p>
  <p>
    Après une phase d'harmonisation de <strong>10 331 établissements</strong> répartis sur <strong>16 régions</strong> et <strong>82 provinces</strong>, les données sont ingérées en temps réel simulé via <strong>Spark Structured Streaming</strong> (avec schéma strict <code>StructType</code> et <em>checkpointing</em>) vers un stockage colonnaire <strong>Parquet</strong>. La couche analytique <strong>Spark SQL</strong> permet d'évaluer le ratio d'accès au secondaire et d'établir un classement régional par fonction de fenêtre (<code>RANK() OVER</code>), tout en vérifiant les optimisations de l'engine <strong>Catalyst</strong> (<em>Column Pruning</em> et <em>Predicate Pushdown</em>).
  </p>
  <p>
    Enfin, deux modèles <strong>Spark MLlib</strong> sont entraînés : un classifieur <code>RandomForestClassifier</code> atteignant <strong>78,20 %</strong> d'exactitude pour prédire le cycle d'enseignement, et un algorithme <code>KMeans</code> (k=3, Score Silhouette de <strong>0,5121</strong>) segmentant les provinces en trois profils décisionnels. L'ensemble est restitué dans une application interactive <strong>Streamlit</strong> ainsi qu'un script prêt pour <strong>Databricks</strong>.
  </p>
  <div class="keywords"><strong>Mots-clés :</strong> Big Data, Apache Spark, Structured Streaming, Spark SQL, Catalyst, MLlib, Parquet, Aide à la décision, MENPS Maroc.</div>
</div>

<!-- ==================== ABSTRACT (PAGE DEDIEE) ==================== -->
<div class="page-break"></div>
<h1>Abstract</h1>

<div class="abstract-box">
  <p>
    Planning public school infrastructure in Morocco requires a unified, data-driven view of educational coverage across all regions and provinces. This project implements an end-to-end Big Data decision-support pipeline powered by <strong>Apache Spark 3.5.5</strong>, leveraging official open datasets published by the Ministry of National Education (MENPS) on <code>data.gov.ma</code>.
  </p>
  <p>
    Following schema harmonization of <strong>10,331 public schools</strong> spanning <strong>16 regions</strong> and <strong>82 provinces</strong>, records are ingested in simulated real time using <strong>Spark Structured Streaming</strong> (enforcing an explicit <code>StructType</code> schema and fault-tolerant checkpointing) into columnar <strong>Parquet</strong> storage. <strong>Spark SQL</strong> analytics compute secondary-school access ratios and regional rankings via window functions (<code>RANK() OVER</code>), while <strong>Catalyst</strong> physical execution plans validate <em>Column Pruning</em> and <em>Predicate Pushdown</em>.
  </p>
  <p>
    In the machine learning layer, <strong>Spark MLlib</strong> trains a <code>RandomForestClassifier</code> (<strong>78.20%</strong> accuracy) to predict the school cycle and a <code>KMeans</code> clustering model (k=3, Silhouette score <strong>0.5121</strong>) to group provinces into three actionable profiles. Results are exposed through an interactive <strong>Streamlit</strong> dashboard alongside a <strong>Databricks</strong>-ready notebook.
  </p>
  <div class="keywords"><strong>Keywords:</strong> Big Data, Apache Spark, Structured Streaming, Spark SQL, Catalyst Optimizer, MLlib, Parquet, Decision Support.</div>
</div>

<!-- ==================== TABLE DES MATIERES (PAGE DEDIEE) ==================== -->
<div class="page-break"></div>
<h1>Table des matières</h1>
<div class="toc-box">
  <div class="toc-item"><span><strong>Remerciements</strong></span><span>{{PG_REM}}</span></div>
  <div class="toc-item"><span><strong>Résumé</strong></span><span>{{PG_RES}}</span></div>
  <div class="toc-item"><span><strong>Abstract</strong></span><span>{{PG_ABS}}</span></div>
  <div class="toc-item"><span><strong>Table des matières</strong></span><span>{{PG_TDM}}</span></div>
  <div class="toc-item"><span><strong>Liste des figures</strong></span><span>{{PG_LFIG}}</span></div>
  <div class="toc-item"><span><strong>Liste des tableaux</strong></span><span>{{PG_LTAB}}</span></div>
  <div class="toc-item"><span><strong>Introduction générale</strong></span><span>{{PG_INTRO}}</span></div>
  <div class="toc-item"><span><strong>Chapitre 1 — Données Officielles &amp; Préparation ETL</strong></span><span>{{PG_CH1}}</span></div>
  <div class="toc-item toc-sub"><span>1.1 Pipeline de nettoyage et d'harmonisation</span><span>{{PG_S11}}</span></div>
  <div class="toc-item"><span><strong>Chapitre 2 — Architecture Big Data &amp; Structured Streaming</strong></span><span>{{PG_CH2}}</span></div>
  <div class="toc-item toc-sub"><span>2.1 Ingestion temps réel avec Spark Structured Streaming</span><span>{{PG_S21}}</span></div>
  <div class="toc-item"><span><strong>Chapitre 3 — Analyses Décisionnelles Spark SQL &amp; Catalyst</strong></span><span>{{PG_CH3}}</span></div>
  <div class="toc-item toc-sub"><span>3.1 Ratio d'accès au secondaire et classement régional</span><span>{{PG_S31}}</span></div>
  <div class="toc-item toc-sub"><span>3.2 Optimisation des plans d'exécution Catalyst</span><span>{{PG_S32}}</span></div>
  <div class="toc-item"><span><strong>Chapitre 4 — Modélisation Spark MLlib</strong></span><span>{{PG_CH4}}</span></div>
  <div class="toc-item toc-sub"><span>4.1 Classification supervisée du cycle (RandomForestClassifier)</span><span>{{PG_S41}}</span></div>
  <div class="toc-item toc-sub"><span>4.2 Segmentation des 82 provinces par K-Means (k = 3)</span><span>{{PG_S42}}</span></div>
  <div class="toc-item"><span><strong>Chapitre 5 — Restitution Interactive &amp; Déploiement</strong></span><span>{{PG_CH5}}</span></div>
  <div class="toc-item toc-sub"><span>5.1 Simulateur interactif MLlib en cascade</span><span>{{PG_S51}}</span></div>
  <div class="toc-item toc-sub"><span>5.2 Déploiement multi-environnements &amp; Databricks</span><span>{{PG_S52}}</span></div>
  <div class="toc-item"><span><strong>Conclusion générale &amp; Perspectives</strong></span><span>{{PG_CONC}}</span></div>
  <div class="toc-item toc-sub"><span>Limites et perspectives d'évolution</span><span>{{PG_LIM}}</span></div>
  <div class="toc-item"><span><strong>Webographie</strong></span><span>{{PG_WEB}}</span></div>
</div>

<!-- ==================== LISTE DES FIGURES (PAGE DEDIEE) ==================== -->
<div class="page-break"></div>
<h1>Liste des figures</h1>
<div class="toc-box">
  <div class="toc-item"><span><strong>Figure 1 :</strong> Architecture globale du pipeline Big Data</span><span>{{PG_F1}}</span></div>
  <div class="toc-item"><span><strong>Figure 2 :</strong> Interface Streamlit (Onglet 1) — Monitoring Structured Streaming</span><span>{{PG_F2}}</span></div>
  <div class="toc-item"><span><strong>Figure 3 :</strong> Répartition statistique par Cycle et Milieu (Urbain vs Rural)</span><span>{{PG_F3}}</span></div>
  <div class="toc-item"><span><strong>Figure 4 :</strong> Interface Streamlit (Onglet 2) — Analyse décisionnelle Spark SQL</span><span>{{PG_F4}}</span></div>
  <div class="toc-item"><span><strong>Figure 5 :</strong> Distribution régionale et Top 12 des provinces déficitaires</span><span>{{PG_F5}}</span></div>
  <div class="toc-item"><span><strong>Figure 6 :</strong> Matrice de confusion du modèle RandomForestClassifier</span><span>{{PG_F6}}</span></div>
  <div class="toc-item"><span><strong>Figure 7 :</strong> Interface Streamlit (Onglet 3) — Segmentation K-Means (k=3)</span><span>{{PG_F7}}</span></div>
  <div class="toc-item"><span><strong>Figure 8 :</strong> Simulateur interactif MLlib en cascade avec prédiction en direct</span><span>{{PG_F8}}</span></div>
</div>

<!-- ==================== LISTE DES TABLEAUX (PAGE DEDIEE) ==================== -->
<div class="page-break"></div>
<h1>Liste des tableaux</h1>
<div class="toc-box">
  <div class="toc-item"><span><strong>Tableau 1 :</strong> Inventaire des sources brutes MENPS et anomalies corrigées</span><span>{{PG_T1}}</span></div>
  <div class="toc-item"><span><strong>Tableau 2 :</strong> Top 5 des provinces les plus déficitaires en secondaire</span><span>{{PG_T2}}</span></div>
  <div class="toc-item"><span><strong>Tableau 3 :</strong> Profils décisionnels des 82 provinces issus de K-Means (k=3)</span><span>{{PG_T3}}</span></div>
</div>

<!-- ==================== INTRODUCTION GENERALE ==================== -->
<div class="page-break"></div>
<h1>Introduction générale</h1>
<p>
  À l'ère de la transformation numérique des administrations publiques, l'exploitation stratégique des données ouvertes (<em>Open Data</em>) constitue un levier majeur pour optimiser les politiques publiques. Dans le secteur de l'éducation nationale au Maroc, la répartition équitable des établissements scolaires — entre enseignement primaire, secondaire collégial et secondaire qualifiant, ainsi qu'entre zones urbaines et rurales — représente un enjeu socio-économique déterminant pour lutter contre le décrochage scolaire.
</p>
<p>
  Bien que le Ministère de l'Éducation Nationale, du Préscolaire et des Sports (<strong>MENPS</strong>) publie les listes officielles des établissements publics sur le portail national <code>data.gov.ma</code>, ces données sont diffusées sous forme de fichiers Excel distincts par cycle d'enseignement, présentant des hétérogénéités de schéma et d'encodage. Leur exploitation à des fins décisionnelles nécessite une chaîne de traitement robuste, automatisée et scalable.
</p>
<p>
  L'objectif de ce projet est de concevoir et d'implémenter un <strong>processus décisionnel Big Data complet</strong> sous <strong>Apache Spark</strong> répondant à trois problématiques principales :
</p>
<ul>
  <li><strong>Ingérer et fiabiliser en continu</strong> des flux d'établissements scolaires sans retraitement redondant ni perte de données ;</li>
  <li><strong>Mesurer les disparités territoriales</strong> d'accès au secondaire entre les 16 régions et 82 provinces via des requêtes analytiques optimisées ;</li>
  <li><strong>Fournir des modèles prédictifs et de segmentation</strong> (Machine Learning distribué) permettant de catégoriser automatiquement les établissements et d'identifier les profils de provinces prioritaires.</li>
</ul>

<div class="kpi-grid">
  <div class="kpi-card"><div class="kpi-val">10 331</div><div class="kpi-lbl">Établissements publics</div></div>
  <div class="kpi-card"><div class="kpi-val">16 / 82</div><div class="kpi-lbl">Régions / Provinces</div></div>
  <div class="kpi-card"><div class="kpi-val">78,20 %</div><div class="kpi-lbl">Accuracy RandomForest</div></div>
  <div class="kpi-card"><div class="kpi-val">0,5121</div><div class="kpi-lbl">Silhouette K-Means (k=3)</div></div>
</div>

<!-- ==================== CHAPITRE 1 ==================== -->
<div class="page-break"></div>
<h1>Chapitre 1 — Données Officielles &amp; Préparation ETL</h1>
<p>
  Les données brutes utilisées proviennent de la fiche officielle <em>« Listes des établissements scolaires publics »</em> du portail <code>data.gov.ma</code>. Elles se présentent sous forme de trois classeurs Excel (<code>.xls</code>) distincts dont les caractéristiques sont synthétisées ci-dessous.
</p>

<div class="table-caption">Tableau 1 : Inventaire des sources brutes MENPS et anomalies corrigées</div>
<table>
      <th>Fichier source (.xls)</th>
      <th>Feuille Excel</th>
      <th>Effectif</th>
      <th>Anomalie détectée</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>Primaire</strong></td><td><code>etab-ensprimaire-public-men-2.xls</code></td><td><code>EDATAETABPRIM</code></td><td>7 574</td><td>Colonne nommée <code>REGIN</code> au lieu de <code>REGION</code></td></tr>
    <tr><td><strong>Collégial</strong></td><td><code>etab-ensseccollegial-public.xls</code></td><td><code>EDATAETABCOL</code></td><td>1 753</td><td>Espaces multiples dans les libellés</td></tr>
    <tr><td><strong>Qualifiant</strong></td><td><code>etab-enssecqualifiant-public-men.xls</code></td><td><code>EDATAETABQUAL</code></td><td>1 004</td><td>Variations d'espacement autour des tirets</td></tr>
  </tbody>
</table>

<h2>1.1 Pipeline de nettoyage et d'harmonisation</h2>
<p>
  Le script <code>scripts/prepare_data.py</code> (également intégré dans le notebook Jupyter) automatise la consolidation des trois sources via <code>pandas</code> et <code>xlrd</code> :
</p>
<ul>
  <li><strong>Correction de schéma :</strong> renommage systématique de la colonne <code>REGIN</code> en <code>REGION</code> pour le fichier primaire.</li>
  <li><strong>Normalisation textuelle :</strong> passage en forme Unicode <code>NFC</code>, suppression des sauts de ligne et espaces multiples, remplacement des points-virgules internes pour garantir un export CSV propre.</li>
  <li><strong>Harmonisation géographique :</strong> uniformisation des libellés de régions et de provinces (ex. <code>Sous-Massa-Draa</code> et <code>Sous - Massa - Draa</code> unifiés), permettant d'obtenir exactement <strong>16 régions</strong> et <strong>82 provinces</strong> cohérentes.</li>
  <li><strong>Enrichissement structurel :</strong> ajout de la colonne <code>CYCLE</code> et génération d'une clé primaire unique <code>ID_ETAB</code> (<code>ETAB_00001</code> à <code>ETAB_10331</code>) avant export dans <code>data/etablissements_maroc.csv</code> (UTF-8, séparateur <code>;</code>).</li>
</ul>

<!-- ==================== CHAPITRE 2 ==================== -->
<div class="page-break"></div>
<h1>Chapitre 2 — Architecture Big Data &amp; Structured Streaming</h1>
<p>
  L'architecture technique repose sur <strong>Apache Spark 3.5.5</strong>. La <code>SparkSession</code> est configurée avec <code>spark.sql.shuffle.partitions = 8</code> (évitant la création de 200 partitions sous-utilisées lors des shuffles) et <code>spark.driver.memory = 2g</code>. Tous les traitements respectent les bonnes pratiques Spark : aucune fonction UDF Python et aucun appel à <code>.collect()</code> sur de gros volumes.
</p>

<div class="figure">
  <svg width="100%" height="120" viewBox="0 0 760 120" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
        <path d="M0,0 L0,6 L8,3 z" fill="#007A3D"/>
      </marker>
    </defs>
    <rect x="8" y="22" width="122" height="72" rx="6" fill="#F0FDF4" stroke="#007A3D" stroke-width="1.5"/>
    <text x="69" y="48" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#007A3D">1. Sources .xls</text>
    <text x="69" y="64" text-anchor="middle" font-size="8.5" fill="#374151">Fusion Pandas/xlrd</text>
    <text x="69" y="77" text-anchor="middle" font-size="8.5" fill="#374151">10 331 lignes CSV</text>

    <line x1="130" y1="58" x2="156" y2="58" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="160" y="22" width="132" height="72" rx="6" fill="#EFF6FF" stroke="#1E88E5" stroke-width="1.5"/>
    <text x="226" y="47" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#1E88E5">2. Flux Simulé</text>
    <text x="226" y="63" text-anchor="middle" font-size="8.5" fill="#374151">21 micro-lots (500 l.)</text>
    <text x="226" y="76" text-anchor="middle" font-size="8.5" fill="#374151">Structured Streaming</text>

    <line x1="292" y1="58" x2="318" y2="58" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="322" y="22" width="132" height="72" rx="6" fill="#F0FDF4" stroke="#007A3D" stroke-width="1.5"/>
    <text x="388" y="47" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#007A3D">3. Parquet &amp; Ckpt</text>
    <text x="388" y="63" text-anchor="middle" font-size="8.5" fill="#374151">Enrichissement JVM</text>
    <text x="388" y="76" text-anchor="middle" font-size="8.5" fill="#374151">has_phone, milieu</text>

    <line x1="454" y1="58" x2="480" y2="58" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="484" y="22" width="128" height="72" rx="6" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>
    <text x="548" y="47" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#B45309">4. SQL &amp; MLlib</text>
    <text x="548" y="63" text-anchor="middle" font-size="8.5" fill="#374151">Catalyst, RANK()</text>
    <text x="548" y="76" text-anchor="middle" font-size="8.5" fill="#374151">RF &amp; K-Means (k=3)</text>

    <line x1="612" y1="58" x2="638" y2="58" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="642" y="22" width="110" height="72" rx="6" fill="#F3F4F6" stroke="#374151" stroke-width="1.5"/>
    <text x="697" y="47" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#111827">5. Restitution</text>
    <text x="697" y="63" text-anchor="middle" font-size="8.5" fill="#374151">Dashboard Streamlit</text>
    <text x="697" y="76" text-anchor="middle" font-size="8.5" fill="#374151">&amp; Databricks</text>
  </svg>
  <div class="figure-caption">Figure 1 : Architecture globale du pipeline Big Data (de la donnée brute à l'aide à la décision).</div>
</div>

<h2>2.1 Ingestion temps réel avec Spark Structured Streaming</h2>
<p>
  Afin de simuler une arrivée progressive des données, <code>scripts/stream_simulator.py</code> découpe le jeu consolidé en <strong>21 micro-lots</strong> de 500 lignes déposés dans <code>data/stream_input/</code>. Le pipeline <code>spark_pipeline/streaming_etl.py</code> surveille ce répertoire via <code>spark.readStream</code> en imposant un schéma explicite <code>StructType</code> (interdiction d'utiliser <code>inferSchema</code>).
</p>
<p>
  Chaque lot est enrichi nativement en JVM via <code>pyspark.sql.functions</code> : calcul du booléen <code>has_phone</code> (<strong>8 628 / 10 331</strong> établissements joignables, soit <strong>83,52 %</strong>) et déduction du <code>milieu</code> (<code>Rural</code> si l'adresse contient <code>DOUAR</code>, <code>COMMUNE RURALE</code>, <code>C.R</code> ou <code>S/S</code>, soit <strong>3 381</strong> établissements / <strong>32,73 %</strong> ; sinon <code>Urbain</code>, soit <strong>6 950</strong> / <strong>67,27 %</strong>). Les résultats sont écrits en <strong>Parquet</strong> avec <strong>checkpointing</strong> dans <code>data/checkpoints/</code>, garantissant une ingestion incrémentale sans doublon.
</p>

<div class="figure">
  <img src="{ui_tab1_uri}" alt="Interface Streamlit Onglet 1 - Monitoring Streaming">
  <div class="figure-caption">Figure 2 : Interface Streamlit (Onglet 1) — Pilotage en direct du flux Structured Streaming et indicateurs globaux.</div>
</div>

<div class="figure">
  <img src="{fig1_uri}" alt="Répartition globale par Cycle et Milieu" style="max-width: 90%;">
  <div class="figure-caption">Figure 3 : Répartition statistique des 10 331 établissements par Cycle d'enseignement et par Milieu.</div>
</div>

<!-- ==================== CHAPITRE 3 ==================== -->
<div class="page-break"></div>
<h1>Chapitre 3 — Analyses Décisionnelles Spark SQL &amp; Catalyst</h1>
<p>
  Les données Parquet nettoyées sont chargées dans une vue temporaire SQL nommée <code>etablissements</code> (<code>spark_pipeline/analytics_sql.py</code>). Trois axes d'analyse décisionnelle ont été implémentés pour éclairer la planification scolaire territoriale.
</p>

<h2>3.1 Ratio d'accès au secondaire et classement régional</h2>
<p>
  Pour identifier les provinces en déficit d'infrastructures secondaires, nous calculons le ratio <code>(nb_collegial + nb_qualifiant) / nb_primaire</code>. Les provinces rurales affichent les ratios les plus faibles, révélant un goulot d'étranglement entre le primaire et le secondaire :
</p>

<div class="table-caption">Tableau 2 : Top 5 des provinces les plus déficitaires en secondaire</div>
<table>
      <th>Province</th>
      <th>Primaire</th>
      <th>Collégial</th>
      <th>Qualifiant</th>
      <th>Ratio Sec./Prim.</th>
      <th>% Rural</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>1</td><td>Marrakech - Tensift - Al Haouz</td><td>Chichaoua</td><td>165</td><td>17</td><td>9</td><td><strong>0.1576</strong></td><td>76,44 %</td></tr>
    <tr><td>2</td><td>Sous - Massa - Draa</td><td>Sidi ifni</td><td>72</td><td>7</td><td>5</td><td><strong>0.1667</strong></td><td>59,52 %</td></tr>
    <tr><td>3</td><td>Sous - Massa - Draa</td><td>Ouarzazate</td><td>120</td><td>16</td><td>7</td><td><strong>0.1917</strong></td><td>11,89 %</td></tr>
    <tr><td>4</td><td>Marrakech - Tensift - Al Haouz</td><td>Al Haouz</td><td>170</td><td>23</td><td>11</td><td><strong>0.2000</strong></td><td>70,59 %</td></tr>
    <tr><td>5</td><td>Tanger - Tetouan</td><td>Fahs Anjra</td><td>30</td><td>6</td><td>0</td><td><strong>0.2000</strong></td><td>55,56 %</td></tr>
  </tbody>
</table>

<p>
  En parallèle, une requête analytique basée sur la fonction de fenêtre <code>RANK() OVER (PARTITION BY REGION ORDER BY total_etab DESC)</code> hiérarchise les provinces au sein de chacune des 16 régions.
</p>

<div class="figure">
  <img src="{ui_tab2_uri}" alt="Interface Streamlit Onglet 2 - Analyse Spark SQL">
  <div class="figure-caption">Figure 4 : Interface Streamlit (Onglet 2) — Analyse décisionnelle Spark SQL, provinces déficitaires et classement régional.</div>
</div>

<div class="figure">
  <img src="{fig2_uri}" alt="Distribution régionale et Top 12 provinces déficitaires" style="max-width: 90%;">
  <div class="figure-caption">Figure 5 : Distribution régionale par cycle (16 régions) et Top 12 des provinces les plus déficitaires.</div>
</div>

<h2>3.2 Optimisation des plans d'exécution Catalyst</h2>
<p>
  L'inspection des plans physiques avec <code>.explain(mode="formatted")</code> (archivée dans <code>rapport/catalyst_plans.txt</code>) démontre le rôle de l'optimiseur <strong>Catalyst</strong> sur les fichiers Parquet :
</p>
<pre>== Physical Plan ==
* Project (4) &lt;-&gt; * Filter (3) &lt;-&gt; * ColumnarToRow (2) &lt;-&gt; Scan parquet (1)
(1) Scan parquet
Output [6]: [ID_ETAB#0, NOM_ETABLISSENTFR#1, PROVINCE#6, REGION#7, CYCLE#8, milieu#10]
PushedFilters: [EqualTo(REGION,Sous - Massa - Draa), EqualTo(milieu,Rural)]
ReadSchema: struct&lt;ID_ETAB:string,NOM_ETABLISSENTFR:string,PROVINCE:string,REGION:string,CYCLE:string,milieu:string&gt;</pre>
<div class="callout">
  <strong>Analyse Catalyst :</strong>
  <ul>
    <li><strong>Column Pruning (Élagage de colonnes) :</strong> <code>ReadSchema</code> ne charge depuis le disque que les 6 colonnes strictement requises, ignorant les libellés arabes, les adresses et l'horodatage.</li>
    <li><strong>Predicate Pushdown (Descente de prédicats) :</strong> <code>PushedFilters</code> pousse les filtres <code>REGION</code> et <code>milieu</code> directement au lecteur Parquet pour écarter les <em>row-groups</em> non pertinents avant désérialisation.</li>
    <li><strong>Shuffle &amp; Fenêtrage :</strong> le classement <code>RANK() OVER</code> s'exécute via un <code>Exchange hashpartitioning(REGION, 8)</code>, suivi d'un tri local (<code>Sort</code>) et de l'opérateur <code>Window</code>.</li>
  </ul>
</div>

<!-- ==================== CHAPITRE 4 ==================== -->
<div class="page-break"></div>
<h1>Chapitre 4 — Modélisation Spark MLlib</h1>

<h2>4.1 Classification supervisée du cycle (RandomForestClassifier)</h2>
<p>
  Afin d'automatiser la catégorisation d'un établissement dans son cycle (<code>Primaire</code>, <code>Collegial</code>, <code>Qualifiant</code>), un pipeline <strong>Spark MLlib</strong> enchaîne <code>StringIndexer</code> (avec <code>handleInvalid="keep"</code>), <code>OneHotEncoder</code>, <code>VectorAssembler</code> (incluant <code>has_phone_num</code> et les indicateurs lexicaux <code>kw_lycee</code>, <code>kw_college</code>, <code>kw_ss</code>, <code>kw_ecole</code>) et un modèle <code>RandomForestClassifier</code> (60 arbres, profondeur max 10).
</p>
<p>
  Entraîné sur <strong>8 322 établissements</strong> (80 %) et évalué sur <strong>2 009 établissements</strong> (20 %), le modèle obtient une <strong>Accuracy de 78,20 %</strong> et un <strong>Weighted F1-score de 72,16 %</strong>, avec un rappel de <strong>100 %</strong> sur la classe <code>Primaire</code> (1 475 / 1 475).
</p>

<div class="figure">
  <img src="{fig4_uri}" alt="Matrice de confusion RandomForest" style="max-width: 62%;">
  <div class="figure-caption">Figure 6 : Matrice de confusion du modèle RandomForestClassifier sur le jeu de test (N = 2 009).</div>
</div>

<h2>4.2 Segmentation des 82 provinces par K-Means (k = 3)</h2>
<p>
  Pour regrouper les territoires selon leur structure scolaire, les variables <code>nb_primaire</code>, <code>nb_collegial</code>, <code>nb_qualifiant</code> et <code>ratio_secondaire_primaire</code> sont standardisées (<code>StandardScaler</code>) puis segmentées par <code>KMeans</code> (<code>k = 3</code>). Le modèle obtient un <strong>Score Silhouette de 0,5121</strong> et dégage trois profils décisionnels exploitables :
</p>

<div class="table-caption">Tableau 3 : Profils décisionnels des 82 provinces issus de K-Means (k=3)</div>
<table>
      <th>Provinces</th>
      <th>Moy. total étab.</th>
      <th>Moy. ratio sec.</th>
      <th>Moy. % Rural</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>0</td><td><strong>Forte densité primaire &amp; déficit secondaire</strong></td><td>31</td><td>193,52</td><td>0,3905</td><td>32,12 %</td></tr>
    <tr><td>1</td><td><strong>Provinces intermédiaires équilibrées</strong></td><td>32</td><td>102,00</td><td>0,2916</td><td>38,40 %</td></tr>
    <tr><td>2</td><td><strong>Pôles urbains &amp; fort accès secondaire</strong></td><td>19</td><td>56,21</td><td>0,6799</td><td>4,42 %</td></tr>
  </tbody>
</table>

<div class="figure">
  <img src="{ui_tab3_km_uri}" alt="Interface Streamlit Onglet 3 - Clustering K-Means">
  <div class="figure-caption">Figure 7 : Interface Streamlit (Onglet 3) — Typologie K-Means des 82 provinces selon leur profil scolaire.</div>
</div>

<!-- ==================== CHAPITRE 5 ==================== -->
<div class="page-break"></div>
<h1>Chapitre 5 — Restitution Interactive &amp; Déploiement</h1>

<h2>5.1 Simulateur interactif MLlib en cascade</h2>
<p>
  L'application web <code>app/dashboard.py</code> permet aux utilisateurs non techniques d'explorer les résultats Spark SQL et de tester le modèle de classification sauvegardé (<code>models/rf_cycle_model</code>). Un sélecteur en cascade (<strong>Région &rarr; Province &rarr; Établissement</strong>) filtre dynamiquement le catalogue des établissements, détecte automatiquement le milieu (<code>Urbain</code> / <code>Rural</code>) et affiche le cycle prédit accompagné des probabilités par classe.
</p>

<div class="figure">
  <img src="{ui_tab3_sim_uri}" alt="Interface Streamlit Onglet 3 - Simulateur MLlib">
  <div class="figure-caption">Figure 8 : Simulateur interactif MLlib — Sélection en cascade et prédiction en direct avec probabilités.</div>
</div>

<h2>5.2 Déploiement multi-environnements &amp; Databricks</h2>
<p>
  Le projet est versionné sur GitHub (<code>hdi2jefu-sudo/precessusbigdata</code>) et configuré pour un déploiement immédiat dans trois environnements :
</p>
<ul>
  <li><strong>Streamlit Community Cloud :</strong> déploiement direct depuis GitHub grâce aux fichiers <code>requirements.txt</code> (incluant <code>setuptools</code> pour la compatibilité Python 3.12+) et <code>packages.txt</code> (<code>default-jre</code>).</li>
  <li><strong>Conteneurisation Docker :</strong> image autonome définie dans <code>Dockerfile</code> embarquant Python 3.11, OpenJDK et Streamlit sur le port <code>8501</code>.</li>
  <li><strong>Databricks Cloud :</strong> transposition complète du pipeline Spark (Structured Streaming, SQL, Catalyst et MLlib) au format natif Databricks dans <code>notebooks/Databricks_Version.py</code>.</li>
</ul>

<!-- ==================== CONCLUSION & WEBOGRAPHIE ==================== -->
<div class="page-break"></div>
<h1>Conclusion générale &amp; Perspectives</h1>
<p>
  Ce projet a permis de concevoir et d'exécuter de bout en bout une chaîne décisionnelle Big Data complète sous <strong>Apache Spark</strong> appliquée au réseau scolaire public marocain. En partant de fichiers hétérogènes du MENPS, nous avons démontré la capacité de <strong>Spark Structured Streaming</strong> à ingérer des micro-lots de manière incrémentale et tolérante aux pannes (Parquet + <em>checkpointing</em>), puis exploité <strong>Spark SQL</strong> et son optimiseur <strong>Catalyst</strong> pour mettre en lumière les provinces déficitaires en collèges et lycées (telles que Chichaoua, Sidi Ifni ou Al Haouz).
</p>
<p>
  Sur le plan prédictif, l'utilisation de <strong>Spark MLlib</strong> a abouti à un modèle <code>RandomForestClassifier</code> opérationnel (78,20 % d'exactitude) et à une segmentation <code>KMeans</code> pertinente des 82 provinces (Score Silhouette de 0,5121), offrant aux décideurs une base objective pour orienter les investissements éducatifs.
</p>

<h2>Limites et perspectives d'évolution</h2>
<ul>
  <li><strong>Actualisation du découpage administratif :</strong> intégrer une table de correspondance entre les 16 anciennes régions des fichiers MENPS et les 12 régions administratives actuelles.</li>
  <li><strong>Données de capacité et géolocalisation :</strong> enrichir le jeu de données avec les effectifs d'élèves, le nombre de salles et les coordonnées GPS afin de calculer la surcharge réelle et l'accessibilité géographique en milieu rural.</li>
  <li><strong>Modélisation NLP avancée :</strong> utiliser <code>Tokenizer</code>, <code>HashingTF</code> et <code>IDF</code> sur les noms français et arabes pour mieux discriminer les collèges et lycées portant des noms de personnalités.</li>
  <li><strong>Industrialisation temps réel :</strong> connecter <code>spark.readStream</code> à un broker <strong>Apache Kafka</strong> et stocker les tables analytiques sous <strong>Delta Lake</strong>.</li>
</ul>

<div class="page-break"></div>
<h1>Webographie</h1>
<ul>
  <li><strong>Portail National des Données Ouvertes (data.gov.ma) :</strong> <em>Listes des établissements scolaires publics — MENPS</em> — <a href="https://data.gov.ma/data/fr/dataset/listes-des-etablissements-scolaires-publics">https://data.gov.ma/data/fr/dataset/listes-des-etablissements-scolaires-publics</a></li>
  <li><strong>Apache Spark Documentation (v3.5.5) :</strong> <em>Structured Streaming, Spark SQL &amp; Catalyst Optimizer</em> — <a href="https://spark.apache.org/docs/3.5.5/">https://spark.apache.org/docs/3.5.5/</a></li>
  <li><strong>Apache Spark MLlib Guide :</strong> <em>ML Pipelines, Classification &amp; Clustering</em> — <a href="https://spark.apache.org/docs/3.5.5/ml-guide.html">https://spark.apache.org/docs/3.5.5/ml-guide.html</a></li>
  <li><strong>Streamlit Documentation :</strong> <em>Build &amp; Deploy Interactive Data Apps</em> — <a href="https://docs.streamlit.io/">https://docs.streamlit.io/</a></li>
</ul>

</body>
</html>
"""
    HTML_PATH.write_text(html, encoding="utf-8")


def render_pdf() -> None:
    """Convertit le HTML en PDF via Google Chrome headless."""
    if not CHROME_BIN.exists():
        raise FileNotFoundError(f"Google Chrome introuvable : {CHROME_BIN}")

    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(f"Rapport PDF genere avec succes : {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} Ko)")


def resolve_toc_page_numbers() -> None:
    """Lit le PDF genere et injecte les vrais numeros de page dans la TDM et les listes."""
    reader = PdfReader(str(PDF_PATH))
    def norm(s: str) -> str:
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        return re.sub(r"\s+", " ", s).strip().lower()

    pages_norm = [norm(page.extract_text() or "") for page in reader.pages]

    def find_page(needle: str, min_page: int = 1) -> str:
        target = norm(needle)
        for idx in range(min_page - 1, len(pages_norm)):
            if target in pages_norm[idx]:
                return str(idx + 1)
        return "—"

    # Pages preliminaires (1..7)
    tdm_page = find_page("Table des matieres", min_page=2)
    lfig_page = find_page("Liste des figures", min_page=(int(tdm_page) + 1) if tdm_page.isdigit() else 6)
    ltab_page = find_page("Liste des tableaux", min_page=(int(lfig_page) + 1) if lfig_page.isdigit() else 7)
    mapping = {
        "{PG_REM}": find_page("Remerciements", min_page=2),
        "{PG_RES}": find_page("Mots-cles :", min_page=2),
        "{PG_ABS}": find_page("Keywords:", min_page=2),
        "{PG_TDM}": tdm_page,
        "{PG_LFIG}": lfig_page,
        "{PG_LTAB}": ltab_page,
    }

    # Corps du rapport (a partir de la page suivant la Liste des tableaux)
    body_start = int(mapping["{PG_LTAB}"]) + 1 if mapping["{PG_LTAB}"].isdigit() else 8
    body_markers = {
        "{PG_INTRO}": "Introduction générale",
        "{PG_CH1}": "Chapitre 1 — Données Officielles",
        "{PG_S11}": "1.1 Pipeline de nettoyage",
        "{PG_CH2}": "Chapitre 2 — Architecture Big Data",
        "{PG_S21}": "2.1 Ingestion temps réel",
        "{PG_CH3}": "Chapitre 3 — Analyses Décisionnelles",
        "{PG_S31}": "3.1 Ratio d'accès au secondaire",
        "{PG_S32}": "3.2 Optimisation des plans",
        "{PG_CH4}": "Chapitre 4 — Modélisation Spark MLlib",
        "{PG_S41}": "4.1 Classification supervisée",
        "{PG_S42}": "4.2 Segmentation des 82 provinces",
        "{PG_CH5}": "Chapitre 5 — Restitution Interactive",
        "{PG_S51}": "5.1 Simulateur interactif",
        "{PG_S52}": "5.2 Déploiement multi-environnements",
        "{PG_CONC}": "Conclusion générale & Perspectives",
        "{PG_LIM}": "Limites et perspectives d'évolution",
        "{PG_WEB}": "Webographie",
        "{PG_F1}": "Figure 1 : Architecture globale",
        "{PG_F2}": "Figure 2 : Interface Streamlit (Onglet 1)",
        "{PG_F3}": "Figure 3 : Répartition statistique",
        "{PG_F4}": "Figure 4 : Interface Streamlit (Onglet 2)",
        "{PG_F5}": "Figure 5 : Distribution régionale",
        "{PG_F6}": "Figure 6 : Matrice de confusion",
        "{PG_F7}": "Figure 7 : Interface Streamlit (Onglet 3)",
        "{PG_F8}": "Figure 8 : Simulateur interactif MLlib",
        "{PG_T1}": "Tableau 1 : Inventaire des sources brutes",
        "{PG_T2}": "Tableau 2 : Top 5 des provinces",
        "{PG_T3}": "Tableau 3 : Profils décisionnels",
    }
    for key, marker in body_markers.items():
        mapping[key] = find_page(marker, min_page=body_start)

    html_content = HTML_PATH.read_text(encoding="utf-8")
    for placeholder, page_num in mapping.items():
        html_content = html_content.replace(placeholder, page_num)
    HTML_PATH.write_text(html_content, encoding="utf-8")
    print("Numeros de page resolus :", {k.strip("{}"): v for k, v in mapping.items()})


def main() -> None:
    generate_charts()
    build_html_report()
    render_pdf()
    resolve_toc_page_numbers()
    render_pdf()


if __name__ == "__main__":
    main()
