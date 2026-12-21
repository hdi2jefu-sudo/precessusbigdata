"""Genere les figures haute resolution (300 DPI) et le rapport PDF professionnel EMSI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics_outputs"
CAPTURES_DIR = PROJECT_ROOT / "rapport" / "captures"
HTML_PATH = PROJECT_ROOT / "rapport" / "rapport_pro.html"
PDF_PATH = PROJECT_ROOT / "rapport" / "Rapport_Projet_BigData_EMSI.pdf"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def generate_charts() -> None:
    """Genere les 4 figures analytiques et MLlib a partir des sorties Spark."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    rep_df = pd.DataFrame(json.loads((ANALYTICS_DIR / "repartition_region_cycle_milieu.json").read_text(encoding="utf-8")))
    ratio_df = pd.DataFrame(json.loads((ANALYTICS_DIR / "ratio_secondaire_provinces.json").read_text(encoding="utf-8")))
    clf_metrics = json.loads((ANALYTICS_DIR / "classification_metrics.json").read_text(encoding="utf-8"))
    clusters_payload = json.loads((ANALYTICS_DIR / "clusters_provinces.json").read_text(encoding="utf-8"))
    clusters_df = pd.DataFrame(clusters_payload["provinces"])

    # Figure 1 : Repartition globale par Cycle & Cycle x Milieu
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=300)
    cycle_agg = rep_df.groupby("CYCLE")["nb_etablissements"].sum().reindex(["Primaire", "Collegial", "Qualifiant"])
    colors_cycle = ["#007A3D", "#1E88E5", "#F59E0B"]
    wedges, texts, autotexts = ax1.pie(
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)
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
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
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
    # Annoter quelques provinces remarquables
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
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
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
    """Construit le rapport HTML structure avec page de garde EMSI et captures reelles."""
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
    margin: 22mm 18mm 22mm 18mm;
    @top-left {{
      content: "EMSI — Filière Intelligence Artificielle & Data";
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #6B7280;
      border-bottom: 0.5pt solid #E5E7EB;
      padding-bottom: 3pt;
    }}
    @top-right {{
      content: "Processus Décisionnel Big Data";
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #007A3D;
      font-weight: 600;
      border-bottom: 0.5pt solid #E5E7EB;
      padding-bottom: 3pt;
    }}
    @bottom-left {{
      content: "Mokadami Zouhair & Mhamdi Alaoui Hamza — 2026/2027";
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
    margin: 16mm 18mm 16mm 18mm;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    color: #1F2937;
    line-height: 1.55;
    font-size: 10.2pt;
    margin: 0;
    padding: 0;
  }}

  /* PAGE DE GARDE : HONORIS A GAUCHE, EMSI A DROITE */
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 258mm;
    text-align: center;
  }}
  .cover-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    width: 100%;
    margin-bottom: 16mm;
  }}
  .honoris-box {{
    text-align: left;
    width: 42%;
    padding-top: 4px;
  }}
  .honoris-title {{
    font-size: 17pt;
    letter-spacing: 4px;
    color: #1F2937;
    font-weight: 400;
  }}
  .honoris-sub {{
    font-size: 7.5pt;
    letter-spacing: 2.5px;
    color: #4B5563;
    border-top: 1px solid #9CA3AF;
    padding-top: 3px;
    margin-top: 3px;
    display: inline-block;
  }}
  .emsi-box {{
    text-align: right;
    width: 52%;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
  }}
  .emsi-top {{
    display: flex;
    align-items: center;
    gap: 8px;
    justify-content: flex-end;
  }}
  .emsi-text-title {{
    color: #007A3D;
    font-weight: 800;
    font-size: 9.5pt;
    line-height: 1.15;
    letter-spacing: 0.2px;
    text-align: left;
  }}
  .emsi-text-sub {{
    color: #374151;
    font-size: 6.5pt;
    margin-top: 2px;
    text-align: left;
  }}
  .emsi-badge {{
    background-color: #007A3D;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 9pt;
    padding: 5px 12px;
    margin-top: 6px;
    display: inline-block;
    border-radius: 2px;
  }}

  .cover-center {{
    margin: auto 0;
    padding: 8mm 0;
  }}
  .school-name {{
    font-size: 14.5pt;
    font-weight: 700;
    color: #111827;
    margin-bottom: 6px;
  }}
  .filiere {{
    font-size: 11pt;
    color: #374151;
    margin-bottom: 20mm;
  }}
  .report-label {{
    font-size: 20pt;
    font-weight: 800;
    color: #007A3D;
    letter-spacing: 1px;
    margin-bottom: 9mm;
  }}
  .project-title {{
    font-size: 18.5pt;
    font-weight: 800;
    color: #111827;
    line-height: 1.3;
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
    line-height: 1.8;
  }}
  .cover-footer {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #111827;
    padding-bottom: 4mm;
  }}

  /* CONTENU DU RAPPORT */
  .page-break {{
    page-break-before: always;
  }}
  h1 {{
    color: #007A3D;
    font-size: 15pt;
    border-bottom: 2px solid #007A3D;
    padding-bottom: 4px;
    margin-top: 14px;
    margin-bottom: 10px;
    page-break-after: avoid;
  }}
  h2 {{
    color: #111827;
    font-size: 12pt;
    margin-top: 12px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin-top: 0;
    margin-bottom: 8px;
  }}
  ul {{
    margin-top: 4px;
    margin-bottom: 10px;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
  }}
  .toc-box {{
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-left: 4px solid #007A3D;
    padding: 14px 18px;
    border-radius: 4px;
    margin-top: 10px;
    margin-bottom: 16px;
  }}
  .toc-item {{
    display: flex;
    justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px dashed #D1D5DB;
    font-size: 10.2pt;
  }}
  .toc-item:last-child {{
    border-bottom: none;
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
    font-size: 14.5pt;
    font-weight: 800;
    color: #007A3D;
  }}
  .kpi-lbl {{
    font-size: 8.5pt;
    color: #374151;
    margin-top: 2px;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 9pt;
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
    border-radius: 5px;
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
    font-size: 9.6pt;
    page-break-inside: avoid;
  }}
  pre {{
    background: #111827;
    color: #E5E7EB;
    padding: 10px 12px;
    border-radius: 4px;
    font-size: 8pt;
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
    <!-- Logo HONORIS en haut a gauche -->
    <div class="honoris-box">
      <div class="honoris-title">HON<span style="color:#C8102E;">&#9737;</span>RIS</div>
      <div class="honoris-sub">UNITED UNIVERSITIES</div>
    </div>

    <!-- Logo EMSI en haut a droite -->
    <div class="emsi-box">
      <div class="emsi-top">
        <svg width="36" height="36" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">
          <rect x="2" y="18" width="6" height="18" fill="#007A3D"/>
          <rect x="11" y="10" width="6" height="26" fill="#007A3D"/>
          <rect x="20" y="14" width="6" height="22" fill="#007A3D"/>
          <rect x="29" y="6" width="6" height="30" fill="#007A3D"/>
          <circle cx="5" cy="13" r="3" fill="#007A3D"/>
          <circle cx="14" cy="5" r="3" fill="#007A3D"/>
          <circle cx="23" cy="9" r="3" fill="#007A3D"/>
        </svg>
        <div>
          <div class="emsi-text-title">ECOLE MAROCAINE DES<br>SCIENCES DE L'INGENIEUR</div>
          <div class="emsi-text-sub">Membre de <strong>HONORIS</strong> UNITED UNIVERSITIES</div>
        </div>
      </div>
      <div class="emsi-badge">Ecole Reconnue par l'Etat</div>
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

<!-- ==================== SOMMAIRE & PARTIE 1 ==================== -->
<h1>Sommaire</h1>
<div class="toc-box">
  <div class="toc-item"><span><strong>1. Contexte, Données Officielles &amp; Problématique</strong></span><span>Chapitre 1</span></div>
  <div class="toc-item"><span><strong>2. Architecture Technique &amp; Spark Structured Streaming</strong></span><span>Chapitre 2</span></div>
  <div class="toc-item"><span><strong>3. Analyses Décisionnelles Spark SQL &amp; Plans Catalyst</strong></span><span>Chapitre 3</span></div>
  <div class="toc-item"><span><strong>4. Modélisation Spark MLlib (Classification &amp; K-Means)</strong></span><span>Chapitre 4</span></div>
  <div class="toc-item"><span><strong>5. Application Interactive, Déploiement &amp; Perspectives</strong></span><span>Chapitre 5</span></div>
</div>

<div class="kpi-grid">
  <div class="kpi-card"><div class="kpi-val">10 331</div><div class="kpi-lbl">Établissements publics</div></div>
  <div class="kpi-card"><div class="kpi-val">16 / 82</div><div class="kpi-lbl">Régions / Provinces</div></div>
  <div class="kpi-card"><div class="kpi-val">78,20 %</div><div class="kpi-lbl">Accuracy RandomForest</div></div>
  <div class="kpi-card"><div class="kpi-val">0,5121</div><div class="kpi-lbl">Silhouette K-Means (k=3)</div></div>
</div>

<h1>1. Contexte, Données Officielles &amp; Problématique</h1>
<p>
  Dans le cadre du module <strong>Processus décisionnel Big Data</strong> (5<sup>e</sup> année IA &amp; Data à l'EMSI), ce projet conçoit et déploie une chaîne décisionnelle complète sous <strong>Apache Spark 3.5.5</strong> appliquée au référentiel officiel des établissements scolaires publics du Maroc (<strong>MENPS</strong>), publié sur le portail national des données ouvertes <code>data.gov.ma</code>.
</p>
<h2>1.1 Sources brutes et harmonisation du schéma</h2>
<ul>
  <li><strong>Cycle Primaire</strong> (<code>etab-ensprimaire-public-men-2.xls</code>, feuille <code>EDATAETABPRIM</code>) : <strong>7 574</strong> établissements. Anomalie identifiée et corrigée : la colonne région était orthographiée <code>REGIN</code> au lieu de <code>REGION</code>.</li>
  <li><strong>Secondaire Collégial</strong> (<code>etab-ensseccollegial-public.xls</code>, feuille <code>EDATAETABCOL</code>) : <strong>1 753</strong> établissements.</li>
  <li><strong>Secondaire Qualifiant</strong> (<code>etab-enssecqualifiant-public-men.xls</code>, feuille <code>EDATAETABQUAL</code>) : <strong>1 004</strong> établissements.</li>
</ul>
<p>
  Le module de préparation (<code>scripts/prepare_data.py</code>) fusionne les 3 classeurs via <code>pandas</code> et <code>xlrd</code>, corrige <code>REGIN &rarr; REGION</code>, applique une normalisation Unicode (NFC), harmonise les espaces autour des tirets géographiques (garantissant exactement <strong>16 régions</strong> et <strong>82 provinces</strong> distinctes), attribue un identifiant unique <code>ID_ETAB</code> et exporte <code>data/etablissements_maroc.csv</code> (UTF-8, séparateur <code>;</code>).
</p>

<!-- ==================== PARTIE 2 ==================== -->
<div class="page-break"></div>
<h1>2. Architecture Technique &amp; Spark Structured Streaming</h1>
<p>
  La <code>SparkSession</code> est configurée avec <code>spark.sql.shuffle.partitions = 8</code> et <code>spark.driver.memory = 2g</code>. Tous les traitements distribués reposent exclusivement sur les fonctions natives <code>pyspark.sql.functions</code> (sans UDF Python ni <code>.collect()</code> sur de gros volumes).
</p>

<div class="figure">
  <svg width="100%" height="122" viewBox="0 0 760 122" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
        <path d="M0,0 L0,6 L8,3 z" fill="#007A3D"/>
      </marker>
    </defs>
    <rect x="8" y="24" width="122" height="72" rx="6" fill="#F0FDF4" stroke="#007A3D" stroke-width="1.5"/>
    <text x="69" y="50" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#007A3D">1. Sources .xls</text>
    <text x="69" y="66" text-anchor="middle" font-size="8.5" fill="#374151">Fusion Pandas/xlrd</text>
    <text x="69" y="79" text-anchor="middle" font-size="8.5" fill="#374151">10 331 lignes CSV</text>

    <line x1="130" y1="60" x2="156" y2="60" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="160" y="24" width="132" height="72" rx="6" fill="#EFF6FF" stroke="#1E88E5" stroke-width="1.5"/>
    <text x="226" y="49" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#1E88E5">2. Flux Simulé</text>
    <text x="226" y="65" text-anchor="middle" font-size="8.5" fill="#374151">21 micro-lots (500 l.)</text>
    <text x="226" y="78" text-anchor="middle" font-size="8.5" fill="#374151">Structured Streaming</text>

    <line x1="292" y1="60" x2="318" y2="60" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="322" y="24" width="132" height="72" rx="6" fill="#F0FDF4" stroke="#007A3D" stroke-width="1.5"/>
    <text x="388" y="49" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#007A3D">3. Parquet &amp; Ckpt</text>
    <text x="388" y="65" text-anchor="middle" font-size="8.5" fill="#374151">Enrichissement JVM</text>
    <text x="388" y="78" text-anchor="middle" font-size="8.5" fill="#374151">has_phone, milieu</text>

    <line x1="454" y1="60" x2="480" y2="60" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="484" y="24" width="128" height="72" rx="6" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>
    <text x="548" y="49" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#B45309">4. SQL &amp; MLlib</text>
    <text x="548" y="65" text-anchor="middle" font-size="8.5" fill="#374151">Catalyst, RANK()</text>
    <text x="548" y="78" text-anchor="middle" font-size="8.5" fill="#374151">RF &amp; K-Means (k=3)</text>

    <line x1="612" y1="60" x2="638" y2="60" stroke="#007A3D" stroke-width="1.8" marker-end="url(#arrow)"/>

    <rect x="642" y="24" width="110" height="72" rx="6" fill="#F3F4F6" stroke="#374151" stroke-width="1.5"/>
    <text x="697" y="49" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#111827">5. Restitution</text>
    <text x="697" y="65" text-anchor="middle" font-size="8.5" fill="#374151">Dashboard Streamlit</text>
    <text x="697" y="78" text-anchor="middle" font-size="8.5" fill="#374151">&amp; Databricks</text>
  </svg>
  <div class="figure-caption">Figure 1 : Architecture globale du pipeline Big Data (de la donnée brute à l'aide à la décision).</div>
</div>

<h2>2.1 Ingestion temps réel et monitoring applicatif</h2>
<p>
  Le pipeline <code>spark_pipeline/streaming_etl.py</code> ingère les 21 micro-lots générés par <code>stream_simulator.py</code> à l'aide d'un schéma explicite <code>StructType</code>. Il enrichit chaque établissement avec <code>has_phone</code> (83,52 % de joignabilité) et <code>milieu</code> (32,73 % <code>Rural</code> contre 67,27 % <code>Urbain</code>), puis écrit en <strong>Parquet</strong> avec <strong>checkpointing</strong>.
</p>

<div class="figure">
  <img src="{ui_tab1_uri}" alt="Capture de l'interface Onglet 1 - Monitoring Streaming">
  <div class="figure-caption">Figure 2 : Capture de l'application Streamlit (Onglet 1) — Pilotage en direct du flux Structured Streaming et répartition globale.</div>
</div>

<div class="figure">
  <img src="{fig1_uri}" alt="Répartition globale par Cycle et Milieu" style="max-width: 92%;">
  <div class="figure-caption">Figure 3 : Détail statistique de la répartition des 10 331 établissements par Cycle et par Milieu.</div>
</div>

<!-- ==================== PARTIE 3 ==================== -->
<div class="page-break"></div>
<h1>3. Analyses Décisionnelles Spark SQL &amp; Plans Catalyst</h1>
<p>
  Les données Parquet sont exposées via la vue temporaire <code>etablissements</code> dans <code>spark_pipeline/analytics_sql.py</code> pour mesurer les déséquilibres territoriaux entre les 16 régions et 82 provinces.
</p>

<h2>3.1 Ratio d'accès au secondaire et classement régional</h2>
<p>
  Le ratio d'accès au secondaire par province <code>(nb_collegial + nb_qualifiant) / nb_primaire</code> met en évidence les territoires en déficit d'infrastructures secondaires :
</p>

<table>
  <thead>
    <tr>
      <th>Rang</th>
      <th>Région</th>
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

<div class="figure">
  <img src="{ui_tab2_uri}" alt="Capture de l'interface Onglet 2 - Analyse Spark SQL">
  <div class="figure-caption">Figure 4 : Capture de l'application Streamlit (Onglet 2) — Analyse décisionnelle Spark SQL, provinces déficitaires et classement RANK().</div>
</div>

<div class="figure">
  <img src="{fig2_uri}" alt="Distribution régionale et Top 12 provinces déficitaires" style="max-width: 92%;">
  <div class="figure-caption">Figure 5 : Distribution régionale par cycle (16 régions) et Top 12 des provinces les plus déficitaires.</div>
</div>

<h2>3.2 Optimisation des requêtes par Catalyst</h2>
<p>
  L'inspection de <code>.explain(mode="formatted")</code> (enregistrée dans <code>rapport/catalyst_plans.txt</code>) valide les optimisations natives sur Parquet :
</p>
<pre>== Physical Plan ==
* Project (4) &lt;-&gt; * Filter (3) &lt;-&gt; * ColumnarToRow (2) &lt;-&gt; Scan parquet (1)
(1) Scan parquet
Output [6]: [ID_ETAB#0, NOM_ETABLISSENTFR#1, PROVINCE#6, REGION#7, CYCLE#8, milieu#10]
PushedFilters: [EqualTo(REGION,Sous - Massa - Draa), EqualTo(milieu,Rural)]
ReadSchema: struct&lt;ID_ETAB:string,NOM_ETABLISSENTFR:string,PROVINCE:string,REGION:string,CYCLE:string,milieu:string&gt;</pre>
<div class="callout">
  <strong>Interprétation Catalyst :</strong> <strong>Column Pruning</strong> (<code>ReadSchema</code> ne lit que les 6 colonnes strictement nécessaires sur disque) et <strong>Predicate Pushdown</strong> (<code>PushedFilters</code> filtre les row-groups Parquet avant leur chargement en mémoire JVM). Le classement par fenêtre <code>RANK() OVER (PARTITION BY REGION ORDER BY total_etab DESC)</code> déclenche un <code>Exchange hashpartitioning(REGION, 8)</code> suivi d'un tri local et de l'opérateur <code>Window</code>.
</div>

<!-- ==================== PARTIE 4 ==================== -->
<div class="page-break"></div>
<h1>4. Modélisation Spark MLlib (Classification &amp; K-Means)</h1>

<h2>4.1 Classification supervisée du CYCLE (RandomForestClassifier)</h2>
<p>
  Le pipeline MLlib combine <code>StringIndexer</code> (<code>handleInvalid="keep"</code>), <code>OneHotEncoder</code>, <code>VectorAssembler</code> (incluant <code>has_phone_num</code> et les mots-clés <code>kw_lycee</code>, <code>kw_college</code>, <code>kw_ss</code>, <code>kw_ecole</code>) et <code>RandomForestClassifier</code> (60 arbres, profondeur max 10). Évalué sur <strong>2 009</strong> établissements de test (pour <strong>8 322</strong> d'entraînement) :
</p>
<ul>
  <li><strong>Accuracy globale :</strong> <strong>78,20 %</strong> (<code>0.7820</code>)</li>
  <li><strong>Weighted F1-score :</strong> <strong>72,16 %</strong> (<code>0.7216</code>)</li>
  <li><strong>Rappel sur le Primaire :</strong> <strong>100 %</strong> (1 475 / 1 475 bien classés).</li>
</ul>

<div class="figure">
  <img src="{fig4_uri}" alt="Matrice de confusion RandomForest" style="max-width: 65%;">
  <div class="figure-caption">Figure 6 : Matrice de confusion du modèle RandomForestClassifier (jeu de test, N = 2 009).</div>
</div>

<h2>4.2 Segmentation des 82 provinces (K-Means, k = 3)</h2>
<p>
  Après standardisation (<code>StandardScaler</code>), le clustering <code>KMeans</code> (<code>k = 3</code>) obtient un <strong>Score Silhouette de 0,5121</strong> et identifie trois profils territoriaux :
</p>

<table>
  <thead>
    <tr>
      <th>Cluster</th>
      <th>Profil décisionnel</th>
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
  <img src="{ui_tab3_km_uri}" alt="Capture de l'interface Onglet 3 - Clustering K-Means">
  <div class="figure-caption">Figure 7 : Capture de l'application Streamlit (Onglet 3) — Typologie K-Means des 82 provinces.</div>
</div>

<!-- ==================== PARTIE 5 ==================== -->
<div class="page-break"></div>
<h1>5. Application Interactive, Déploiement &amp; Perspectives</h1>

<h2>5.1 Simulateur MLlib en cascade &amp; déploiement Cloud</h2>
<p>
  Le simulateur intégré à l'onglet 3 propose une sélection en cascade (<strong>Région &rarr; Province &rarr; Établissement</strong>), détecte automatiquement le milieu et exécute l'inférence en temps réel via le modèle <code>PipelineModel</code> sauvegardé dans <code>models/rf_cycle_model</code>.
</p>

<div class="figure">
  <img src="{ui_tab3_sim_uri}" alt="Capture de l'interface Onglet 3 - Simulateur MLlib">
  <div class="figure-caption">Figure 8 : Capture du simulateur interactif MLlib — Prédiction du cycle et probabilités associées.</div>
</div>

<p>
  L'ensemble du projet est versionné sur GitHub (<code>hdi2jefu-sudo/precessusbigdata</code>), conteneurisé via <code>Dockerfile</code>, prêt pour <strong>Streamlit Community Cloud</strong> (<code>requirements.txt</code> + <code>packages.txt</code>) et transposé au format <strong>Databricks</strong> dans <code>notebooks/Databricks_Version.py</code>.
</p>

<h2>5.2 Limites identifiées &amp; Perspectives d'évolution</h2>
<ul>
  <li><strong>Découpage administratif :</strong> les données MENPS utilisent l'ancien découpage à 16 régions ; un mapping vers les 12 régions actuelles actualisera le reporting territorial.</li>
  <li><strong>Capacité d'accueil &amp; géolocalisation :</strong> l'ajout des effectifs d'élèves et des coordonnées GPS permettra de mesurer la surcharge réelle des classes et les distances d'accès en milieu rural.</li>
  <li><strong>Enrichissement NLP (MLlib) :</strong> l'utilisation de <code>Tokenizer</code> + <code>HashingTF</code> + <code>IDF</code> sur les libellés français et arabes améliorera la distinction entre collèges et lycées nommés d'après des personnalités.</li>
  <li><strong>Industrialisation Cloud :</strong> connexion à <strong>Apache Kafka</strong> et stockage <strong>Delta Lake</strong> sur Databricks pour le Time Travel et la gouvernance.</li>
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


def main() -> None:
    generate_charts()
    build_html_report()
    render_pdf()


if __name__ == "__main__":
    main()
