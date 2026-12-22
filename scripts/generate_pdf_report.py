"""Genere le rapport PDF professionnel EMSI sans code, sans espaces vides et avec pagination exacte."""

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


def generate_charts() -> None:
    """Genere les figures analytiques haute resolution (300 DPI) depuis les sorties Spark."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5})

    rep_df = pd.DataFrame(json.loads((ANALYTICS_DIR / "repartition_region_cycle_milieu.json").read_text(encoding="utf-8")))
    ratio_df = pd.DataFrame(json.loads((ANALYTICS_DIR / "ratio_secondaire_provinces.json").read_text(encoding="utf-8")))
    clf_metrics = json.loads((ANALYTICS_DIR / "classification_metrics.json").read_text(encoding="utf-8"))
    clusters_payload = json.loads((ANALYTICS_DIR / "clusters_provinces.json").read_text(encoding="utf-8"))
    clusters_df = pd.DataFrame(clusters_payload["provinces"])

    # Figure 1 : Repartition globale par Cycle & Cycle x Milieu
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    cycle_agg = rep_df.groupby("CYCLE")["nb_etablissements"].sum().reindex(["Primaire", "Collegial", "Qualifiant"])
    colors_cycle = ["#007A3D", "#1E3A5F", "#D97706"]
    _, _, autotexts = ax1.pie(
        cycle_agg.values,
        labels=cycle_agg.index,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * cycle_agg.sum() / 100)):,})".replace(",", " "),
        colors=colors_cycle,
        startangle=140,
        wedgeprops={"width": 0.48, "edgecolor": "white"},
        textprops={"fontsize": 8.5},
    )
    for at in autotexts:
        at.set_color("#111827")
        at.set_fontweight("bold")
    ax1.set_title("Répartition par Cycle (N = 10 331)", fontweight="bold", pad=10, fontsize=10)

    piv = rep_df.pivot_table(index="CYCLE", columns="milieu", values="nb_etablissements", aggfunc="sum").reindex(
        ["Primaire", "Collegial", "Qualifiant"]
    )
    x = np.arange(len(piv.index))
    w = 0.35
    b1 = ax2.bar(x - w / 2, piv["Urbain"], width=w, label="Urbain", color="#1E3A5F")
    b2 = ax2.bar(x + w / 2, piv["Rural"], width=w, label="Rural", color="#007A3D")
    ax2.set_xticks(x)
    ax2.set_xticklabels(piv.index)
    ax2.set_ylabel("Nombre d'établissements")
    ax2.set_title("Répartition Cycle × Milieu (Urbain vs Rural)", fontweight="bold", pad=10, fontsize=10)
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig1_cycle_milieu.png", dpi=300)
    plt.close(fig)

    # Figure 2 : Regions x Cycle & Top 12 provinces deficitaires
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    reg_piv = rep_df.pivot_table(index="REGION", columns="CYCLE", values="nb_etablissements", aggfunc="sum").fillna(0)
    reg_piv["total"] = reg_piv.sum(axis=1)
    reg_piv = reg_piv.sort_values("total", ascending=True)
    y = np.arange(len(reg_piv))
    ax1.barh(y, reg_piv["Primaire"], color="#007A3D", label="Primaire")
    ax1.barh(y, reg_piv["Collegial"], left=reg_piv["Primaire"], color="#1E3A5F", label="Collégial")
    ax1.barh(y, reg_piv["Qualifiant"], left=reg_piv["Primaire"] + reg_piv["Collegial"], color="#D97706", label="Qualifiant")
    ax1.set_yticks(y)
    ax1.set_yticklabels(reg_piv.index, fontsize=7.8)
    ax1.set_xlabel("Nombre d'établissements")
    ax1.set_title("Distribution par Région et Cycle (16 régions)", fontweight="bold", pad=8, fontsize=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    top_def = ratio_df.sort_values("ratio_secondaire_primaire", ascending=True).head(12).iloc[::-1]
    y2 = np.arange(len(top_def))
    bars = ax2.barh(y2, top_def["ratio_secondaire_primaire"], color="#B91C1C", alpha=0.88)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(top_def["PROVINCE"], fontsize=8.2)
    ax2.set_xlabel("Ratio Secondaire / Primaire")
    ax2.set_title("Top 12 Provinces les plus déficitaires", fontweight="bold", pad=8, fontsize=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in bars:
        w_val = bar.get_width()
        ax2.annotate(f"{w_val:.3f}", (w_val + 0.005, bar.get_y() + bar.get_height() / 2), va="center", fontsize=7.8)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig2_regions_deficit.png", dpi=300)
    plt.close(fig)

    # Figure 3 : Clustering KMeans (k=3)
    fig, ax = plt.subplots(figsize=(9.8, 4.0), dpi=300)
    palette = {
        "Forte densite primaire & deficit secondaire": "#B91C1C",
        "Provinces intermediaires equilibrees": "#1E3A5F",
        "Poles urbains & fort acces secondaire": "#007A3D",
    }
    for prof, grp in clusters_df.groupby("profil_decisionnel"):
        ax.scatter(
            grp["nb_primaire"],
            grp["ratio_secondaire_primaire"],
            s=grp["total_etab"] * 1.05,
            color=palette.get(prof, "#6B7280"),
            alpha=0.8,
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
            fontsize=7.8,
            fontweight="bold",
        )
    ax.set_xlabel("Nombre d'écoles primaires par province")
    ax.set_ylabel("Ratio Secondaire / Primaire")
    ax.set_title(
        f"Segmentation K-Means des 82 provinces (k = 3, Score Silhouette = {clusters_payload['silhouette_score']:.4f})",
        fontweight="bold",
        pad=8,
        fontsize=10,
    )
    ax.legend(frameon=True, facecolor="#F9FAFB", edgecolor="#E5E7EB", fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig3_kmeans_clusters.png", dpi=300)
    plt.close(fig)

    # Figure 4 : Matrice de confusion RandomForest
    cm = np.array(clf_metrics["confusion_matrix"])
    labels = clf_metrics["labels"]
    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=300)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Cycle prédit", fontweight="bold")
    ax.set_ylabel("Cycle réel", fontweight="bold")
    ax.set_title(
        f"Matrice de confusion — Forêt Aléatoire\n(Accuracy = {clf_metrics['accuracy']*100:.2f}% | Weighted F1 = {clf_metrics['weighted_f1']*100:.2f}%)",
        fontweight="bold",
        pad=8,
        fontsize=9.5,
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
                fontsize=10.5,
            )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(CAPTURES_DIR / "fig4_confusion_matrix.png", dpi=300)
    plt.close(fig)


def build_html_report() -> None:
    """Construit le rapport HTML dense et structure selon le modele pro EMSI."""
    emsi_logo_uri = LOGO_EMSI.resolve().as_uri()
    fig1_uri = (CAPTURES_DIR / "fig1_cycle_milieu.png").resolve().as_uri()
    fig2_uri = (CAPTURES_DIR / "fig2_regions_deficit.png").resolve().as_uri()
    fig3_uri = (CAPTURES_DIR / "fig3_kmeans_clusters.png").resolve().as_uri()
    fig4_uri = (CAPTURES_DIR / "fig4_confusion_matrix.png").resolve().as_uri()
    ui_tab1_uri = (CAPTURES_DIR / "ui_tab1_streaming.png").resolve().as_uri()
    ui_tab2_uri = (CAPTURES_DIR / "ui_tab2_sql.png").resolve().as_uri()
    ui_tab3_km_uri = (CAPTURES_DIR / "ui_tab3_kmeans.png").resolve().as_uri()
    ui_tab3_sim_uri = (CAPTURES_DIR / "ui_tab3_simulator.png").resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Processus Décisionnel Big Data — Réseau Scolaire Public Marocain (MENPS)</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 18mm 20mm 18mm;
    @top-right {{
      content: "Processus Décisionnel Big Data — Réseau Scolaire Public Marocain (MENPS)";
      font-family: "Georgia", serif;
      font-size: 8.2pt;
      color: #4B5563;
    }}
    @bottom-right {{
      content: "Page " counter(page);
      font-family: "Georgia", serif;
      font-size: 8.5pt;
      color: #374151;
    }}
  }}
  @page :first {{
    margin: 18mm 18mm 18mm 18mm;
    @top-right {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    color: #1F2937;
    line-height: 1.52;
    font-size: 10.1pt;
    margin: 0;
    padding: 0;
  }}

  /* PAGE DE GARDE (MODELE EXACT) */
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    min-height: 256mm;
    text-align: center;
    padding: 10mm 6mm;
  }}
  .cover-top {{
    width: 100%;
  }}
  .cover-logo {{
    height: 62px;
    width: auto;
    margin-bottom: 10px;
  }}
  .cover-school {{
    font-size: 11.5pt;
    font-weight: 700;
    color: #007A3D;
    letter-spacing: 0.3px;
  }}
  .cover-year {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #007A3D;
    margin-top: 3px;
  }}
  .cover-rule {{
    width: 42%;
    height: 2px;
    background-color: #1E3A5F;
    margin: 14px auto 0 auto;
  }}
  .cover-middle {{
    margin: auto 0;
    padding: 8mm 0;
  }}
  .cover-title {{
    font-size: 27pt;
    font-weight: 800;
    color: #1E3A5F;
    margin-bottom: 16px;
    line-height: 1.2;
  }}
  .cover-subtitle {{
    font-size: 11.5pt;
    color: #1F2937;
    line-height: 1.6;
    max-width: 88%;
    margin: 0 auto;
  }}
  .authors-box {{
    width: 88%;
    margin: 18mm auto 0 auto;
    background: #F8FAFC;
    border-top: 2px solid #007A3D;
    border-bottom: 2px solid #007A3D;
    padding: 14px 20px;
  }}
  .authors-label {{
    font-size: 9.5pt;
    color: #374151;
    margin-bottom: 4px;
  }}
  .authors-names {{
    font-size: 12pt;
    font-weight: 800;
    color: #1E3A5F;
    letter-spacing: 0.3px;
  }}
  .cover-bottom {{
    font-size: 10pt;
    color: #4B5563;
  }}

  /* TITRES & TYPOGRAPHIE */
  .page-break {{
    page-break-before: always;
  }}
  h1 {{
    font-family: "Georgia", serif;
    color: #1E3A5F;
    font-size: 16pt;
    border-bottom: 1.8px solid #007A3D;
    padding-bottom: 4px;
    margin-top: 0;
    margin-bottom: 10px;
    page-break-after: avoid;
  }}
  h2 {{
    font-family: "Georgia", serif;
    color: #007A3D;
    font-size: 11.8pt;
    margin-top: 12px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin-top: 0;
    margin-bottom: 8px;
  }}
  ul {{
    margin-top: 3px;
    margin-bottom: 8px;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}

  /* ENCADRE MOTS-CLES */
  .keywords-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1E3A5F;
    padding: 9px 14px;
    font-size: 9.2pt;
    margin-top: 12px;
    page-break-inside: avoid;
  }}

  /* SOMMAIRE PROFESSIONNEL AVEC POINTILLES */
  .toc-list {{
    margin-top: 8px;
  }}
  .toc-row {{
    display: flex;
    align-items: baseline;
    margin-bottom: 5px;
    font-size: 10pt;
  }}
  .toc-row.sub {{
    padding-left: 22px;
    font-size: 9.3pt;
    color: #374151;
    margin-bottom: 3.5px;
  }}
  .toc-title {{
    white-space: nowrap;
  }}
  .toc-row.main .toc-title {{
    font-weight: 700;
    color: #111827;
  }}
  .toc-dots {{
    flex: 1;
    border-bottom: 1px dotted #9CA3AF;
    margin: 0 6px;
  }}
  .toc-page {{
    font-weight: 600;
    color: #1E3A5F;
    min-width: 18px;
    text-align: right;
  }}

  /* TABLEAUX BLEU MARINE */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 8.7pt;
    page-break-inside: avoid;
  }}
  th {{
    background-color: #1E3A5F;
    color: #FFFFFF;
    text-align: left;
    padding: 6px 8px;
    font-weight: 700;
  }}
  td {{
    padding: 5.5px 8px;
    border-bottom: 1px solid #E2E8F0;
  }}
  tr:nth-child(even) td {{
    background-color: #F8FAFC;
  }}

  /* FIGURES & CAPTURES */
  .figure {{
    text-align: center;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 92%;
    max-height: 72mm;
    width: auto;
    height: auto;
    border: 1px solid #CBD5E1;
    border-radius: 3px;
  }}
  .figure-caption {{
    font-size: 8.6pt;
    color: #374151;
    font-style: italic;
    margin-top: 4px;
  }}

  .two-cols {{
    display: flex;
    gap: 12px;
    align-items: flex-start;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .two-cols .col {{
    flex: 1;
    text-align: center;
  }}
  .two-cols img {{
    max-width: 100%;
    max-height: 62mm;
    width: auto;
    height: auto;
    border: 1px solid #CBD5E1;
    border-radius: 3px;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 : PAGE DE GARDE ==================== -->
<div class="cover-page">
  <div class="cover-top">
    <img class="cover-logo" src="{emsi_logo_uri}" alt="Logo EMSI">
    <div class="cover-school">ÉCOLE MAROCAINE DES SCIENCES DE L'INGÉNIEUR</div>
    <div class="cover-year">Année Universitaire 2026 / 2027</div>
    <div class="cover-rule"></div>
  </div>

  <div class="cover-middle">
    <div class="cover-title">Processus Décisionnel Big Data</div>
    <div class="cover-subtitle">
      Chaîne de Traitement Complète pour l'Analyse et la Prédiction du Réseau Scolaire Public Marocain (MENPS) :<br>
      Harmonisation des Données, Ingestion Temps Réel, Analyse Décisionnelle,<br>
      Apprentissage Automatique et Restitution Interactive
    </div>

    <div class="authors-box">
      <div class="authors-label">Réalisé par :</div>
      <div class="authors-names">MOKADAMI Zouhair &nbsp;&amp;&nbsp; MHAMDI ALAOUI Hamza</div>
    </div>
  </div>

  <div class="cover-bottom">Décembre 2026</div>
</div>

<!-- ==================== PAGE 2 : RESUME ==================== -->
<h1>Résumé</h1>
<p>
  La planification équitable des infrastructures scolaires publiques au Maroc constitue un enjeu stratégique majeur pour réduire les disparités territoriales entre zones urbaines et rurales. Bien que le Ministère de l'Éducation Nationale, du Préscolaire et des Sports (MENPS) publie les listes officielles des établissements scolaires publics sur le portail national des données ouvertes, ces informations sont diffusées sous forme de fichiers distincts par cycle d'enseignement, présentant des hétérogénéités de structure, de formatage et d'encodage qui freinent leur exploitation décisionnelle directe.
</p>
<p>
  Ce rapport présente la conception, l'évaluation expérimentale et la mise en œuvre d'une chaîne complète de traitement Big Data basée sur <strong>Apache Spark</strong>. Après un audit et une phase d'harmonisation de <strong>10 331 établissements publics</strong> (7 574 écoles primaires, 1 753 collèges et 1 004 lycées qualifiants) répartis sur <strong>16 régions</strong> et <strong>82 provinces</strong>, les données sont soumises à une ingestion temps réel simulée par micro-lots avec schéma strict et reprise tolérante aux pannes vers un stockage colonnaire optimisé.
</p>
<p>
  Sur le plan analytique, le moteur décisionnel calcule la répartition territoriale par cycle et par milieu (67,27 % urbain contre 32,73 % rural), évalue le ratio d'accès au secondaire par province pour identifier les zones déficitaires prioritaires (telles que Chichaoua avec un ratio de 0,1576 ou Sidi Ifni avec 0,1667), et établit un classement régional hiérarchisé tout en bénéficiant de l'élagage de colonnes et du filtrage anticipé à la lecture.
</p>
<p>
  Enfin, la couche d'intelligence artificielle déploie deux modèles complémentaires : un modèle de classification supervisée par forêt aléatoire atteignant <strong>78,20 %</strong> d'exactitude (et 100 % de rappel sur le primaire) pour prédire automatiquement le cycle d'un établissement, et une segmentation non supervisée par K-Means en trois profils (Score Silhouette de <strong>0,5121</strong>) classant les 82 provinces selon leurs besoins en infrastructures. L'ensemble est restitué dans une application web interactive à trois onglets et transposé dans un environnement cloud Spark.
</p>
<div class="keywords-box">
  <strong>Mots-clés :</strong> Processus décisionnel, Big Data, Apache Spark, Temps réel, Stockage colonnaire, Analyse territoriale, Apprentissage automatique, Forêt aléatoire, Segmentation K-Means, MENPS Maroc.
</div>

<!-- ==================== PAGE 3 : ABSTRACT ==================== -->
<div class="page-break"></div>
<h1>Abstract</h1>
<p>
  Equitable planning of public school infrastructure across Morocco is a key strategic challenge to reduce territorial disparities between urban and rural areas. Although the Ministry of National Education (MENPS) publishes official lists of public schools on Morocco's national open data portal, these datasets are distributed as separate files per educational cycle with structural and formatting inconsistencies that hinder direct decision-support analysis.
</p>
<p>
  This report presents the design, experimental evaluation, and deployment of an end-to-end Big Data decision-support pipeline powered by <strong>Apache Spark</strong>. Following data auditing and schema harmonization of <strong>10,331 public schools</strong> (7,574 primary schools, 1,753 middle schools, and 1,004 high schools) spanning <strong>16 regions</strong> and <strong>82 provinces</strong>, records are ingested in simulated real time through micro-batches with strict schema enforcement and fault-tolerant recovery into columnar storage.
</p>
<p>
  In the analytical layer, the system computes territorial distributions by cycle and environment (67.27% urban vs. 32.73% rural), evaluates secondary-school access ratios per province to pinpoint underserved territories (such as Chichaoua at 0.1576 and Sidi Ifni at 0.1667), and establishes regional rankings while leveraging native query optimization (column pruning and predicate pushdown).
</p>
<p>
  Finally, the machine learning layer trains two complementary models: a supervised Random Forest classifier achieving <strong>78.20%</strong> accuracy (100% recall on primary schools) to automatically predict an institution's cycle, and an unsupervised K-Means clustering model (k=3, Silhouette score <strong>0.5121</strong>) grouping all 82 provinces into three actionable infrastructure profiles. Results are exposed through a three-tab interactive web dashboard and a cloud-ready Spark workspace.
</p>
<div class="keywords-box">
  <strong>Keywords:</strong> Decision Support, Big Data, Apache Spark, Real-time Ingestion, Columnar Storage, Territorial Analytics, Machine Learning, Random Forest, K-Means Clustering, Morocco Education.
</div>

<!-- ==================== PAGE 4 : SOMMAIRE ==================== -->
<div class="page-break"></div>
<h1>Sommaire</h1>
<div class="toc-list">
  <div class="toc-row main"><span class="toc-title">Résumé</span><span class="toc-dots"></span><span class="toc-page">{{PG_RES}}</span></div>
  <div class="toc-row main"><span class="toc-title">Abstract</span><span class="toc-dots"></span><span class="toc-page">{{PG_ABS}}</span></div>
  <div class="toc-row main"><span class="toc-title">1. Contexte, Problématique et Analyse des Besoins</span><span class="toc-dots"></span><span class="toc-page">{{PG_C1}}</span></div>
  <div class="toc-row sub"><span class="toc-title">1.1 Contexte éducatif et verrous techniques</span><span class="toc-dots"></span><span class="toc-page">{{PG_S11}}</span></div>
  <div class="toc-row sub"><span class="toc-title">1.2 Objectifs du système et utilisateurs cibles</span><span class="toc-dots"></span><span class="toc-page">{{PG_S12}}</span></div>
  <div class="toc-row sub"><span class="toc-title">1.3 Besoins fonctionnels, non fonctionnels et critères d'évaluation</span><span class="toc-dots"></span><span class="toc-page">{{PG_S13}}</span></div>
  <div class="toc-row main"><span class="toc-title">2. Base de Données, Audit et Préparation ETL</span><span class="toc-dots"></span><span class="toc-page">{{PG_C2}}</span></div>
  <div class="toc-row sub"><span class="toc-title">2.1 Inventaire des sources officielles MENPS</span><span class="toc-dots"></span><span class="toc-page">{{PG_S21}}</span></div>
  <div class="toc-row sub"><span class="toc-title">2.2 Harmonisation et répartition globale du réseau</span><span class="toc-dots"></span><span class="toc-page">{{PG_S22}}</span></div>
  <div class="toc-row main"><span class="toc-title">3. Architecture Big Data et Ingestion Temps Réel</span><span class="toc-dots"></span><span class="toc-page">{{PG_C3}}</span></div>
  <div class="toc-row sub"><span class="toc-title">3.1 Architecture globale du pipeline décisionnel</span><span class="toc-dots"></span><span class="toc-page">{{PG_S31}}</span></div>
  <div class="toc-row sub"><span class="toc-title">3.2 Flux temps réel simulé, enrichissement et tolérance aux pannes</span><span class="toc-dots"></span><span class="toc-page">{{PG_S32}}</span></div>
  <div class="toc-row main"><span class="toc-title">4. Analyses Décisionnelles et Optimisation Catalyst</span><span class="toc-dots"></span><span class="toc-page">{{PG_C4}}</span></div>
  <div class="toc-row sub"><span class="toc-title">4.1 Ratio d'accès au secondaire et classement régional</span><span class="toc-dots"></span><span class="toc-page">{{PG_S41}}</span></div>
  <div class="toc-row sub"><span class="toc-title">4.2 Optimisation des plans d'exécution Catalyst</span><span class="toc-dots"></span><span class="toc-page">{{PG_S42}}</span></div>
  <div class="toc-row main"><span class="toc-title">5. Modélisation Prédictive et Segmentation Territoriale</span><span class="toc-dots"></span><span class="toc-page">{{PG_C5}}</span></div>
  <div class="toc-row sub"><span class="toc-title">5.1 Classification supervisée du cycle (Forêt Aléatoire)</span><span class="toc-dots"></span><span class="toc-page">{{PG_S51}}</span></div>
  <div class="toc-row sub"><span class="toc-title">5.2 Segmentation des 82 provinces par K-Means (k = 3)</span><span class="toc-dots"></span><span class="toc-page">{{PG_S52}}</span></div>
  <div class="toc-row main"><span class="toc-title">6. Restitution Interactive et Validation Applicative</span><span class="toc-dots"></span><span class="toc-page">{{PG_C6}}</span></div>
  <div class="toc-row sub"><span class="toc-title">6.1 Pilotage temps réel et exploration décisionnelle</span><span class="toc-dots"></span><span class="toc-page">{{PG_S61}}</span></div>
  <div class="toc-row sub"><span class="toc-title">6.2 Simulateur prédictif en cascade et déploiement cloud</span><span class="toc-dots"></span><span class="toc-page">{{PG_S62}}</span></div>
  <div class="toc-row main"><span class="toc-title">7. Conclusion Générale et Perspectives</span><span class="toc-dots"></span><span class="toc-page">{{PG_C7}}</span></div>
</div>

<!-- ==================== CHAPITRE 1 ==================== -->
<div class="page-break"></div>
<h1>1. Contexte, Problématique et Analyse des Besoins</h1>

<h2>1.1 Contexte éducatif et verrous techniques</h2>
<p>
  La planification scolaire nationale repose sur la connaissance précise de la couverture géographique des établissements publics à travers les trois cycles d'enseignement (Primaire, Secondaire Collégial et Secondaire Qualifiant). Dans les zones rurales ou montagneuses, un déséquilibre entre le nombre d'écoles primaires et la capacité d'accueil au collège ou au lycée constitue un facteur direct d'abandon scolaire lors de la transition vers le secondaire.
</p>
<p>
  Bien que le MENPS mette à disposition ces données sur le portail national des données ouvertes, trois verrous majeurs freinaient leur exploitation directe : (1) la dispersion des informations dans trois fichiers distincts aux structures hétérogènes, (2) l'absence d'indicateur explicite distinguant le milieu urbain du milieu rural, et (3) le besoin d'outils analytiques et prédictifs capables de traiter des flux évolutifs de manière fiable.
</p>

<h2>1.2 Objectifs du système et utilisateurs cibles</h2>
<ul>
  <li><strong>Unification et qualité des données :</strong> consolider les trois cycles en un référentiel unique, propre et doté d'identifiants normalisés.</li>
  <li><strong>Ingestion temps réel tolérante aux pannes :</strong> simuler l'arrivée continue de nouveaux lots d'établissements et les intégrer sans doublon grâce à la journalisation d'avancement.</li>
  <li><strong>Aide à la décision territoriale :</strong> quantifier le déficit d'infrastructures secondaires dans chaque province et classer les territoires au sein de chaque région.</li>
  <li><strong>Apprentissage automatique :</strong> prédire automatiquement le cycle d'un établissement et regrouper les 82 provinces en profils homogènes d'investissement.</li>
</ul>
<p>
  La solution cible trois profils : les planificateurs ministériels (priorisation des constructions de collèges et lycées), les directions régionales (suivi de leur classement provincial) et les analystes data (validation des modèles et supervision du flux).
</p>

<h2>1.3 Besoins fonctionnels, non fonctionnels et critères d'évaluation</h2>
<table>
  <thead>
    <tr>
      <th style="width: 26%;">Catégorie</th>
      <th>Spécifications retenues dans la plateforme</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>BF1 — Consolidation ETL</strong></td><td>Fusion automatisée des 3 fichiers officiels, correction des anomalies de colonnes et harmonisation géographique (16 régions, 82 provinces).</td></tr>
    <tr><td><strong>BF2 — Ingestion temps réel</strong></td><td>Traitement incrémental par micro-lots de 500 lignes, enrichissement automatique (joignabilité et milieu) et stockage colonnaire compressé.</td></tr>
    <tr><td><strong>BF3 — Analyse territoriale</strong></td><td>Calcul de la répartition par cycle et milieu, ratio d'accès au secondaire par province et classement régional par fenêtre.</td></tr>
    <tr><td><strong>BF4 — Modélisation IA</strong></td><td>Classification supervisée du cycle (Forêt Aléatoire) et segmentation non supervisée des provinces (K-Means en 3 groupes).</td></tr>
    <tr><td><strong>BF5 — Interface &amp; Simulateur</strong></td><td>Application web interactive à 3 onglets permettant le pilotage du flux en direct et la prédiction en cascade (Région &rarr; Province &rarr; Établissement).</td></tr>
    <tr><td><strong>Besoins non fonctionnels</strong></td><td>Traitement distribué sans goulot d'étranglement, reprise après incident garantie, portabilité multi-OS et déploiement cloud prêt à l'emploi.</td></tr>
    <tr><td><strong>Critères d'évaluation</strong></td><td>Exactitude globale (Accuracy), F1-score pondéré, matrice de confusion, Score Silhouette, et validation des optimisations d'exécution.</td></tr>
  </tbody>
</table>

<!-- ==================== CHAPITRE 2 ==================== -->
<div class="page-break"></div>
<h1>2. Base de Données, Audit et Préparation ETL</h1>

<h2>2.1 Inventaire des sources officielles MENPS</h2>
<p>
  Les données brutes proviennent de la fiche officielle <em>« Listes des établissements scolaires publics »</em> du portail <strong>data.gov.ma</strong>. L'audit initial des trois classeurs a permis de dresser le bilan exact présenté dans le Tableau 1.
</p>
<table>
  <thead>
    <tr>
      <th>Cycle d'enseignement</th>
      <th>Source officielle</th>
      <th>Effectif brut</th>
      <th>Anomalie détectée et action corrective</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>Primaire</strong></td><td>Référentiel des écoles primaires publiques</td><td>7 574</td><td>Colonne région mal orthographiée (alignement de structure effectué)</td></tr>
    <tr><td><strong>Secondaire Collégial</strong></td><td>Référentiel des collèges publics</td><td>1 753</td><td>Espaces multiples dans les noms et adresses (normalisation appliquée)</td></tr>
    <tr><td><strong>Secondaire Qualifiant</strong></td><td>Référentiel des lycées publics</td><td>1 004</td><td>Variations d'espacement autour des tirets géographiques (unification)</td></tr>
    <tr><td><strong>Total consolidé</strong></td><td><strong>Référentiel unifié national</strong></td><td><strong>10 331</strong></td><td><strong>0 doublon, 16 régions et 82 provinces normalisées</strong></td></tr>
  </tbody>
</table>

<h2>2.2 Harmonisation et répartition globale du réseau</h2>
<p>
  La préparation applique une normalisation complète des caractères et accents, supprime les sauts de ligne parasites, uniformise les libellés géographiques et attribue un identifiant unique à chacun des <strong>10 331 établissements</strong>. Les proportions observées mettent en évidence une forte prédominance du cycle primaire (<strong>73,31 %</strong>) face au collégial (<strong>16,97 %</strong>) et au qualifiant (<strong>9,72 %</strong>), ainsi qu'une concentration de <strong>67,27 %</strong> des structures en milieu urbain contre <strong>32,73 %</strong> en milieu rural.
</p>
<div class="figure">
  <img src="{fig1_uri}" alt="Répartition par Cycle et Milieu">
  <div class="figure-caption">Figure 1 : Répartition nationale des 10 331 établissements par cycle d'enseignement et par milieu (Urbain vs Rural).</div>
</div>

<!-- ==================== CHAPITRE 3 ==================== -->
<div class="page-break"></div>
<h1>3. Architecture Big Data et Ingestion Temps Réel</h1>

<h2>3.1 Architecture globale du pipeline décisionnel</h2>
<p>
  L'architecture est structurée en cinq étapes séquentielles s'appuyant sur <strong>Apache Spark</strong> pour garantir la performance et la scalabilité. Chaque étape produit des données propres et réutilisables par la couche suivante, depuis la collecte brute jusqu'à la restitution interactive dans le navigateur.
</p>
<div class="figure">
  <svg width="100%" height="112" viewBox="0 0 760 112" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
        <path d="M0,0 L0,6 L8,3 z" fill="#1E3A5F"/>
      </marker>
    </defs>
    <rect x="6" y="18" width="126" height="72" rx="5" fill="#F0FDF4" stroke="#007A3D" stroke-width="1.5"/>
    <text x="69" y="44" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#007A3D">1. Collecte &amp; ETL</text>
    <text x="69" y="60" text-anchor="middle" font-size="8.3" fill="#374151">Fusion des 3 sources</text>
    <text x="69" y="73" text-anchor="middle" font-size="8.3" fill="#374151">10 331 établissements</text>
    <line x1="132" y1="54" x2="156" y2="54" stroke="#1E3A5F" stroke-width="1.6" marker-end="url(#arrow)"/>

    <rect x="160" y="18" width="132" height="72" rx="5" fill="#EFF6FF" stroke="#1E3A5F" stroke-width="1.5"/>
    <text x="226" y="44" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#1E3A5F">2. Flux Simulé</text>
    <text x="226" y="60" text-anchor="middle" font-size="8.3" fill="#374151">21 micro-lots (500 l.)</text>
    <text x="226" y="73" text-anchor="middle" font-size="8.3" fill="#374151">Structured Streaming</text>
    <line x1="292" y1="54" x2="316" y2="54" stroke="#1E3A5F" stroke-width="1.6" marker-end="url(#arrow)"/>

    <rect x="320" y="18" width="134" height="72" rx="5" fill="#F0FDF4" stroke="#007A3D" stroke-width="1.5"/>
    <text x="387" y="44" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#007A3D">3. Stockage Parquet</text>
    <text x="387" y="60" text-anchor="middle" font-size="8.3" fill="#374151">Enrichissement natif</text>
    <text x="387" y="73" text-anchor="middle" font-size="8.3" fill="#374151">Joignabilité &amp; Milieu</text>
    <line x1="454" y1="54" x2="478" y2="54" stroke="#1E3A5F" stroke-width="1.6" marker-end="url(#arrow)"/>

    <rect x="482" y="18" width="130" height="72" rx="5" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>
    <text x="547" y="44" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#B45309">4. Analyse &amp; IA</text>
    <text x="547" y="60" text-anchor="middle" font-size="8.3" fill="#374151">Spark SQL &amp; Catalyst</text>
    <text x="547" y="73" text-anchor="middle" font-size="8.3" fill="#374151">Prédiction &amp; K-Means</text>
    <line x1="612" y1="54" x2="636" y2="54" stroke="#1E3A5F" stroke-width="1.6" marker-end="url(#arrow)"/>

    <rect x="640" y="18" width="114" height="72" rx="5" fill="#F8FAFC" stroke="#1E3A5F" stroke-width="1.5"/>
    <text x="697" y="44" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#1E3A5F">5. Restitution</text>
    <text x="697" y="60" text-anchor="middle" font-size="8.3" fill="#374151">Dashboard Interactif</text>
    <text x="697" y="73" text-anchor="middle" font-size="8.3" fill="#374151">&amp; Cloud Databricks</text>
  </svg>
  <div class="figure-caption">Figure 2 : Architecture modulaire complète du processus décisionnel Big Data.</div>
</div>

<h2>3.2 Flux temps réel simulé, enrichissement et tolérance aux pannes</h2>
<p>
  Afin de reproduire un environnement de production où les données arrivent progressivement, le référentiel consolidé est découpé en <strong>21 micro-lots</strong> de 500 lignes ingérés par le moteur <strong>Spark Structured Streaming</strong>. Un schéma de structure strict est imposé dès la lecture afin de rejeter toute dérive de format.
</p>
<p>
  Lors de l'ingestion, deux indicateurs métier sont calculés en temps réel directement par le moteur distribué : la <strong>joignabilité téléphonique</strong> (vérifiant la présence d'un numéro valide, atteignant <strong>83,52 %</strong> au niveau national) et le <strong>milieu géographique</strong> (identifié comme rural lorsque l'adresse mentionne un douar, une commune rurale ou un secteur scolaire rural, soit <strong>32,73 %</strong> des établissements). Le stockage s'effectue au format colonnaire compressé avec un suivi persistant de l'état d'avancement, permettant d'ajouter de nouveaux lots à tout moment sans jamais retraiter les précédents.
</p>
<div class="figure">
  <img src="{ui_tab1_uri}" alt="Capture Onglet 1 - Monitoring Streaming">
  <div class="figure-caption">Figure 3 : Supervision du flux temps réel et des indicateurs nationaux dans l'interface web (Onglet 1).</div>
</div>

<!-- ==================== CHAPITRE 4 ==================== -->
<div class="page-break"></div>
<h1>4. Analyses Décisionnelles et Optimisation Catalyst</h1>

<h2>4.1 Ratio d'accès au secondaire et classement régional</h2>
<p>
  L'exploitation analytique des données via <strong>Spark SQL</strong> permet de mesurer l'équilibre de l'offre éducative sur les 82 provinces. En particulier, le <strong>ratio d'accès au secondaire</strong> — défini comme le nombre total de collèges et de lycées divisé par le nombre d'écoles primaires — met en évidence les territoires où les infrastructures secondaires sont insuffisantes par rapport au vivier d'élèves du primaire.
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
    <tr><td>1</td><td>Marrakech - Tensift - Al Haouz</td><td>Chichaoua</td><td>165</td><td>17</td><td>9</td><td><strong>0,1576</strong></td><td>76,44 %</td></tr>
    <tr><td>2</td><td>Sous - Massa - Draa</td><td>Sidi ifni</td><td>72</td><td>7</td><td>5</td><td><strong>0,1667</strong></td><td>59,52 %</td></tr>
    <tr><td>3</td><td>Sous - Massa - Draa</td><td>Ouarzazate</td><td>120</td><td>16</td><td>7</td><td><strong>0,1917</strong></td><td>11,89 %</td></tr>
    <tr><td>4</td><td>Marrakech - Tensift - Al Haouz</td><td>Al Haouz</td><td>170</td><td>23</td><td>11</td><td><strong>0,2000</strong></td><td>70,59 %</td></tr>
    <tr><td>5</td><td>Tanger - Tetouan</td><td>Fahs Anjra</td><td>30</td><td>6</td><td>0</td><td><strong>0,2000</strong></td><td>55,56 %</td></tr>
  </tbody>
</table>
<p>
  Ces cinq provinces, majoritairement rurales (jusqu'à 76,44 % à Chichaoua), présentent les ratios les plus critiques et constituent des cibles prioritaires pour la construction de nouveaux collèges et lycées. À l'inverse, les préfectures urbaines telles qu'Aïn Chock (ratio 0,8000) ou Skhirate-Témara (0,7436) affichent une couverture secondaire nettement plus dense. Un classement complet hiérarchise également chaque province au sein de sa région.
</p>
<div class="figure">
  <img src="{fig2_uri}" alt="Distribution régionale et Top 12 provinces déficitaires" style="max-height: 54mm;">
  <div class="figure-caption">Figure 4 : Répartition des établissements sur les 16 régions et Top 12 des provinces les plus déficitaires en secondaire.</div>
</div>

<h2>4.2 Optimisation des plans d'exécution Catalyst</h2>
<p>
  L'examen des plans d'exécution générés par l'optimiseur <strong>Catalyst</strong> sur le stockage colonnaire confirme trois leviers de performance majeurs :
</p>
<ul>
  <li><strong>Élagage des colonnes (Column Pruning) :</strong> lors d'une requête analytique ciblée, Spark ne lit depuis le disque que les 6 colonnes strictement nécessaires au calcul, ignorant les champs textuels longs et les libellés secondaires.</li>
  <li><strong>Filtrage anticipé à la lecture (Predicate Pushdown) :</strong> les conditions sur la région et le milieu sont transmises directement au lecteur de fichiers colonnaires afin d'ignorer les blocs de données non concernés avant leur chargement en mémoire.</li>
  <li><strong>Maîtrise des échanges réseau :</strong> le partitionnement réduit et équilibré limite la dispersion des tâches lors des regroupements et classements régionaux.</li>
</ul>

<!-- ==================== CHAPITRE 5 ==================== -->
<div class="page-break"></div>
<h1>5. Modélisation Prédictive et Segmentation Territoriale</h1>

<h2>5.1 Classification supervisée du cycle (Forêt Aléatoire)</h2>
<p>
  Pour automatiser la catégorisation des établissements dans leur cycle d'enseignement (Primaire, Collégial ou Qualifiant), un modèle de classification supervisée par <strong>Forêt Aléatoire</strong> (60 arbres de décision) a été entraîné sur <strong>8 322 établissements</strong> (80 %) et évalué sur un jeu indépendant de <strong>2 009 établissements</strong> (20 %). Le modèle exploite la région, la province, le milieu, la joignabilité téléphonique et les indices lexicaux issus du nom de l'établissement.
</p>
<div class="two-cols">
  <div class="col" style="flex: 1.05;">
    <img src="{fig4_uri}" alt="Matrice de confusion Forêt Aléatoire" style="max-height: 42mm;">
  </div>
  <div class="col" style="flex: 0.95; text-align: left; padding-top: 8px;">
    <p><strong>Performances mesurées sur le jeu de test :</strong></p>
    <ul>
      <li><strong>Exactitude globale (Accuracy) :</strong> <strong>78,20 %</strong></li>
      <li><strong>F1-score pondéré :</strong> <strong>72,16 %</strong></li>
      <li><strong>Rappel sur le Primaire :</strong> <strong>100 %</strong> (1 475 / 1 475 correctement identifiées).</li>
    </ul>
    <p>
      Les erreurs résiduelles concernent principalement des collèges et lycées nommés d'après des personnalités sans mention explicite du type d'établissement dans leur intitulé, les rapprochant statistiquement de la classe majoritaire (Primaire).
    </p>
  </div>
</div>
<div class="figure-caption" style="text-align: center; margin-bottom: 10px;">Figure 5 : Matrice de confusion et analyse des performances du modèle de classification sur les 2 009 établissements de test.</div>

<h2>5.2 Segmentation des 82 provinces par K-Means (k = 3)</h2>
<p>
  En complément, une analyse non supervisée par l'algorithme <strong>K-Means</strong> (avec standardisation préalable des variables) regroupe les <strong>82 provinces</strong> en trois profils décisionnels distincts selon leur densité primaire, leur offre secondaire et leur ratio d'accès. Le <strong>Score Silhouette de 0,5121</strong> confirme une séparation nette et cohérente des trois groupes :
</p>
<table>
  <thead>
    <tr>
      <th>Cluster</th>
      <th>Profil décisionnel identifié</th>
      <th>Nb provinces</th>
      <th>Moy. total étab.</th>
      <th>Moy. ratio sec.</th>
      <th>Moy. % Rural</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>0</strong></td><td><strong>Forte densité primaire &amp; déficit secondaire</strong></td><td>31</td><td>193,52</td><td>0,3905</td><td>32,12 %</td></tr>
    <tr><td><strong>1</strong></td><td><strong>Provinces intermédiaires équilibrées</strong></td><td>32</td><td>102,00</td><td>0,2916</td><td>38,40 %</td></tr>
    <tr><td><strong>2</strong></td><td><strong>Pôles urbains &amp; fort accès secondaire</strong></td><td>19</td><td>56,21</td><td>0,6799</td><td>4,42 %</td></tr>
  </tbody>
</table>
<div class="figure" style="margin: 4px 0 4px 0;">
  <img src="{fig3_uri}" alt="Segmentation K-Means des 82 provinces" style="max-height: 43mm;">
  <div class="figure-caption">Figure 6 : Typologie des 82 provinces issues du clustering K-Means (k = 3, Score Silhouette = 0,5121).</div>
</div>

<!-- ==================== CHAPITRE 6 ==================== -->
<div class="page-break"></div>
<h1>6. Restitution Interactive et Validation Applicative</h1>

<h2>6.1 Pilotage temps réel et exploration décisionnelle</h2>
<p>
  L'ensemble des résultats analytiques et des modèles d'intelligence artificielle est intégré au sein d'une application web interactive accessible depuis un navigateur. Le premier onglet assure le suivi et le déclenchement en direct de l'ingestion temps réel, tandis que le deuxième onglet (Figure 7) restitue les analyses territoriales, le classement régional des provinces et le palmarès des zones les plus déficitaires.
</p>
<div class="figure">
  <img src="{ui_tab2_uri}" alt="Capture Onglet 2 - Analyse Spark SQL">
  <div class="figure-caption">Figure 7 : Onglet d'analyse décisionnelle territoriale (répartition régionale, provinces déficitaires et classement).</div>
</div>

<h2>6.2 Simulateur prédictif en cascade et déploiement cloud</h2>
<p>
  Le troisième onglet associe la visualisation des clusters provinciaux (Figure 8, à gauche) à un <strong>simulateur prédictif en cascade</strong> (Figure 8, à droite). L'utilisateur sélectionne une région, puis une province appartenant à cette région, et enfin un établissement réel de la province ; le système détecte automatiquement son milieu et exécute en direct le modèle de forêt aléatoire pour afficher le cycle prédit et les probabilités par classe.
</p>
<div class="two-cols">
  <div class="col">
    <img src="{ui_tab3_km_uri}" alt="Capture Onglet 3 - Clustering K-Means">
  </div>
  <div class="col">
    <img src="{ui_tab3_sim_uri}" alt="Capture Onglet 3 - Simulateur MLlib">
  </div>
</div>
<div class="figure-caption" style="text-align: center; margin-bottom: 10px;">Figure 8 : Onglet Intelligence Artificielle — Segmentation K-Means (à gauche) et simulateur prédictif en cascade (à droite).</div>
<p>
  Pour garantir sa portabilité, la plateforme est versionnée en ligne, conteneurisée pour un déploiement sur serveur, compatible avec l'hébergement cloud interactif, et accompagnée d'une version unifiée prête pour un cluster cloud <strong>Databricks</strong>.
</p>

<!-- ==================== CHAPITRE 7 ==================== -->
<div class="page-break"></div>
<h1>7. Conclusion Générale et Perspectives</h1>

<h2>7.1 Bilan des réalisations</h2>
<p>
  Ce projet a permis de concevoir, d'implémenter et de valider de bout en bout une chaîne décisionnelle Big Data complète appliquée au réseau scolaire public marocain. En partant de données ouvertes hétérogènes du MENPS, la solution réalisée répond à l'ensemble des objectifs fixés :
</p>
<ul>
  <li><strong>Fiabilisation et ingestion temps réel :</strong> les <strong>10 331 établissements</strong> issus des trois cycles ont été unifiés sans perte ni doublon, puis ingérés par micro-lots avec un enrichissement automatique (83,52 % de joignabilité téléphonique et identification de 32,73 % d'établissements ruraux).</li>
  <li><strong>Éclairage décisionnel territorial :</strong> les analyses par province ont objectivé les écarts d'accès au secondaire, identifiant des provinces prioritaires comme Chichaoua (ratio 0,1576) ou Sidi Ifni (ratio 0,1667) grâce à des requêtes optimisées par Catalyst.</li>
  <li><strong>Modélisation prédictive et segmentation :</strong> la forêt aléatoire atteint <strong>78,20 %</strong> d'exactitude (100 % de rappel sur le primaire), tandis que la segmentation K-Means (<strong>Silhouette 0,5121</strong>) fournit une typologie claire des 82 provinces en trois profils opérationnels.</li>
  <li><strong>Accessibilité et portabilité :</strong> le tableau de bord interactif à trois onglets et la version cloud Databricks rendent l'outil immédiatement exploitable par des décideurs non techniques.</li>
</ul>

<h2>7.2 Limites identifiées</h2>
<p>
  Bien que complète et fonctionnelle, la solution présente certaines limites liées aux données sources disponibles : le référentiel officiel s'appuie encore sur l'ancien découpage administratif à 16 régions, ne fournit pas les effectifs d'élèves ni la capacité d'accueil des salles de classe, et ne comporte pas de coordonnées GPS permettant de calculer les distances réelles parcourues par les élèves en milieu rural.
</p>

<h2>7.3 Perspectives d'évolution</h2>
<ul>
  <li><strong>Actualisation géographique et géolocalisation :</strong> intégrer une table de correspondance vers les 12 régions administratives actuelles ainsi que le géocodage des établissements pour cartographier les zones blanches en milieu rural.</li>
  <li><strong>Enrichissement des indicateurs capacitaires :</strong> croiser les données avec les effectifs d'élèves et d'enseignants pour calculer le taux d'encombrement par province.</li>
  <li><strong>Amélioration sémantique de la classification :</strong> appliquer des techniques avancées de traitement du langage sur les intitulés français et arabes afin de réduire les confusions sur les collèges et lycées portant des noms de personnalités.</li>
  <li><strong>Industrialisation en production :</strong> raccorder le flux d'ingestion à un bus de messagerie distribué en continu et à un lac de données transactionnel dans le cloud.</li>
</ul>

<h2 style="margin-top: 16px;">Références &amp; Sources officielles</h2>
<ul>
  <li><strong>Portail National des Données Ouvertes (data.gov.ma) :</strong> Listes des établissements scolaires publics — MENPS.</li>
  <li><strong>Apache Spark (v3.5.5) :</strong> Documentation officielle Structured Streaming, Spark SQL, Catalyst &amp; MLlib.</li>
  <li><strong>Streamlit &amp; Databricks :</strong> Documentation de déploiement d'applications décisionnelles et de notebooks cloud.</li>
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
    print(f"Rapport PDF genere : {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} Ko)")


def resolve_toc_page_numbers() -> None:
    """Lit le PDF genere et injecte les vrais numeros de page dans le Sommaire."""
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

    res_page = find_page("Mots-cles :", min_page=2)
    abs_page = find_page("Keywords:", min_page=2)
    som_page = find_page("Sommaire", min_page=2)
    body_start = (int(som_page) + 1) if som_page.isdigit() else 5

    markers = {
        "{PG_RES}": res_page,
        "{PG_ABS}": abs_page,
        "{PG_C1}": find_page("1. Contexte, Problematique", min_page=body_start),
        "{PG_S11}": find_page("1.1 Contexte educatif", min_page=body_start),
        "{PG_S12}": find_page("1.2 Objectifs du systeme", min_page=body_start),
        "{PG_S13}": find_page("1.3 Besoins fonctionnels", min_page=body_start),
        "{PG_C2}": find_page("2. Base de Donnees, Audit", min_page=body_start),
        "{PG_S21}": find_page("2.1 Inventaire des sources", min_page=body_start),
        "{PG_S22}": find_page("2.2 Harmonisation et repartition", min_page=body_start),
        "{PG_C3}": find_page("3. Architecture Big Data", min_page=body_start),
        "{PG_S31}": find_page("3.1 Architecture globale", min_page=body_start),
        "{PG_S32}": find_page("3.2 Flux temps reel simule", min_page=body_start),
        "{PG_C4}": find_page("4. Analyses Decisionnelles", min_page=body_start),
        "{PG_S41}": find_page("4.1 Ratio d'acces au secondaire", min_page=body_start),
        "{PG_S42}": find_page("4.2 Optimisation des plans", min_page=body_start),
        "{PG_C5}": find_page("5. Modelisation Predictive", min_page=body_start),
        "{PG_S51}": find_page("5.1 Classification supervisee", min_page=body_start),
        "{PG_S52}": find_page("5.2 Segmentation des 82 provinces", min_page=body_start),
        "{PG_C6}": find_page("6. Restitution Interactive", min_page=body_start),
        "{PG_S61}": find_page("6.1 Pilotage temps reel", min_page=body_start),
        "{PG_S62}": find_page("6.2 Simulateur predictif", min_page=body_start),
        "{PG_C7}": find_page("7. Conclusion Generale", min_page=body_start),
    }

    html_content = HTML_PATH.read_text(encoding="utf-8")
    for placeholder, page_num in markers.items():
        html_content = html_content.replace(placeholder, page_num)
    HTML_PATH.write_text(html_content, encoding="utf-8")
    print("Pagination Sommaire resolue :", {k.strip("{}"): v for k, v in markers.items()})


def main() -> None:
    generate_charts()
    build_html_report()
    render_pdf()
    resolve_toc_page_numbers()
    render_pdf()


if __name__ == "__main__":
    main()
