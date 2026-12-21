"""Dashboard decisionnel interactif Streamlit - MENPS Maroc (Spark + MLlib).

Onglet 1 : Vue d'ensemble & Monitoring du flux Structured Streaming.
Onglet 2 : Analyse decisionnelle Spark SQL (regions, deficit secondaire, classement).
Onglet 3 : Segmentation K-Means des 82 provinces & Simulateur de prediction MLlib.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics_outputs"
RF_MODEL_DIR = PROJECT_ROOT / "models" / "rf_cycle_model"
STREAM_INPUT_DIR = PROJECT_ROOT / "data" / "stream_input"

st.set_page_config(
    page_title="MENPS Maroc - Processus Decisionnel Big Data",
    page_icon="🎓",
    layout="wide",
)


def configure_java_home() -> None:
    """Configure JAVA_HOME et PYSPARK_PYTHON (evite Python version mismatch)."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if not os.environ.get("JAVA_HOME"):
        jbr_path = Path("/Applications/IntelliJ IDEA.app/Contents/jbr/Contents/Home")
        if jbr_path.exists():
            os.environ["JAVA_HOME"] = str(jbr_path)


@st.cache_resource
def get_spark_and_model() -> tuple[SparkSession, PipelineModel]:
    """Charge SparkSession et le modele RandomForest sauvegarde (cache ressource)."""
    configure_java_home()
    spark = (
        SparkSession.builder.appName("MENPS_Streamlit_Simulator")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    model = PipelineModel.load(str(RF_MODEL_DIR))
    return spark, model


def load_json(filename: str) -> dict | list:
    path = ANALYTICS_DIR / filename
    if not path.exists():
        st.error(f"Fichier analytique introuvable : {path}. Executez d'abord le pipeline Spark.")
        st.stop()
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_etablissements_catalog() -> pd.DataFrame:
    """Charge le catalogue des etablissements depuis Parquet pour la selection en cascade."""
    parquet_dir = PROJECT_ROOT / "data" / "processed_parquet"
    if parquet_dir.exists():
        return pd.read_parquet(
            parquet_dir,
            columns=["ID_ETAB", "NOM_ETABLISSENTFR", "PROVINCE", "REGION", "milieu", "has_phone", "CYCLE"],
        )
    csv_path = PROJECT_ROOT / "data" / "etablissements_maroc.csv"
    df = pd.read_csv(csv_path, sep=";", dtype=str, keep_default_na=False)
    df["milieu"] = "Urbain"
    df["has_phone"] = df["TELEPHONE"].str.len() >= 6
    return df[["ID_ETAB", "NOM_ETABLISSENTFR", "PROVINCE", "REGION", "milieu", "has_phone", "CYCLE"]]


def main() -> None:
    st.title("🎓 Processus Décisionnel Big Data — Établissements Scolaires Publics (Maroc)")
    st.caption("Source officielle : data.gov.ma (MENPS) | Moteur : Apache Spark (Structured Streaming, Spark SQL, MLlib)")

    stream_metrics = load_json("streaming_metrics.json")
    rep_df = pd.DataFrame(load_json("repartition_region_cycle_milieu.json"))
    ratio_df = pd.DataFrame(load_json("ratio_secondaire_provinces.json"))
    rank_df = pd.DataFrame(load_json("classement_provinces_region.json"))
    clf_metrics = load_json("classification_metrics.json")
    clusters_payload = load_json("clusters_provinces.json")
    clusters_df = pd.DataFrame(clusters_payload["provinces"])

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Vue d'ensemble & Streaming",
            "2. Analyse Décisionnelle Spark SQL",
            "3. Clustering K-Means & Simulateur MLlib",
        ]
    )

    # ------------------------------------------------------------------
    # ONGLET 1 : VUE D'ENSEMBLE & MONITORING STREAMING
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Monitoring du flux Spark Structured Streaming")
        parquet_dir = PROJECT_ROOT / "data" / "processed_parquet"
        if parquet_dir.exists():
            live_df = pd.read_parquet(parquet_dir, columns=["CYCLE", "milieu", "has_phone"])
            live_rep_df = (
                live_df.groupby(["CYCLE", "milieu"], as_index=False)
                .agg(
                    nb_etablissements=("CYCLE", "count"),
                    nb_avec_telephone=("has_phone", "sum"),
                )
            )
        else:
            live_rep_df = rep_df

        total_etab = int(live_rep_df["nb_etablissements"].sum())
        total_parquet_rows = int(stream_metrics.get("total_parquet_rows", total_etab))
        total_rural = int(live_rep_df.loc[live_rep_df["milieu"] == "Rural", "nb_etablissements"].sum())
        pct_rural = 100.0 * total_rural / total_etab if total_etab else 0.0
        total_phone = int(live_rep_df["nb_avec_telephone"].sum())
        pct_phone = 100.0 * total_phone / total_etab if total_etab else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Établissements ingérés (Parquet)", f"{total_parquet_rows:,}".replace(",", " "))
        c2.metric("Micro-lots CSV détectés", f"{stream_metrics.get('input_files_detected', 0)}")
        c3.metric("Part du milieu Rural", f"{pct_rural:.1f} %")
        c4.metric("Taux de joignabilité (tél.)", f"{pct_phone:.1f} %")

        st.info(
            f"Checkpointing actif dans `{stream_metrics.get('checkpoint_location')}` — "
            f"Lots traités lors de la dernière exécution : **{stream_metrics.get('num_batches_processed', 0)}** "
            f"({stream_metrics.get('rows_ingested_last_run', 0)} lignes)."
        )

        with st.expander("⚡ Contrôle & Démonstration en direct du flux Structured Streaming", expanded=True):
            st.markdown(
                "Cette section permet de **déclencher réellement** le simulateur de flux et le pipeline "
                "`Spark Structured Streaming` (`streaming_etl.py`) depuis l'interface, sans se limiter à la visualisation statique."
            )
            btn_col1, btn_col2, btn_col3 = st.columns(3)

            with btn_col1:
                if st.button("🔄 Rejouer le flux complet (Reset + 21 lots)", use_container_width=True):
                    with st.spinner("Réinitialisation des checkpoints et exécution du streaming Spark..."):
                        for folder in [
                            STREAM_INPUT_DIR,
                            PROJECT_ROOT / "data" / "processed_parquet",
                            PROJECT_ROOT / "data" / "checkpoints",
                        ]:
                            if folder.exists():
                                shutil.rmtree(folder)
                            folder.mkdir(parents=True, exist_ok=True)
                        subprocess.run(
                            [sys.executable, str(PROJECT_ROOT / "scripts" / "stream_simulator.py"), "--instant"],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        res = subprocess.run(
                            [sys.executable, str(PROJECT_ROOT / "spark_pipeline" / "streaming_etl.py")],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                    st.session_state["last_stream_msg"] = "Flux complet rejoué avec succès !"
                    st.session_state["last_stream_log"] = res.stdout.strip()
                    st.rerun()

            with btn_col2:
                if st.button("➕ Déposer 1 nouveau lot & Ingérer (Checkpointing)", use_container_width=True):
                    with st.spinner("Dépôt d'un nouveau micro-lot et ingestion incrémentale Spark..."):
                        src_csv = PROJECT_ROOT / "data" / "etablissements_maroc.csv"
                        sample_df = pd.read_csv(src_csv, sep=";", dtype=str, nrows=100)
                        existing = sorted(STREAM_INPUT_DIR.glob("batch_*.csv"))
                        next_idx = len(existing) + 1
                        new_batch = STREAM_INPUT_DIR / f"batch_{next_idx:03d}.csv"
                        sample_df.to_csv(new_batch, sep=";", index=False, encoding="utf-8")
                        res = subprocess.run(
                            [sys.executable, str(PROJECT_ROOT / "spark_pipeline" / "streaming_etl.py")],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                    st.session_state["last_stream_msg"] = f"Nouveau lot `{new_batch.name}` (100 lignes) ingéré via checkpointing !"
                    st.session_state["last_stream_log"] = res.stdout.strip()
                    st.rerun()

            with btn_col3:
                if st.button("🔁 Rafraîchir l'état du flux", use_container_width=True):
                    st.rerun()

            batch_files = sorted(STREAM_INPUT_DIR.glob("batch_*.csv"))
            ckpt_offsets = sorted((PROJECT_ROOT / "data" / "checkpoints" / "offsets").glob("*"))
            st.caption(
                f"📁 Fichiers dans `data/stream_input/` : **{len(batch_files)}** | "
                f"📌 Offsets de checkpointing enregistrés : **{len(ckpt_offsets)}** | "
                f"📦 Total lignes Parquet : **{total_parquet_rows}**"
            )
            if st.session_state.get("last_stream_msg"):
                st.success(st.session_state["last_stream_msg"])
                if st.session_state.get("last_stream_log"):
                    st.code(st.session_state["last_stream_log"], language="text")

        col_a, col_b = st.columns(2)
        with col_a:
            cycle_agg = live_rep_df.groupby("CYCLE", as_index=False)["nb_etablissements"].sum()
            fig_cycle = px.pie(
                cycle_agg,
                names="CYCLE",
                values="nb_etablissements",
                title="Répartition globale par Cycle d'enseignement",
                hole=0.4,
            )
            st.plotly_chart(fig_cycle, use_container_width=True)

        with col_b:
            milieu_agg = live_rep_df.groupby(["CYCLE", "milieu"], as_index=False)["nb_etablissements"].sum()
            fig_milieu = px.bar(
                milieu_agg,
                x="CYCLE",
                y="nb_etablissements",
                color="milieu",
                barmode="group",
                title="Répartition Cycle × Milieu (Urbain vs Rural)",
                labels={"nb_etablissements": "Nombre d'établissements", "CYCLE": "Cycle"},
            )
            st.plotly_chart(fig_milieu, use_container_width=True)

    # ------------------------------------------------------------------
    # ONGLET 2 : ANALYSE DECISIONNELLE SPARK SQL
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Analyse territoriale par Région et Province (Spark SQL)")

        region_cycle = rep_df.groupby(["REGION", "CYCLE"], as_index=False)["nb_etablissements"].sum()
        fig_reg = px.bar(
            region_cycle,
            x="nb_etablissements",
            y="REGION",
            color="CYCLE",
            orientation="h",
            title="Nombre d'établissements par Région et par Cycle",
            labels={"nb_etablissements": "Nombre d'établissements", "REGION": "Région"},
            height=550,
        )
        fig_reg.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_reg, use_container_width=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Top 15 provinces les plus déficitaires en secondaire")
            st.caption("Ratio = (Collégial + Qualifiant) / Primaire")
            top_deficit = ratio_df.sort_values("ratio_secondaire_primaire", ascending=True).head(15)
            fig_def = px.bar(
                top_deficit,
                x="ratio_secondaire_primaire",
                y="PROVINCE",
                color="pct_rural",
                orientation="h",
                hover_data=["REGION", "nb_primaire", "nb_collegial", "nb_qualifiant"],
                title="Ratio d'accès au secondaire (plus bas = plus déficitaire)",
                labels={"ratio_secondaire_primaire": "Ratio Secondaire / Primaire", "pct_rural": "% Rural"},
            )
            fig_def.update_layout(yaxis={"categoryorder": "total descending"})
            st.plotly_chart(fig_def, use_container_width=True)

        with col_right:
            st.markdown("#### Classement régional des provinces (`RANK() OVER`)")
            selected_region = st.selectbox(
                "Filtrer par région :",
                options=["Toutes"] + sorted(rank_df["REGION"].unique().tolist()),
            )
            filtered_rank = rank_df if selected_region == "Toutes" else rank_df[rank_df["REGION"] == selected_region]
            st.dataframe(
                filtered_rank[["REGION", "rang_regional", "PROVINCE", "total_etab", "nb_primaire", "nb_collegial", "nb_qualifiant"]],
                use_container_width=True,
                height=420,
            )

    # ------------------------------------------------------------------
    # ONGLET 3 : CLUSTERING K-MEANS & SIMULATEUR MLLIB
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Segmentation K-Means des 82 provinces (k = 3)")
        st.caption(f"Score Silhouette : **{clusters_payload.get('silhouette_score', 0):.4f}**")

        prof_df = pd.DataFrame(clusters_payload["cluster_profiles"])
        st.dataframe(prof_df, use_container_width=True)

        fig_cluster = px.scatter(
            clusters_df,
            x="nb_primaire",
            y="ratio_secondaire_primaire",
            color="profil_decisionnel",
            size="total_etab",
            hover_name="PROVINCE",
            hover_data=["REGION", "nb_collegial", "nb_qualifiant", "pct_rural"],
            title="Typologie des 82 provinces : Densité Primaire vs Ratio d'accès au Secondaire",
            labels={
                "nb_primaire": "Nombre d'écoles primaires",
                "ratio_secondaire_primaire": "Ratio Secondaire / Primaire",
                "profil_decisionnel": "Profil décisionnel",
            },
            height=500,
        )
        st.plotly_chart(fig_cluster, use_container_width=True)

        st.divider()
        st.subheader("Simulateur interactif de prédiction du CYCLE (Spark MLlib RandomForest)")
        st.caption(
            f"Performances sur le jeu de test ({clf_metrics.get('test_rows')} établissements) : "
            f"Accuracy = **{clf_metrics.get('accuracy', 0) * 100:.2f} %** | "
            f"F1-score pondéré = **{clf_metrics.get('weighted_f1', 0) * 100:.2f} %**"
        )

        catalog_df = load_etablissements_catalog()

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            regions_list = sorted(ratio_df["REGION"].unique().tolist())
            sim_region = st.selectbox("1. Choisir une Région", options=regions_list, key="sim_region")
            provinces_in_region = sorted(
                ratio_df.loc[ratio_df["REGION"] == sim_region, "PROVINCE"].unique().tolist()
            )
            sim_province = st.selectbox("2. Choisir une Province", options=provinces_in_region, key="sim_province")

            etabs_prov = catalog_df[
                (catalog_df["REGION"] == sim_region) & (catalog_df["PROVINCE"] == sim_province)
            ].sort_values("NOM_ETABLISSENTFR")
            etab_options = [
                f"{row['NOM_ETABLISSENTFR']} ({row['ID_ETAB']})"
                for _, row in etabs_prov.iterrows()
            ] + ["✍️ Saisir un nom personnalisé"]
            selected_etab = st.selectbox(
                f"3. Choisir un Établissement ({len(etabs_prov)} dans cette province)",
                options=etab_options,
                key="sim_etab_select",
            )

        is_custom = selected_etab == "✍️ Saisir un nom personnalisé"
        actual_cycle = None
        detected_milieu = "Urbain"
        has_phone_val = True

        if not is_custom and len(etabs_prov) > 0:
            sel_idx = etab_options.index(selected_etab)
            sel_row = etabs_prov.iloc[sel_idx]
            sim_nom = str(sel_row["NOM_ETABLISSENTFR"])
            detected_milieu = str(sel_row["milieu"])
            has_phone_val = bool(sel_row["has_phone"])
            actual_cycle = str(sel_row["CYCLE"])
        else:
            sim_nom = ""

        with s_col2:
            if is_custom:
                sim_nom = st.text_input(
                    "Nom personnalisé de l'établissement",
                    value="LYCEE IBN SINA",
                    help="Ex: LYCEE MOHAMMED V, COLLEGE AL FARABI, S/S AIT ALI, ECOLE EL MASSIRA",
                )
                nom_check = sim_nom.strip().upper()
                detected_milieu = (
                    "Rural"
                    if any(k in nom_check for k in ("DOUAR", "COMMUNE RURALE", "C.R", "S/S"))
                    else "Urbain"
                )
            else:
                st.text_input("Établissement sélectionné", value=sim_nom, disabled=True)

            st.info(f"Milieu détecté automatiquement : **{detected_milieu}**")

        submitted = st.button("Prédire le CYCLE et le Milieu", type="primary")

        if submitted:
            spark, rf_model = get_spark_and_model()
            nom_upper = sim_nom.strip().upper()
            sample = [
                {
                    "REGION": sim_region,
                    "PROVINCE": sim_province,
                    "milieu": detected_milieu,
                    "has_phone_num": 1.0 if has_phone_val else 0.0,
                    "kw_lycee": 1.0 if ("LYCEE" in nom_upper or nom_upper.startswith("L ")) else 0.0,
                    "kw_college": 1.0 if ("COLLEGE" in nom_upper or nom_upper.startswith("C ")) else 0.0,
                    "kw_ss": 1.0 if ("S/S" in nom_upper or "SECTEUR SCOLAIRE" in nom_upper) else 0.0,
                    "kw_ecole": 1.0 if ("ECOLE" in nom_upper or "GROUPE SCOLAIRE" in nom_upper) else 0.0,
                    "CYCLE": "Primaire",  # colonne factice pour le StringIndexer du Pipeline
                }
            ]
            pred_row = rf_model.transform(spark.createDataFrame(sample)).select("prediction", "probability").first()
            labels = clf_metrics["labels"]
            pred_idx = int(pred_row["prediction"])
            pred_label = labels[pred_idx] if pred_idx < len(labels) else "Inconnu"
            probs = [float(p) for p in pred_row["probability"]]

            if actual_cycle:
                st.success(
                    f"Cycle prédit : **{pred_label}** | Milieu : **{detected_milieu}** "
                    f"(Cycle réel : **{actual_cycle}**)"
                )
            else:
                st.success(f"Cycle prédit : **{pred_label}** | Milieu prédit : **{detected_milieu}**")
            prob_df = pd.DataFrame(
                {
                    "Cycle": labels,
                    "Probabilité (%)": [round(probs[i] * 100, 2) if i < len(probs) else 0.0 for i in range(len(labels))],
                }
            )
            st.bar_chart(prob_df.set_index("Cycle"))


if __name__ == "__main__":
    main()
