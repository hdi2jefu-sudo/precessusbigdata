"""Analyses decisionnelles Spark SQL et inspection des plans Catalyst.

Charge data/processed_parquet/ dans la vue temporaire SQL `etablissements`,
execute les 3 analyses decisionnelles, sauvegarde les sorties dans
data/analytics_outputs/ et enregistre les plans Catalyst dans rapport/catalyst_plans.txt.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PARQUET_DIR = PROJECT_ROOT / "data" / "processed_parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "analytics_outputs"
CATALYST_REPORT_FILE = PROJECT_ROOT / "rapport" / "catalyst_plans.txt"


def configure_java_home() -> None:
    """Configure JAVA_HOME si absent (utile sur macOS avec JBR)."""
    if not os.environ.get("JAVA_HOME"):
        jbr_path = Path("/Applications/IntelliJ IDEA.app/Contents/jbr/Contents/Home")
        if jbr_path.exists():
            os.environ["JAVA_HOME"] = str(jbr_path)


def create_spark_session(app_name: str = "MENPS_Analytics_SQL") -> SparkSession:
    """Cree une SparkSession conforme aux contraintes du projet."""
    configure_java_home()
    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def capture_formatted_plan(df: DataFrame) -> str:
    """Capture la sortie texte de df.explain(mode='formatted')."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        df.explain(mode="formatted")
    return buffer.getvalue().strip()


def save_aggregated_outputs(df: DataFrame, name: str) -> list[dict]:
    """Sauvegarde un DataFrame agrege (faible volumetrie) en Parquet et JSON."""
    parquet_path = OUTPUT_DIR / f"{name}.parquet"
    json_path = OUTPUT_DIR / f"{name}.json"

    df.write.mode("overwrite").parquet(str(parquet_path))
    records = df.toPandas().to_dict(orient="records")
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return records


def run_analytics() -> None:
    """Execute les requetes Spark SQL et sauvegarde les resultats + plans Catalyst."""
    if not PROCESSED_PARQUET_DIR.exists():
        raise FileNotFoundError(f"Parquet introuvable : {PROCESSED_PARQUET_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CATALYST_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()
    df_etab = spark.read.parquet(str(PROCESSED_PARQUET_DIR))
    df_etab.createOrReplaceTempView("etablissements")

    # a) Repartition des etablissements par REGION, CYCLE et milieu
    q_repartition = """
        SELECT
            REGION,
            CYCLE,
            milieu,
            COUNT(*) AS nb_etablissements,
            SUM(CASE WHEN has_phone THEN 1 ELSE 0 END) AS nb_avec_telephone
        FROM etablissements
        GROUP BY REGION, CYCLE, milieu
        ORDER BY REGION, CYCLE, milieu
    """
    df_repartition = spark.sql(q_repartition)
    rep_records = save_aggregated_outputs(df_repartition, "repartition_region_cycle_milieu")

    # b) Ratio d'acces au secondaire par province : (nb_collegial + nb_qualifiant) / nb_primaire
    q_ratio_secondaire = """
        SELECT
            REGION,
            PROVINCE,
            SUM(CASE WHEN CYCLE = 'Primaire' THEN 1 ELSE 0 END) AS nb_primaire,
            SUM(CASE WHEN CYCLE = 'Collegial' THEN 1 ELSE 0 END) AS nb_collegial,
            SUM(CASE WHEN CYCLE = 'Qualifiant' THEN 1 ELSE 0 END) AS nb_qualifiant,
            COUNT(*) AS total_etab,
            ROUND(
                (SUM(CASE WHEN CYCLE = 'Collegial' THEN 1 ELSE 0 END)
                 + SUM(CASE WHEN CYCLE = 'Qualifiant' THEN 1 ELSE 0 END))
                / NULLIF(CAST(SUM(CASE WHEN CYCLE = 'Primaire' THEN 1 ELSE 0 END) AS DOUBLE), 0.0),
                4
            ) AS ratio_secondaire_primaire,
            ROUND(
                100.0 * SUM(CASE WHEN milieu = 'Rural' THEN 1 ELSE 0 END) / COUNT(*),
                2
            ) AS pct_rural
        FROM etablissements
        GROUP BY REGION, PROVINCE
        ORDER BY ratio_secondaire_primaire ASC, nb_primaire DESC
    """
    df_ratio = spark.sql(q_ratio_secondaire)
    ratio_records = save_aggregated_outputs(df_ratio, "ratio_secondaire_provinces")

    # c) Classement des provinces au sein de chaque region via fonction de fenetre RANK()
    q_ranking = """
        WITH province_counts AS (
            SELECT
                REGION,
                PROVINCE,
                COUNT(*) AS total_etab,
                SUM(CASE WHEN CYCLE = 'Primaire' THEN 1 ELSE 0 END) AS nb_primaire,
                SUM(CASE WHEN CYCLE = 'Collegial' THEN 1 ELSE 0 END) AS nb_collegial,
                SUM(CASE WHEN CYCLE = 'Qualifiant' THEN 1 ELSE 0 END) AS nb_qualifiant
            FROM etablissements
            GROUP BY REGION, PROVINCE
        )
        SELECT
            REGION,
            PROVINCE,
            total_etab,
            nb_primaire,
            nb_collegial,
            nb_qualifiant,
            RANK() OVER (PARTITION BY REGION ORDER BY total_etab DESC) AS rang_regional
        FROM province_counts
        ORDER BY REGION ASC, rang_regional ASC, PROVINCE ASC
    """
    df_ranking = spark.sql(q_ranking)
    rank_records = save_aggregated_outputs(df_ranking, "classement_provinces_region")

    # d) Plans d'execution Catalyst (Predicate Pushdown & Column Pruning)
    df_filtered_parquet = spark.sql(
        """
        SELECT ID_ETAB, NOM_ETABLISSENTFR, PROVINCE, CYCLE
        FROM etablissements
        WHERE REGION = 'Sous - Massa - Draa' AND milieu = 'Rural'
        """
    )
    plan_pushdown = capture_formatted_plan(df_filtered_parquet)
    plan_ratio = capture_formatted_plan(df_ratio)
    plan_ranking = capture_formatted_plan(df_ranking)

    catalyst_doc = f"""================================================================================
PLANS D'EXECUTION CATALYST - PROJET BIG DATA SPARK (MENPS MAROC)
================================================================================

1. DEMONSTRATION DU PREDICATE PUSHDOWN ET DU COLUMN PRUNING (PARQUET)
--------------------------------------------------------------------------------
Requete :
  SELECT ID_ETAB, NOM_ETABLISSENTFR, PROVINCE, CYCLE
  FROM etablissements
  WHERE REGION = 'Sous - Massa - Draa' AND milieu = 'Rural'

Commentaire technique :
- Column Pruning (Elagage de colonnes) : Dans l'operateur `Scan parquet`,
  `ReadSchema` ne contient que les 6 colonnes strictement necessaires au filtre
  et a la projection (`ID_ETAB`, `NOM_ETABLISSENTFR`, `PROVINCE`, `REGION`, `CYCLE`,
  `milieu`). Les colonnes `NOM_ETABLISSENTAR`, `ADRESSEFR`, `ADRESSEAR`,
  `TELEPHONE`, `has_phone` et `ingestion_ts` ne sont jamais lues depuis le disque.
- Predicate Pushdown (Descente de predicats) : Dans `PushedFilters`, Spark
  pousse les filtres `IsNotNull(REGION)`, `EqualTo(REGION, Sous - Massa - Draa)`,
  `IsNotNull(milieu)` et `EqualTo(milieu, Rural)` directement au lecteur Parquet.
  Les row-groups ne satisfaisant pas les statistiques min/max sont ignores avant
  meme la deserialisation en memoire JVM.

Plan Catalyst (mode='formatted') :
{plan_pushdown}


2. PLAN D'EXECUTION : RATIO D'ACCES AU SECONDAIRE PAR PROVINCE
--------------------------------------------------------------------------------
Commentaire technique :
- `HashAggregate` en deux phases (partielle avant `Exchange` puis finale apres
  `Exchange hashpartitioning(REGION, PROVINCE, 8)`), respectant
  `spark.sql.shuffle.partitions = 8`.
- `ReadSchema` ne lit que `PROVINCE`, `REGION`, `CYCLE`, `milieu`.

Plan Catalyst (mode='formatted') :
{plan_ratio}


3. PLAN D'EXECUTION : CLASSEMENT REGIONAL AVEC FENETRE RANK()
--------------------------------------------------------------------------------
Commentaire technique :
- Double etape : agregation par `(REGION, PROVINCE)` puis repartitionnement par
  `REGION` (`Exchange hashpartitioning(REGION, 8)`) et tri local
  (`Sort [REGION ASC, total_etab DESC]`) avant l'operateur `Window` (`rank()`).

Plan Catalyst (mode='formatted') :
{plan_ranking}
"""
    CATALYST_REPORT_FILE.write_text(catalyst_doc, encoding="utf-8")

    # Resume global console
    total_etab = sum(r["nb_etablissements"] for r in rep_records)
    print(f"Analyses SQL terminees : {total_etab} etablissements analyses.")
    print(f"Provinces evaluees : {len(ratio_records)} | Classements : {len(rank_records)}")
    print(f"Plans Catalyst sauvegardes dans : {CATALYST_REPORT_FILE}")

    spark.stop()


if __name__ == "__main__":
    run_analytics()
