"""Modelisation Spark MLlib : Classification (RandomForest) et Clustering (KMeans).

1. Classification : Predit CYCLE (Primaire, Collegial, Qualifiant) a partir de
   REGION, PROVINCE, milieu, has_phone et mots-cles extraits de NOM_ETABLISSENTFR.
   Sauvegarde le PipelineModel dans models/rf_cycle_model et les metriques en JSON.
2. Clustering : Segmente les 82 provinces avec KMeans (k=3) selon leur profil
   scolaire (nb_primaire, nb_collegial, nb_qualifiant, ratio_secondaire_primaire).
   Sauvegarde les resultats dans data/analytics_outputs/clusters_provinces.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PARQUET_DIR = PROJECT_ROOT / "data" / "processed_parquet"
RATIO_PARQUET_PATH = PROJECT_ROOT / "data" / "analytics_outputs" / "ratio_secondaire_provinces.parquet"
RF_MODEL_DIR = PROJECT_ROOT / "models" / "rf_cycle_model"
CLF_METRICS_FILE = PROJECT_ROOT / "data" / "analytics_outputs" / "classification_metrics.json"
CLUSTERS_JSON_FILE = PROJECT_ROOT / "data" / "analytics_outputs" / "clusters_provinces.json"


def configure_java_home() -> None:
    """Configure JAVA_HOME si absent (utile sur macOS avec JBR)."""
    if not os.environ.get("JAVA_HOME"):
        jbr_path = Path("/Applications/IntelliJ IDEA.app/Contents/jbr/Contents/Home")
        if jbr_path.exists():
            os.environ["JAVA_HOME"] = str(jbr_path)


def create_spark_session(app_name: str = "MENPS_MLlib_Models") -> SparkSession:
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


def add_name_keyword_features(df: DataFrame) -> DataFrame:
    """Extrait les indicateurs de mots-cles du nom d'etablissement sans UDF Python."""
    nom_upper = F.upper(F.coalesce(F.col("NOM_ETABLISSENTFR"), F.lit("")))
    return (
        df.withColumn(
            "kw_lycee",
            F.when(nom_upper.contains("LYCEE") | nom_upper.startswith("L "), 1.0).otherwise(0.0),
        )
        .withColumn(
            "kw_college",
            F.when(nom_upper.contains("COLLEGE") | nom_upper.startswith("C "), 1.0).otherwise(0.0),
        )
        .withColumn(
            "kw_ss",
            F.when(nom_upper.contains("S/S") | nom_upper.contains("SECTEUR SCOLAIRE"), 1.0).otherwise(0.0),
        )
        .withColumn(
            "kw_ecole",
            F.when(nom_upper.contains("ECOLE") | nom_upper.contains("GROUPE SCOLAIRE"), 1.0).otherwise(0.0),
        )
        .withColumn("has_phone_num", F.when(F.col("has_phone") == True, 1.0).otherwise(0.0))  # noqa: E712
    )


def train_classification_model(spark: SparkSession, df_raw: DataFrame) -> dict:
    """Entraine et evalue RandomForestClassifier pour predire CYCLE."""
    df_feat = add_name_keyword_features(df_raw).select(
        "REGION",
        "PROVINCE",
        "milieu",
        "has_phone_num",
        "kw_lycee",
        "kw_college",
        "kw_ss",
        "kw_ecole",
        "CYCLE",
    )

    train_df, test_df = df_feat.randomSplit([0.8, 0.2], seed=42)

    label_indexer = StringIndexer(inputCol="CYCLE", outputCol="label", handleInvalid="keep")
    region_indexer = StringIndexer(inputCol="REGION", outputCol="region_idx", handleInvalid="keep")
    province_indexer = StringIndexer(inputCol="PROVINCE", outputCol="province_idx", handleInvalid="keep")
    milieu_indexer = StringIndexer(inputCol="milieu", outputCol="milieu_idx", handleInvalid="keep")

    encoder = OneHotEncoder(
        inputCols=["region_idx", "province_idx", "milieu_idx"],
        outputCols=["region_vec", "province_vec", "milieu_vec"],
        handleInvalid="keep",
    )

    assembler = VectorAssembler(
        inputCols=[
            "region_vec",
            "province_vec",
            "milieu_vec",
            "has_phone_num",
            "kw_lycee",
            "kw_college",
            "kw_ss",
            "kw_ecole",
        ],
        outputCol="features",
    )

    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        numTrees=60,
        maxDepth=10,
        seed=42,
    )

    pipeline = Pipeline(
        stages=[
            label_indexer,
            region_indexer,
            province_indexer,
            milieu_indexer,
            encoder,
            assembler,
            rf,
        ]
    )

    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    acc_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )

    accuracy = float(acc_eval.evaluate(predictions))
    weighted_f1 = float(f1_eval.evaluate(predictions))

    labels = list(model.stages[0].labels)
    cm_rows = (
        predictions.groupBy("label", "prediction")
        .count()
        .toPandas()
        .to_dict(orient="records")
    )

    n_classes = len(labels)
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for row in cm_rows:
        true_i = int(row["label"])
        pred_i = int(row["prediction"])
        if true_i < n_classes and pred_i < n_classes:
            matrix[true_i][pred_i] = int(row["count"])

    RF_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(str(RF_MODEL_DIR))

    metrics = {
        "model_type": "RandomForestClassifier",
        "num_trees": 60,
        "max_depth": 10,
        "train_rows": train_df.count(),
        "test_rows": test_df.count(),
        "accuracy": round(accuracy, 4),
        "weighted_f1": round(weighted_f1, 4),
        "labels": labels,
        "confusion_matrix": matrix,
    }
    CLF_METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Classification] Accuracy={accuracy:.4f} | Weighted F1={weighted_f1:.4f}")
    print(f"[Classification] Modele sauvegarde : {RF_MODEL_DIR}")
    return metrics


def train_clustering_model(spark: SparkSession) -> list[dict]:
    """Segmente les 82 provinces avec KMeans (k=3) et sauvegarde en JSON."""
    if not RATIO_PARQUET_PATH.exists():
        raise FileNotFoundError(f"Sortie SQL introuvable : {RATIO_PARQUET_PATH}")

    df_prov = spark.read.parquet(str(RATIO_PARQUET_PATH)).fillna(0.0, subset=["ratio_secondaire_primaire"])

    assembler = VectorAssembler(
        inputCols=["nb_primaire", "nb_collegial", "nb_qualifiant", "ratio_secondaire_primaire"],
        outputCol="raw_features",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="scaled_features",
        withStd=True,
        withMean=True,
    )
    kmeans = KMeans(
        featuresCol="scaled_features",
        predictionCol="cluster_id",
        k=3,
        seed=42,
        maxIter=30,
    )

    pipeline = Pipeline(stages=[assembler, scaler, kmeans])
    model = pipeline.fit(df_prov)
    clustered = model.transform(df_prov)

    evaluator = ClusteringEvaluator(
        featuresCol="scaled_features",
        predictionCol="cluster_id",
        metricName="silhouette",
    )
    silhouette = float(evaluator.evaluate(clustered))

    pdf = clustered.select(
        "REGION",
        "PROVINCE",
        "nb_primaire",
        "nb_collegial",
        "nb_qualifiant",
        "total_etab",
        "ratio_secondaire_primaire",
        "pct_rural",
        "cluster_id",
    ).toPandas()

    # Nommage metier deterministe des 3 clusters selon les moyennes observees
    summary = (
        pdf.groupby("cluster_id")
        .agg(
            avg_total=("total_etab", "mean"),
            avg_ratio=("ratio_secondaire_primaire", "mean"),
            avg_rural=("pct_rural", "mean"),
        )
        .reset_index()
    )

    # Le cluster avec le plus grand avg_ratio est "Pole urbain / fort acces secondaire",
    # celui avec le plus grand avg_total (hors urbain) est "Forte densite primaire / deficit secondaire",
    # et le troisieme est "Profil intermediaire".
    ordered_by_ratio = summary.sort_values("avg_ratio", ascending=False)["cluster_id"].tolist()
    top_ratio_cid = ordered_by_ratio[0]
    remaining = summary[summary["cluster_id"] != top_ratio_cid].sort_values("avg_total", ascending=False)
    high_prim_cid = remaining["cluster_id"].iloc[0]
    mid_cid = remaining["cluster_id"].iloc[1]

    cluster_labels = {
        int(top_ratio_cid): "Poles urbains & fort acces secondaire",
        int(high_prim_cid): "Forte densite primaire & deficit secondaire",
        int(mid_cid): "Provinces intermediaires equilibrees",
    }
    pdf["profil_decisionnel"] = pdf["cluster_id"].map(cluster_labels)

    payload = {
        "k": 3,
        "silhouette_score": round(silhouette, 4),
        "cluster_profiles": [
            {
                "cluster_id": int(row["cluster_id"]),
                "profil_decisionnel": cluster_labels[int(row["cluster_id"])],
                "nb_provinces": int((pdf["cluster_id"] == row["cluster_id"]).sum()),
                "avg_total_etab": round(float(row["avg_total"]), 2),
                "avg_ratio_secondaire": round(float(row["avg_ratio"]), 4),
                "avg_pct_rural": round(float(row["avg_rural"]), 2),
            }
            for _, row in summary.iterrows()
        ],
        "provinces": pdf.to_dict(orient="records"),
    }

    CLUSTERS_JSON_FILE.parent.mkdir(parents=True, exist_ok=True)
    CLUSTERS_JSON_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"[Clustering KMeans k=3] Silhouette={silhouette:.4f} | Provinces={len(pdf)}")
    print(f"[Clustering] Resultats sauvegardes : {CLUSTERS_JSON_FILE}")
    return payload["provinces"]


def main() -> None:
    if not PROCESSED_PARQUET_DIR.exists():
        raise FileNotFoundError(f"Parquet introuvable : {PROCESSED_PARQUET_DIR}")

    spark = create_spark_session()
    df_raw = spark.read.parquet(str(PROCESSED_PARQUET_DIR))

    train_classification_model(spark, df_raw)
    train_clustering_model(spark)

    spark.stop()


if __name__ == "__main__":
    main()
