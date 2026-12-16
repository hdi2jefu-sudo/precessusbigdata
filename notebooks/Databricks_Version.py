# Databricks notebook source
# MAGIC %md
# MAGIC # Processus Décisionnel Big Data — Établissements Scolaires Publics (Maroc / MENPS)
# MAGIC **Source officielle :** `data.gov.ma` — Ministère de l'Éducation Nationale, du Préscolaire et des Sports (MENPS)
# MAGIC
# MAGIC Ce script au format Databricks (`# COMMAND ----------`) est prêt à être importé dans **Databricks Community / Free Edition** (File -> Import).
# MAGIC Il couvre :
# MAGIC 1. Chargement & Harmonisation (`etablissements_maroc.csv` ou tables DBFS / Volumes)
# MAGIC 2. Spark Structured Streaming avec `StructType` explicite et checkpointing
# MAGIC 3. Spark SQL (répartition, ratio d'accès au secondaire, `RANK() OVER`)
# MAGIC 4. Plans d'exécution Catalyst (Predicate Pushdown & Column Pruning)
# MAGIC 5. Spark MLlib (`RandomForestClassifier` + `KMeans` k=3)

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler

# Sur Databricks, `spark` est deja pre-initialise.
# On configure uniquement le nombre de partitions shuffle selon le cahier des charges.
spark.conf.set("spark.sql.shuffle.partitions", "8")
print(f"Spark version : {spark.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration des chemins DBFS / Unity Catalog Volumes
# MAGIC Uploadez le fichier `data/etablissements_maroc.csv` (ou les micro-lots `batch_*.csv`) dans `/FileStore/menps/` (Community Edition) ou dans un Volume Unity Catalog.

# COMMAND ----------

BASE_PATH = "/FileStore/menps"
STREAM_INPUT_PATH = f"{BASE_PATH}/stream_input"
PARQUET_OUTPUT_PATH = f"{BASE_PATH}/processed_parquet"
CHECKPOINT_PATH = f"{BASE_PATH}/checkpoints"
MODEL_OUTPUT_PATH = f"{BASE_PATH}/models/rf_cycle_model"

ETAB_SCHEMA = StructType([
    StructField("ID_ETAB", StringType(), nullable=False),
    StructField("NOM_ETABLISSENTFR", StringType(), nullable=True),
    StructField("NOM_ETABLISSENTAR", StringType(), nullable=True),
    StructField("ADRESSEFR", StringType(), nullable=True),
    StructField("ADRESSEAR", StringType(), nullable=True),
    StructField("TELEPHONE", StringType(), nullable=True),
    StructField("PROVINCE", StringType(), nullable=True),
    StructField("REGION", StringType(), nullable=True),
    StructField("CYCLE", StringType(), nullable=True),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Spark Structured Streaming (ETL sans UDF Python)

# COMMAND ----------

raw_stream = (
    spark.readStream.format("csv")
    .option("header", "true")
    .option("sep", ";")
    .option("encoding", "UTF-8")
    .schema(ETAB_SCHEMA)
    .load(STREAM_INPUT_PATH)
)

addr_upper = F.upper(F.coalesce(F.col("ADRESSEFR"), F.lit("")))
tel_clean = F.trim(F.coalesce(F.col("TELEPHONE"), F.lit("")))

enriched_stream = (
    raw_stream
    .withColumn("has_phone", (F.length(tel_clean) >= 6) & (~F.upper(tel_clean).isin("NULL", "NONE", "NAN", "0")))
    .withColumn(
        "milieu",
        F.when(
            addr_upper.contains("DOUAR")
            | addr_upper.contains("COMMUNE RURALE")
            | addr_upper.contains("C.R")
            | addr_upper.contains("S/S"),
            F.lit("Rural"),
        ).otherwise(F.lit("Urbain")),
    )
    .withColumn("ingestion_ts", F.current_timestamp())
)

query = (
    enriched_stream.writeStream.format("parquet")
    .outputMode("append")
    .option("path", PARQUET_OUTPUT_PATH)
    .option("checkpointLocation", CHECKPOINT_PATH)
    .trigger(availableNow=True)
    .start()
)
query.awaitTermination()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Analyses Décisionnelles Spark SQL & Plans Catalyst

# COMMAND ----------

df_etab = spark.read.parquet(PARQUET_OUTPUT_PATH)
df_etab.createOrReplaceTempView("etablissements")

# a) Repartition par REGION, CYCLE et milieu
df_rep = spark.sql("""
    SELECT REGION, CYCLE, milieu, COUNT(*) AS nb_etablissements
    FROM etablissements
    GROUP BY REGION, CYCLE, milieu
    ORDER BY REGION, CYCLE, milieu
""")
display(df_rep)

# COMMAND ----------

# b) Ratio d'acces au secondaire par province
df_ratio = spark.sql("""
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
        ) AS ratio_secondaire_primaire
    FROM etablissements
    GROUP BY REGION, PROVINCE
    ORDER BY ratio_secondaire_primaire ASC
""")
display(df_ratio)

# COMMAND ----------

# c) Classement des provinces par region via fonction de fenetre RANK()
df_rank = spark.sql("""
    WITH prov AS (
        SELECT REGION, PROVINCE, COUNT(*) AS total_etab
        FROM etablissements
        GROUP BY REGION, PROVINCE
    )
    SELECT
        REGION,
        PROVINCE,
        total_etab,
        RANK() OVER (PARTITION BY REGION ORDER BY total_etab DESC) AS rang_regional
    FROM prov
    ORDER BY REGION, rang_regional
""")
display(df_rank)

# COMMAND ----------

# d) Inspection Catalyst : Predicate Pushdown & Column Pruning
df_pushdown = spark.sql("""
    SELECT ID_ETAB, NOM_ETABLISSENTFR, PROVINCE, CYCLE
    FROM etablissements
    WHERE REGION = 'Sous - Massa - Draa' AND milieu = 'Rural'
""")
df_pushdown.explain(mode="formatted")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Spark MLlib : Classification (RandomForest) & Clustering (KMeans)

# COMMAND ----------

nom_upper = F.upper(F.coalesce(F.col("NOM_ETABLISSENTFR"), F.lit("")))
df_ml = (
    df_etab
    .withColumn("kw_lycee", F.when(nom_upper.contains("LYCEE") | nom_upper.startswith("L "), 1.0).otherwise(0.0))
    .withColumn("kw_college", F.when(nom_upper.contains("COLLEGE") | nom_upper.startswith("C "), 1.0).otherwise(0.0))
    .withColumn("kw_ss", F.when(nom_upper.contains("S/S") | nom_upper.contains("SECTEUR SCOLAIRE"), 1.0).otherwise(0.0))
    .withColumn("kw_ecole", F.when(nom_upper.contains("ECOLE") | nom_upper.contains("GROUPE SCOLAIRE"), 1.0).otherwise(0.0))
    .withColumn("has_phone_num", F.when(F.col("has_phone") == True, 1.0).otherwise(0.0))
)

train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)

pipeline_rf = Pipeline(stages=[
    StringIndexer(inputCol="CYCLE", outputCol="label", handleInvalid="keep"),
    StringIndexer(inputCol="REGION", outputCol="region_idx", handleInvalid="keep"),
    StringIndexer(inputCol="PROVINCE", outputCol="province_idx", handleInvalid="keep"),
    StringIndexer(inputCol="milieu", outputCol="milieu_idx", handleInvalid="keep"),
    OneHotEncoder(
        inputCols=["region_idx", "province_idx", "milieu_idx"],
        outputCols=["region_vec", "province_vec", "milieu_vec"],
        handleInvalid="keep",
    ),
    VectorAssembler(
        inputCols=["region_vec", "province_vec", "milieu_vec", "has_phone_num", "kw_lycee", "kw_college", "kw_ss", "kw_ecole"],
        outputCol="features",
    ),
    RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=60, maxDepth=10, seed=42),
])

rf_model = pipeline_rf.fit(train_df)
preds = rf_model.transform(test_df)

acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy").evaluate(preds)
f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1").evaluate(preds)
print(f"RandomForest -> Accuracy: {acc:.4f} | Weighted F1: {f1:.4f}")

rf_model.write().overwrite().save(MODEL_OUTPUT_PATH)

# COMMAND ----------

# Clustering KMeans (k=3) sur les 82 provinces
df_prov = df_ratio.fillna(0.0, subset=["ratio_secondaire_primaire"])
pipeline_km = Pipeline(stages=[
    VectorAssembler(inputCols=["nb_primaire", "nb_collegial", "nb_qualifiant", "ratio_secondaire_primaire"], outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="scaled_features", withStd=True, withMean=True),
    KMeans(featuresCol="scaled_features", predictionCol="cluster_id", k=3, seed=42),
])

km_model = pipeline_km.fit(df_prov)
df_clusters = km_model.transform(df_prov)
sil = ClusteringEvaluator(featuresCol="scaled_features", predictionCol="cluster_id", metricName="silhouette").evaluate(df_clusters)
print(f"KMeans (k=3) -> Silhouette Score: {sil:.4f}")
display(df_clusters.select("REGION", "PROVINCE", "nb_primaire", "nb_collegial", "nb_qualifiant", "ratio_secondaire_primaire", "cluster_id"))
