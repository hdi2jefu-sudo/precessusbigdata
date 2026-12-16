"""Pipeline Spark Structured Streaming (ETL temps reel).

Lit les micro-lots CSV depuis data/stream_input/ avec un StructType explicite,
nettoie et enrichit les donnees via pyspark.sql.functions (sans UDF Python),
et ecrit en Parquet dans data/processed_parquet/ avec checkpointing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STREAM_INPUT_DIR = PROJECT_ROOT / "data" / "stream_input"
PROCESSED_PARQUET_DIR = PROJECT_ROOT / "data" / "processed_parquet"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints"
STREAM_METRICS_FILE = PROJECT_ROOT / "data" / "analytics_outputs" / "streaming_metrics.json"

ETAB_SCHEMA = StructType(
    [
        StructField("ID_ETAB", StringType(), nullable=False),
        StructField("NOM_ETABLISSENTFR", StringType(), nullable=True),
        StructField("NOM_ETABLISSENTAR", StringType(), nullable=True),
        StructField("ADRESSEFR", StringType(), nullable=True),
        StructField("ADRESSEAR", StringType(), nullable=True),
        StructField("TELEPHONE", StringType(), nullable=True),
        StructField("PROVINCE", StringType(), nullable=True),
        StructField("REGION", StringType(), nullable=True),
        StructField("CYCLE", StringType(), nullable=True),
    ]
)


def configure_java_home() -> None:
    """Configure JAVA_HOME si absent (utile sur macOS avec JBR)."""
    if not os.environ.get("JAVA_HOME"):
        jbr_path = Path("/Applications/IntelliJ IDEA.app/Contents/jbr/Contents/Home")
        if jbr_path.exists():
            os.environ["JAVA_HOME"] = str(jbr_path)


def create_spark_session(app_name: str = "MENPS_Structured_Streaming_ETL") -> SparkSession:
    """Cree une SparkSession conforme aux contraintes memoire et partitions."""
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


def run_streaming_etl(continuous: bool = False, max_files_per_trigger: int = 5) -> None:
    """Execute le pipeline Structured Streaming."""
    STREAM_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    STREAM_METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()

    raw_stream = (
        spark.readStream.format("csv")
        .option("header", "true")
        .option("sep", ";")
        .option("encoding", "UTF-8")
        .option("maxFilesPerTrigger", str(max_files_per_trigger))
        .schema(ETAB_SCHEMA)
        .load(str(STREAM_INPUT_DIR))
    )

    addr_upper = F.upper(F.coalesce(F.col("ADRESSEFR"), F.lit("")))
    tel_clean = F.trim(F.coalesce(F.col("TELEPHONE"), F.lit("")))

    enriched_stream = (
        raw_stream.withColumn("NOM_ETABLISSENTFR", F.trim(F.col("NOM_ETABLISSENTFR")))
        .withColumn("ADRESSEFR", F.trim(F.coalesce(F.col("ADRESSEFR"), F.lit(""))))
        .withColumn("PROVINCE", F.trim(F.coalesce(F.col("PROVINCE"), F.lit("NON_RENSEIGNE"))))
        .withColumn("REGION", F.trim(F.coalesce(F.col("REGION"), F.lit("NON_RENSEIGNE"))))
        .withColumn("CYCLE", F.trim(F.col("CYCLE")))
        .withColumn(
            "has_phone",
            (F.length(tel_clean) >= 6) & (~F.upper(tel_clean).isin("NULL", "NONE", "NAN", "0")),
        )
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

    writer = (
        enriched_stream.writeStream.format("parquet")
        .outputMode("append")
        .option("path", str(PROCESSED_PARQUET_DIR))
        .option("checkpointLocation", str(CHECKPOINT_DIR))
    )

    if continuous:
        query = writer.trigger(processingTime="2 seconds").start()
        print("Streaming continu demarre (Ctrl+C pour arreter)...")
        query.awaitTermination()
    else:
        query = writer.trigger(availableNow=True).start()
        query.awaitTermination()

        progress_list = query.recentProgress
        total_input_rows = sum(p.get("numInputRows", 0) for p in progress_list)
        num_batches = len(progress_list)
        input_files_count = len(list(STREAM_INPUT_DIR.glob("batch_*.csv")))

        df_parquet = spark.read.parquet(str(PROCESSED_PARQUET_DIR))
        total_parquet_rows = df_parquet.count()

        metrics = {
            "num_batches_processed": num_batches,
            "input_files_detected": input_files_count,
            "rows_ingested_last_run": total_input_rows,
            "total_parquet_rows": total_parquet_rows,
            "checkpoint_location": str(CHECKPOINT_DIR),
            "parquet_location": str(PROCESSED_PARQUET_DIR),
        }
        STREAM_METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Streaming ETL termine : {total_parquet_rows} lignes en Parquet ({num_batches} micro-batch(s)).")

    spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark Structured Streaming ETL.")
    parser.add_argument("--continuous", action="store_true", help="Mode continu (processingTime=2s)")
    parser.add_argument("--max-files", type=int, default=5, help="Nombre max de fichiers par trigger")
    args = parser.parse_args()

    run_streaming_etl(continuous=args.continuous, max_files_per_trigger=args.max_files)


if __name__ == "__main__":
    main()
