# Processus Décisionnel Big Data — Établissements Scolaires Publics (Maroc / MENPS)

Projet de contrôle **Processus décisionnel Big Data** (EMSI — 5e année IA & Data).

- **Source officielle :** Portail National des Données Ouvertes (`data.gov.ma`) — Ministère de l'Éducation Nationale, du Préscolaire et des Sports (MENPS).
- **Fiche dataset :** https://data.gov.ma/data/fr/dataset/listes-des-etablissements-scolaires-publics

## Architecture du projet

```text
processus_bigdata/
├── raw_data/                         # 3 fichiers .xls officiels (MENPS)
├── scripts/
│   ├── prepare_data.py               # Fusion .xls -> data/etablissements_maroc.csv (UTF-8, ;)
│   └── stream_simulator.py           # Découpage en micro-lots de 500 lignes (--instant ou 2s)
├── spark_pipeline/
│   ├── streaming_etl.py              # Spark Structured Streaming (StructType explicite -> Parquet)
│   ├── analytics_sql.py              # Analyses Spark SQL + plans Catalyst (Predicate Pushdown)
│   └── ml_models.py                  # MLlib : RandomForestClassifier + KMeans (k=3)
├── app/
│   └── dashboard.py                  # Dashboard interactif Streamlit (3 onglets)
├── notebooks/
│   ├── Projet_BigData_Spark_Education.ipynb
│   └── Databricks_Version.py         # Script prêt pour Databricks Community/Free Edition
├── rapport/
│   ├── Rapport_Projet.md             # Rapport académique complet (5 parties)
│   └── catalyst_plans.txt            # Plans d'exécution Catalyst commentés
├── data/                             # Données générées (CSV, stream_input, Parquet, checkpoints, JSON)
└── models/                           # Modèle Spark MLlib sauvegardé (rf_cycle_model)
```

## Prérequis système

- **Python 3.9+**
- **Java JDK 11, 17 ou 21** (requis par Apache Spark ; `JAVA_HOME` configuré)
- **Note spécifique Windows :** Apache Spark sur Windows nécessite `winutils.exe` et `hadoop.dll` dans `%HADOOP_HOME%\bin` (par exemple `C:\hadoop\bin` avec la variable d'environnement `HADOOP_HOME=C:\hadoop`) afin d'éviter les erreurs `ExitCodeException` lors de l'écriture Parquet/Checkpoints.

## Installation (macOS / Linux / Windows)

```bash
python3 -m venv .venv

# macOS / Linux :
source .venv/bin/activate
# Windows PowerShell :
# .venv\Scripts\Activate.ps1

pip install pyspark pandas xlrd streamlit plotly nbconvert ipykernel jupyter
```

## Exécution pas à pas du pipeline

1. **Préparation et fusion des données brutes :**
   ```bash
   python scripts/prepare_data.py
   ```
2. **Génération des micro-lots (mode automatisé instantané, ou temps réel toutes les 2s sans `--instant`) :**
   ```bash
   python scripts/stream_simulator.py --instant
   ```
3. **Pipeline Spark Structured Streaming (ingestion Parquet + checkpointing) :**
   ```bash
   python spark_pipeline/streaming_etl.py
   ```
   *(Ajouter `--continuous` pour exécuter en mode flux continu toutes les 2 secondes.)*
4. **Analyses décisionnelles Spark SQL & Plans Catalyst :**
   ```bash
   python spark_pipeline/analytics_sql.py
   ```
5. **Entraînement & évaluation Spark MLlib (Classification + Clustering) :**
   ```bash
   python spark_pipeline/ml_models.py
   ```
6. **Lancement du Dashboard interactif Streamlit :**
   ```bash
   streamlit run app/dashboard.py
   ```
7. **Exécution du Notebook Jupyter :**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/Projet_BigData_Spark_Education.ipynb
   ```
