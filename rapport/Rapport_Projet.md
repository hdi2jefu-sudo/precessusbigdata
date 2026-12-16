# Rapport Académique — Processus Décisionnel Big Data
**Filière :** 5e année Ingénierie IA & Data (EMSI)  
**Projet :** Analyse décisionnelle et prédictive des établissements scolaires publics au Maroc (MENPS)  
**Source officielle :** Portail National des Données Ouvertes (`data.gov.ma`) — [Listes des établissements scolaires publics](https://data.gov.ma/data/fr/dataset/listes-des-etablissements-scolaires-publics)

---

## 1. Contexte & Problématique

Le Ministère de l'Éducation Nationale, du Préscolaire et des Sports (MENPS) publie sur `data.gov.ma` le référentiel national des établissements scolaires publics répartis en trois fichiers Excel (`.xls`) correspondant aux trois cycles d'enseignement :
- **Primaire** (`etab-ensprimaire-public-men-2.xls`, feuille `EDATAETABPRIM`, **7 574** établissements) — comportant une anomalie de nommage de colonne (`REGIN` au lieu de `REGION`).
- **Secondaire Collégial** (`etab-ensseccollegial-public.xls`, feuille `EDATAETABCOL`, **1 753** établissements).
- **Secondaire Qualifiant** (`etab-enssecqualifiant-public-men.xls`, feuille `EDATAETABQUAL`, **1 004** établissements).

**Problématique décisionnelle :** Comment unifier ces sources hétérogènes dans un pipeline Big Data tolérant aux pannes, mesurer les déséquilibres territoriaux d'accès au secondaire (collèges et lycées) à travers les **16 régions** et **82 provinces** du Royaume, et fournir des modèles prédictifs et de segmentation pour appuyer la planification des infrastructures scolaires ?

---

## 2. Architecture technique Spark

L'architecture mise en œuvre repose sur **Apache Spark 3.5.5** (`spark.sql.shuffle.partitions = 8`, `spark.driver.memory = 2g`) et suit un découpage modulaire :

1. **Préparation & Harmonisation (`scripts/prepare_data.py`) :**
   - Lecture des 3 classeurs `.xls` via `pandas` + `xlrd`, correction de `REGIN` → `REGION`, normalisation Unicode (`NFC`), harmonisation des espaces autour des tirets géographiques, ajout de `CYCLE` et de la clé `ID_ETAB` (`ETAB_00001` à `ETAB_10331`).
   - Exportation d'un jeu consolidé de **10 331 établissements** dans `data/etablissements_maroc.csv` (UTF-8, séparateur `;`).
2. **Simulation de flux & Ingestion Structured Streaming (`scripts/stream_simulator.py` & `spark_pipeline/streaming_etl.py`) :**
   - Découpage en **21 micro-lots** de 500 lignes (331 pour le dernier lot) déposés dans `data/stream_input/`.
   - Lecture en streaming (`readStream`) avec un **`StructType` explicite** (sans `inferSchema`), enrichissement 100 % natif via `pyspark.sql.functions` (aucune UDF Python) : ajout de `has_phone` (booléen) et `milieu` (`Rural` si `ADRESSEFR` contient `DOUAR`, `COMMUNE RURALE`, `C.R` ou `S/S`, sinon `Urbain`).
   - Écriture en format **Parquet** (`data/processed_parquet/`) avec **checkpointing** (`data/checkpoints/`) en 5 micro-batches (`maxFilesPerTrigger=5`).
3. **Couche Analytique & MLlib (`spark_pipeline/analytics_sql.py` & `spark_pipeline/ml_models.py`) :**
   - Exposition de la vue temporaire SQL `etablissements`, sauvegarde des agrégats en Parquet/JSON et exposition dans un **dashboard Streamlit** (`app/dashboard.py`).

---

## 3. Résultats analytiques & Plans Catalyst

### 3.1 Indicateurs globaux (10 331 établissements)
- **Répartition par cycle :** `Primaire` = **7 574** (73,31 %), `Collegial` = **1 753** (16,97 %), `Qualifiant` = **1 004** (9,72 %).
- **Répartition par milieu :** `Urbain` = **6 950** (67,27 %), `Rural` = **3 381** (32,73 %).
- **Joignabilité téléphonique (`has_phone`) :** **8 628 / 10 331** établissements (83,52 %) disposent d'un numéro valide.

### 3.2 Déficit d'infrastructures secondaires par province
Le ratio d'accès au secondaire $\text{Ratio} = \frac{\text{nb\_collegial} + \text{nb\_qualifiant}}{\text{nb\_primaire}}$ révèle de fortes disparités entre zones rurales et pôles urbains :

| Rang déficit | Région | Province | Primaire | Collégial | Qualifiant | Ratio Sec./Prim. | % Rural |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Marrakech - Tensift - Al Haouz | Chichaoua | 165 | 17 | 9 | **0.1576** | 76,44 % |
| 2 | Sous - Massa - Draa | Sidi ifni | 72 | 7 | 5 | **0.1667** | 59,52 % |
| 3 | Sous - Massa - Draa | Ouarzazate | 120 | 16 | 7 | **0.1917** | 11,89 % |
| 4 | Marrakech - Tensift - Al Haouz | Al Haouz | 170 | 23 | 11 | **0.2000** | 70,59 % |
| 5 | Tanger - Tetouan | Fahs Anjra | 30 | 6 | 0 | **0.2000** | 55,56 % |

À l'opposé, des provinces urbaines comme `Ain Chok` (ratio **0.8000**), `Skhirate Temara` (**0.7436**) ou `Sidi Bernoussi` (**0.7385**) disposent d'une couverture secondaire nettement plus dense. Le classement complet par région est calculé via la fonction de fenêtre `RANK() OVER (PARTITION BY REGION ORDER BY total_etab DESC)`.

### 3.3 Optimisation Catalyst (`rapport/catalyst_plans.txt`)
L'inspection de `.explain(mode="formatted")` sur Parquet confirme deux optimisations majeures :
- **Column Pruning (`ReadSchema`) :** Lors de la requête filtrée sur `REGION = 'Sous - Massa - Draa' AND milieu = 'Rural'`, `Scan parquet` ne lit que les 6 colonnes requises (`ID_ETAB`, `NOM_ETABLISSENTFR`, `PROVINCE`, `REGION`, `CYCLE`, `milieu`), ignorant `NOM_ETABLISSENTAR`, `ADRESSEFR`, `ADRESSEAR`, `TELEPHONE`, `has_phone` et `ingestion_ts`.
- **Predicate Pushdown (`PushedFilters`) :** Catalyst pousse `[EqualTo(REGION,Sous - Massa - Draa), EqualTo(milieu,Rural)]` directement au lecteur Parquet afin d'écarter les *row-groups* non pertinents avant désérialisation.
- **Shuffle & Fenêtrage :** Les agrégations utilisent `HashAggregate` en deux passes séparées par `Exchange hashpartitioning(..., 8)`, et le classement régional utilise `Window` précédé d'un `Sort [REGION ASC, total_etab DESC]`.

---

## 4. Évaluation MLlib & Aide à la décision

### 4.1 Classification du `CYCLE` (`RandomForestClassifier`)
- **Pipeline :** `StringIndexer` (`CYCLE`, `REGION`, `PROVINCE`, `milieu`) → `OneHotEncoder` → `VectorAssembler` (incluant `has_phone_num` et les mots-clés `kw_lycee`, `kw_college`, `kw_ss`, `kw_ecole`) → `RandomForestClassifier` (`numTrees=60`, `maxDepth=10`, split 80/20 avec `seed=42` : **8 322** train / **2 009** test).
- **Métriques observées :**
  - **Accuracy :** **78,20 %** (`0.7820`)
  - **Weighted F1-score :** **72,16 %** (`0.7216`)
- **Matrice de confusion (`['Primaire', 'Collegial', 'Qualifiant']`) :**
  - `Primaire` : **1 475 / 1 475** (100 % de rappel).
  - `Collegial` : **56** bien classés, 249 confondus avec `Primaire`, 17 avec `Qualifiant`.
  - `Qualifiant` : **40** bien classés, 169 confondus avec `Primaire`, 3 avec `Collegial`.
  *(Explication métier : de nombreux collèges et lycées portent des noms de personnalités sans préfixe explicite `COLLEGE` ou `LYCEE`, ce qui rend la classe majoritaire `Primaire` dominante en l'absence de mot-clé discriminant.)*

### 4.2 Segmentation des 82 provinces (`KMeans`, $k=3$)
- **Pipeline :** `VectorAssembler` (`nb_primaire`, `nb_collegial`, `nb_qualifiant`, `ratio_secondaire_primaire`) → `StandardScaler` → `KMeans(k=3, seed=42)`.
- **Score Silhouette :** **0,5121** (séparation nette des profils).

| Cluster | Profil décisionnel | Nb provinces | Moy. total étab. | Moy. ratio sec./prim. | Moy. % Rural |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **Forte densité primaire & déficit secondaire** | 31 | 193,52 | 0,3905 | 32,12 % |
| 1 | **Provinces intermédiaires équilibrées** | 32 | 102,00 | 0,2916 | 38,40 % |
| 2 | **Pôles urbains & fort accès secondaire** | 19 | 56,21 | 0,6799 | 4,42 % |

---

## 5. Limites & Perspectives

- **Limites actuelles :**
  - Le découpage régional correspond à l'ancien référentiel à **16 régions** présent dans les fichiers MENPS bruts (avant la réforme des 12 régions).
  - L'absence d'effectifs d'élèves et de coordonnées GPS (latitude/longitude) limite l'analyse à la densité d'établissements et non à la capacité d'accueil réelle.
  - La détection du milieu `Rural` par mots-clés d'adresse (`DOUAR`, `C.R`, `S/S`) peut sous-estimer certaines communes rurales dont l'adresse est abrégée.
- **Perspectives d'évolution :**
  - Enrichissement par géocodage et jointure avec les données démographiques HCP pour calculer un taux d'encadrement par tranche d'âge.
  - Déploiement du pipeline sur **Databricks** (script `notebooks/Databricks_Version.py` fourni) avec Delta Lake pour la gouvernance et le Time Travel.
  - Ajout d'un modèle de classification textuelle (`Tokenizer` + `HashingTF` + `IDF`) sur `NOM_ETABLISSENTFR` et `NOM_ETABLISSENTAR` pour améliorer le F1-score sur les cycles `Collegial` et `Qualifiant`.
