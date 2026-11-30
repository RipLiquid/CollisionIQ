# CollisionIQ

[![CollisionIQ CI](https://github.com/RipLiquid/CollisionIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/RipLiquid/CollisionIQ/actions/workflows/ci.yml)

CollisionIQ is a Python-based data science and machine learning project that analyzes more than 825,000 Toronto traffic collision records to identify temporal, geographic, and road-user patterns associated with injury collisions.

The project combines data cleaning, exploratory data analysis, geospatial visualization, interactive mapping, feature engineering, and machine learning to classify whether a recorded collision involved an injury.

## Project Overview

CollisionIQ analyzes Toronto traffic collision data from 2014 through 2026 and explores questions such as:

- When do the most traffic collisions occur?
- At what times are collisions more likely to involve injuries?
- Which road users are most strongly associated with injury collisions?
- Which Toronto neighbourhoods record the highest collision counts?
- Where are collision hotspots geographically concentrated?
- Can machine learning classify injury collisions from recorded collision characteristics?

The final model is a class-balanced Logistic Regression pipeline trained on temporal, geographic, and road-user features.

## Key Results

The cleaned dataset contains:

- **825,261 usable collision records**
- **112,294 injury collisions**
- **690,856 records with valid geographic coordinates**
- Approximately **13.6%** of collisions classified as injury collisions

The final machine learning model achieved:

| Metric | Score |
|---|---:|
| Accuracy | ~88.1% |
| Precision | ~56.3% |
| Recall | ~56.4% |
| F1 Score | **0.564** |
| ROC-AUC | **0.787** |
| Average Precision | ~0.53 |

### Confusion Matrix

The final model produced:

```text
[[131558   9778]
 [  9769  12623]]
```

This corresponds to:

- **131,558** correctly classified non-injury collisions
- **12,623** correctly classified injury collisions
- **9,778** false-positive injury classifications
- **9,769** injury collisions missed by the model

## Key Findings

### Road-User Involvement

Pedestrian and bicycle involvement showed the strongest association with injury collisions.

Exploratory analysis found approximately:

- Pedestrian-involved collisions: **~80% injury rate**
- Bicycle-involved collisions: **~74% injury rate**
- Motorcycle-involved collisions: **~36% injury rate**
- Automobile-involved collisions: **~13–14% injury rate**

The Logistic Regression model also identified pedestrian and bicycle involvement as its strongest positive features.

![Injury Collision Rate by Road User](images/injury_rate_by_road_user.png)

### Collision Volume by Hour

Collision volume is highest during the afternoon, particularly around the **3 PM to 5 PM** period.

![Traffic Collisions by Hour](images/collisions_by_hour.png)

However, collision frequency and injury likelihood are not the same.

Evening collisions showed a higher injury percentage despite lower overall collision volume.

![Injury Collision Rate by Hour](images/injury_rate_by_hour.png)

### Collision Trends by Year

Collision records increased from 2014 through 2019 before falling sharply during 2020 and 2021.

Counts subsequently increased again.

![Traffic Collisions by Year](images/collisions_by_year.png)

> The 2026 data represents an incomplete year and should not be directly compared with complete annual totals.

### Day-of-Week Patterns

Friday records the highest overall collision volume, while Sunday records the lowest.

![Traffic Collisions by Day](images/collisions_by_day.png)

Injury rates remain relatively similar throughout the week, with Sunday showing a slightly higher percentage.

![Injury Collision Rate by Day](images/injury_rate_by_day.png)

### Neighbourhood Analysis

The project also identifies neighbourhoods with the largest raw collision counts.

![Top Collision Neighbourhoods](images/top_collision_neighbourhoods.png)

Raw collision totals should not be interpreted directly as neighbourhood risk. Traffic volume, road length, population, intersection density, and other exposure factors are not controlled for in this analysis.

## Geospatial Analysis

CollisionIQ uses longitude and latitude data to visualize collision density across Toronto.

Approximately **134,405 records** contained invalid geographic coordinates and were retained for non-geographic analysis while being excluded from spatial visualizations.

### Overall Collision Density

![Toronto Collision Density](images/collision_density_map.png)

### Injury Collision Density

![Toronto Injury Collision Density](images/injury_collision_density_map.png)

The project also generates an interactive Folium heatmap:

```text
images/collision_heatmap.html
```

The interactive visualization allows users to zoom and explore collision concentrations across Toronto using an OpenStreetMap basemap.

## Machine Learning

### Target

The model classifies:

```text
INJURY_COLLISIONS

0 = Non-Injury Collision
1 = Injury Collision
```

### Features

The final model uses:

- Hour of day
- Month
- Day of week
- Toronto Police division
- Neighbourhood
- Automobile involvement
- Motorcycle involvement
- Passenger involvement
- Bicycle involvement
- Pedestrian involvement

Road-user variables are converted to binary indicators, while categorical variables are processed using one-hot encoding.

### Models Evaluated

Several modeling approaches were tested:

| Model | F1 Score | ROC-AUC |
|---|---:|---:|
| Logistic Regression Baseline | 0.560 | 0.780 |
| Random Forest | 0.560 | 0.780 |
| Feature-Engineered Logistic Regression | 0.559 | 0.785 |
| **Final Cleaned Logistic Regression** | **0.564** | **0.787** |

Increasing model complexity did not substantially improve performance.

Cleaning the modeling dataset and improving feature representation produced a greater benefit than replacing Logistic Regression with Random Forest.

## Model Evaluation

### Confusion Matrix

![CollisionIQ Confusion Matrix](images/confusion_matrix.png)

### ROC Curve

![CollisionIQ ROC Curve](images/roc_curve.png)

The final model achieved a ROC-AUC of approximately **0.787**, indicating useful separation between injury and non-injury collision records.

### Precision-Recall Curve

![CollisionIQ Precision-Recall Curve](images/precision_recall_curve.png)

Because injury collisions represent a minority of the dataset, Precision-Recall performance provides additional insight beyond accuracy alone.

The model achieved an Average Precision score of approximately **0.53**.

## Feature Importance

Logistic Regression coefficients were examined to understand which features were most strongly associated with injury classifications.

The largest positive coefficients included:

1. Pedestrian involvement
2. Bicycle involvement
3. Passenger involvement
4. Motorcycle involvement
5. Automobile involvement

![Model Feature Importance](images/model_feature_importance.png)

These coefficients represent associations within the model and should not be interpreted as causal relationships.

## Data Cleaning

The raw dataset required several preprocessing steps:

- Parsed approximately 825,000 GeoJSON features
- Converted collision dates from millisecond timestamps
- Converted year and hour columns to numeric values
- Replaced artificial `"None"` strings with missing values
- Converted missing fatality values to zero
- Identified invalid `(0, 0)` geographic coordinates
- Preserved non-geographic records for statistical analysis
- Removed four records with unusable injury target values
- Identified 6,622 records where all road-user fields contained `N/R`
- Excluded those `N/R` records from the final modeling dataset
- Converted road-user features into binary indicators

## Project Structure

```text
CollisionIQ/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── images/
│   ├── collisions_by_day.png
│   ├── collisions_by_hour.png
│   ├── collisions_by_year.png
│   ├── injury_rate_by_day.png
│   ├── injury_rate_by_hour.png
│   ├── injury_rate_by_road_user.png
│   ├── top_collision_neighbourhoods.png
│   ├── collision_density_map.png
│   ├── injury_collision_density_map.png
│   ├── collision_heatmap.html
│   ├── model_feature_importance.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
│
├── models/
│   └── collisioniq_model.joblib
│
├── notebooks/
│
├── src/
│   ├── inspect_data.py
│   ├── audit_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── eda_part2.py
│   ├── hotspot_analysis.py
│   ├── interactive_map.py
│   ├── train_model.py
│   ├── compare_models.py
│   ├── feature_model.py
│   ├── feature_importance.py
│   └── final_model.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Folium
- Joblib
- GeoJSON
- Jupyter
- Git
- GitHub
- GitHub Actions

## Continuous Integration

CollisionIQ uses **GitHub Actions** for automated continuous integration.

The CI workflow runs automatically on:

- Pushes to `main`
- Pull requests targeting `main`

The workflow validates the project on:

- Python 3.11
- Python 3.12

The CI pipeline performs the following checks:

- Checks out the latest repository code
- Installs dependencies from `requirements.txt`
- Verifies required Python packages can be imported
- Compiles Python source files to detect syntax errors
- Loads the saved `collisioniq_model.joblib` model to confirm compatibility

The workflow configuration is located at:

```text
.github/workflows/ci.yml
```

The current CI status can be viewed through the GitHub Actions tab or through the status badge at the top of this README.

## Installation

Use Python 3.11 or 3.12, the versions validated in [CI](.github/workflows/ci.yml).

```bash
git clone https://github.com/RipLiquid/CollisionIQ.git
cd CollisionIQ
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. On macOS or Linux, run `.venv/bin/python -m pip install -r requirements.txt`. Use the same environment's Python executable for the analysis commands.

## Running the Project

### Inspect the Dataset

```bash
python src/inspect_data.py
```

### Audit Data Quality

```bash
python src/audit_data.py
```

### Clean the Raw Data

```bash
python src/clean_data.py
```

### Run Exploratory Data Analysis

```bash
python src/eda.py
python src/eda_part2.py
```

### Generate Geographic Density Maps

```bash
python src/hotspot_analysis.py
```

### Generate the Interactive Heatmap

```bash
python src/interactive_map.py
```

### Train the Baseline Model

```bash
python src/train_model.py
```

### Compare Machine Learning Models

```bash
python src/compare_models.py
```

### Run Feature Engineering Experiment

```bash
python src/feature_model.py
```

### Analyze Model Feature Importance

```bash
python src/feature_importance.py
```

### Train and Evaluate the Final Model

```bash
python src/final_model.py
```

## Saved Model

The trained Scikit-learn pipeline is stored at:

```text
models/collisioniq_model.joblib
```

It can be loaded using:

```python
import joblib

model = joblib.load(
    "models/collisioniq_model.joblib"
)
```

The saved object includes both preprocessing and Logistic Regression classification steps.

Because the preprocessing pipeline is stored with the classifier, new data can be passed through the same transformations used during training.

## Dataset

CollisionIQ uses the **Toronto Police Service Traffic Collisions** dataset made available through the City of Toronto Open Data portal.

The raw dataset is not included in this repository because of its large file size.

Users should download the dataset separately and place the GeoJSON file at:

```text
data/raw/traffic_collisions.geojson
```

Running:

```bash
python src/clean_data.py
```

will generate the processed dataset used by the analysis scripts.
