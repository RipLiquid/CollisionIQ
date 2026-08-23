import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# -----------------------------------
# 1. Load data
# -----------------------------------

df = pd.read_csv(
    "data/processed/traffic_collisions_clean.csv"
)


# -----------------------------------
# 2. Target
# -----------------------------------

df["TARGET"] = (
    df["INJURY_COLLISIONS"] == "YES"
).astype(int)


# -----------------------------------
# 3. Features
# -----------------------------------

features = [
    "OCC_HOUR",
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN"
]


X = df[features]
y = df["TARGET"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


numeric_features = [
    "OCC_HOUR"
]


categorical_features = [
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN"
]


# -----------------------------------
# 4. Preprocessing
# -----------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            "passthrough",
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# -----------------------------------
# 5. Train model
# -----------------------------------

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                solver="saga"
            )
        )
    ]
)


print("Training model...")

model.fit(
    X_train,
    y_train
)


# -----------------------------------
# 6. Get transformed feature names
# -----------------------------------

feature_names = (
    model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)


# -----------------------------------
# 7. Get coefficients
# -----------------------------------

coefficients = (
    model
    .named_steps["classifier"]
    .coef_[0]
)


importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})


importance["Absolute_Coefficient"] = (
    importance["Coefficient"].abs()
)


importance = importance.sort_values(
    "Absolute_Coefficient",
    ascending=False
)


# -----------------------------------
# 8. Display strongest features
# -----------------------------------

print("\n=== TOP 20 MODEL FEATURES ===")

print(
    importance[
        ["Feature", "Coefficient"]
    ].head(20)
)


# -----------------------------------
# 9. Plot strongest features
# -----------------------------------

top_features = (
    importance.head(15)
    .sort_values("Coefficient")
)


plt.figure(figsize=(11, 8))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.title(
    "Strongest Logistic Regression Features"
)

plt.xlabel(
    "Logistic Regression Coefficient"
)

plt.ylabel(
    "Feature"
)

plt.tight_layout()

plt.savefig(
    "images/model_feature_importance.png",
    dpi=300
)

plt.show()

