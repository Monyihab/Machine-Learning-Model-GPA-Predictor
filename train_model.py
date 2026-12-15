import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

DATA_PATH = os.path.join(BASE_DIR, "Student_performance_data.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Student_performance_data.csv not found. Place it next to train_model.py."
    )

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

df = df.drop(columns=["StudentID"], errors="ignore")
df = df.dropna().copy()
df["GradeClass"] = df["GradeClass"].astype(int)

FEATURES = [
    c for c in df.columns
    if c not in ["GPA", "GradeClass"]
]

X = df[FEATURES]
y_gpa = df["GPA"]
y_grade = df["GradeClass"]

X_train, X_test, y_gpa_train, y_gpa_test, y_grade_train, y_grade_test = (
    train_test_split(
        X,
        y_gpa,
        y_grade,
        test_size=0.2,
        random_state=42,
        stratify=y_grade
    )
)

# --------------------------------------------------
# REGRESSION MODELS
# --------------------------------------------------

reg_models = {
    "Linear Regression": Pipeline([
        ("scale", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=6,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)

reg_results = []

for name, model in reg_models.items():
    cv_scores = cross_val_score(
        model, X_train, y_gpa_train,
        cv=kf, scoring="r2"
    )

    model.fit(X_train, y_gpa_train)

    predictions = np.clip(model.predict(X_test), 0, 4)

    reg_results.append({
        "Model": name,
        "CV R2": float(cv_scores.mean()),
        "Test R2": float(r2_score(y_gpa_test, predictions)),
        "MAE": float(mean_absolute_error(y_gpa_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_gpa_test, predictions)))
    })

reg_df = pd.DataFrame(reg_results)


def pick_best(results, score_col, tolerance=0.005):
    """Choose the model on cross-validation (never on the test set).
    If several models are within `tolerance` of the top CV score, prefer the
    simplest one (the order of `results` goes from simplest to most complex)."""
    top = results[score_col].max()
    for _, row in results.iterrows():
        if row[score_col] >= top - tolerance:
            return row["Model"]


best_reg_name = pick_best(reg_df, "CV R2")
best_reg_model = reg_models[best_reg_name]

# --------------------------------------------------
# CLASSIFICATION MODELS
# --------------------------------------------------

clf_models = {
    "Logistic Regression": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

clf_results = []

for name, model in clf_models.items():
    cv_scores = cross_val_score(
        model, X_train, y_grade_train,
        cv=skf, scoring="accuracy"
    )

    model.fit(X_train, y_grade_train)
    predictions = model.predict(X_test)

    clf_results.append({
        "Model": name,
        "CV Accuracy": float(cv_scores.mean()),
        "Test Accuracy": float(accuracy_score(y_grade_test, predictions)),
        "Precision": float(precision_score(
            y_grade_test, predictions, average="weighted", zero_division=0
        )),
        "Recall": float(recall_score(
            y_grade_test, predictions, average="weighted", zero_division=0
        )),
        "F1 Score": float(f1_score(
            y_grade_test, predictions, average="weighted", zero_division=0
        )),
        "Macro F1": float(f1_score(
            y_grade_test, predictions, average="macro", zero_division=0
        ))
    })

clf_df = pd.DataFrame(clf_results)
best_clf_name = pick_best(clf_df, "CV Accuracy")
best_clf_model = clf_models[best_clf_name]

# --------------------------------------------------
# SAVE MODELS AND INFORMATION
# --------------------------------------------------

joblib.dump(best_reg_model, os.path.join(MODEL_DIR, "gpa_model.pkl"))
joblib.dump(best_clf_model, os.path.join(MODEL_DIR, "grade_model.pkl"))

metadata = {
    "features": FEATURES,
    "best_regression_model": best_reg_name,
    "best_classification_model": best_clf_name,
    "grade_labels": {
        "0": "A",
        "1": "B",
        "2": "C",
        "3": "D",
        "4": "F"
    },
    "regression_results": reg_results,
    "classification_results": clf_results,
    "selection_rule": "best CV score; ties within 0.005 go to the simpler model",
    "dataset_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test))
}

with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=4)

print("\n====================================")
print("       GPA PREDICTOR TRAINING")
print("====================================")

print("\nREGRESSION RESULTS")
print(reg_df.to_string(index=False))

print("\nBest regression model:", best_reg_name)

print("\nCLASSIFICATION RESULTS")
print(clf_df.to_string(index=False))

print("\nBest classification model:", best_clf_name)

print("\nModels saved successfully!")
print("Location:", MODEL_DIR)