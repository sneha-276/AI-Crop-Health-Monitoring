
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

def main():
    os.makedirs("outputs/model_results", exist_ok=True)

    data = pd.read_csv("outputs/labeled_dataset.csv")

    X = data[["NDVI", "SAVI", "EVI"]]
    y = data["Label"]

    # Same train-test split used by individual models
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    ensemble = VotingClassifier(
        estimators=[
            ("rf", rf),
            ("svm", svm_pipeline)
        ],
        voting="hard"
    )

    print("Training ensemble model...")

    ensemble.fit(X_train, y_train)

    joblib.dump(
        ensemble,
        "outputs/model_results/ensemble_model.pkl"
    )

    print("Ensemble model trained and saved successfully.")

if __name__ == "__main__":
    main()
