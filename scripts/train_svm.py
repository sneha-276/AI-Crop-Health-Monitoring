
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

def main():
    os.makedirs("outputs/model_results", exist_ok=True)

    data = pd.read_csv("outputs/labeled_dataset.csv")

    X = data[["NDVI", "SAVI", "EVI"]]
    y = data["Label"]

    # Use the same split as Random Forest
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    svm_pipeline.fit(X_train, y_train)

    joblib.dump(svm_pipeline, "outputs/model_results/svm.pkl")

    print("SVM model pipeline trained and saved successfully.")

if __name__ == "__main__":
    main()
