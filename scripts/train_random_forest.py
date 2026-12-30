
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def main():
    os.makedirs("outputs/model_results", exist_ok=True)

    data = pd.read_csv("outputs/labeled_dataset.csv")

    X = data[["NDVI", "SAVI", "EVI"]]
    y = data["Label"]

    # Consistent training split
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

    rf.fit(X_train, y_train)

    joblib.dump(rf, "outputs/model_results/random_forest.pkl")

    print("Random Forest trained and saved successfully.")

if __name__ == "__main__":
    main()
