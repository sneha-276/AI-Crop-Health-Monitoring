
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

def main():
    model_path = "outputs/model_results/ensemble_model.pkl"

    if not os.path.exists("outputs/labeled_dataset.csv"):
        print("Error: labeled_dataset.csv not found.")
        return

    if not os.path.exists(model_path):
        print("Error: Ensemble model not found. Train it first.")
        return

    print("Loading labeled dataset...")

    data = pd.read_csv("outputs/labeled_dataset.csv")

    X = data[["NDVI", "SAVI", "EVI"]]
    y = data["Label"]

    # Recreate the same train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    print("Loading ensemble model...")

    ensemble = joblib.load(model_path)

    print("Evaluating ensemble model...")

    y_pred = ensemble.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nEnsemble Model Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save evaluation results
    os.makedirs("outputs/model_results", exist_ok=True)

    with open(
        "outputs/model_results/ensemble_evaluation.txt",
        "w"
    ) as file:
        file.write(f"Ensemble Model Accuracy: {accuracy:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(
            classification_report(y_test, y_pred, zero_division=0)
        )
        file.write("\nConfusion Matrix:\n")
        file.write(str(confusion_matrix(y_test, y_pred)))

    print("\nEvaluation results saved successfully.")

if __name__ == "__main__":
    main()
