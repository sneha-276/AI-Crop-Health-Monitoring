import pandas as pd
import joblib

# Load trained ensemble model
ensemble = joblib.load("outputs/model_results/ensemble_model.pkl")

# Load new region dataset
data = pd.read_csv("outputs/final_dataset.csv")   

X = data[["NDVI", "SAVI", "EVI"]]

# Predict
predictions = ensemble.predict(X)

# Add predictions
data["Crop_Health"] = predictions

# Save results
data.to_csv("outputs/predicted_crop_health.csv", index=False)

print("Predictions completed and saved as predicted_crop_health.csv")
