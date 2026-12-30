import pandas as pd
import os

def main():
    if not (os.path.exists("outputs/ndvi_values.csv") and 
            os.path.exists("outputs/evi_values.csv") and 
            os.path.exists("outputs/savi_values.csv")):
        print("Error: Input CSV files not found in outputs/")
        return

    # Load extracted index files
    print("Loading extracted index files...")
    ndvi = pd.read_csv("outputs/ndvi_values.csv")
    evi  = pd.read_csv("outputs/evi_values.csv")
    savi = pd.read_csv("outputs/savi_values.csv")

    # Combine into one dataset
    data = pd.concat([ndvi, evi, savi], axis=1)
    data.columns = ["NDVI", "EVI", "SAVI"]

    # Remove invalid values
    data = data.dropna()
    data = data[(data["NDVI"] >= -1) & (data["NDVI"] <= 1)]

    # Save final ML dataset
    os.makedirs("outputs", exist_ok=True)
    data.to_csv("outputs/final_dataset.csv", index=False)

    print("Final dataset created: outputs/final_dataset.csv")

if __name__ == "__main__":
    main()
