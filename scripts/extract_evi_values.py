import rasterio
import numpy as np
import pandas as pd
import os

def main():
    # Load EVI raster
    evi_path = "data/EVI_Karur.tif"
    
    if not os.path.exists(evi_path):
        print(f"Error: {evi_path} not found.")
        return

    print("Extracting EVI values...")
    with rasterio.open(evi_path) as src:
        evi = src.read(1)
        nodata = src.nodata

    # Remove NoData and NaN
    evi_clean = evi[evi != nodata]
    evi_clean = evi_clean[~np.isnan(evi_clean)]

    # Save to CSV
    os.makedirs("outputs", exist_ok=True)
    df = pd.DataFrame(evi_clean, columns=["EVI"])
    df.to_csv("outputs/evi_values.csv", index=False)

    print("EVI values saved to outputs/evi_values.csv")

if __name__ == "__main__":
    main()
