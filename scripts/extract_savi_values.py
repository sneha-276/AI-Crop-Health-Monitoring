import rasterio
import numpy as np
import pandas as pd
import os

def main():
    # Load SAVI raster
    savi_path = "data/SAVI_Karur.tif"
    
    if not os.path.exists(savi_path):
        print(f"Error: {savi_path} not found.")
        return

    print("Extracting SAVI values...")
    with rasterio.open(savi_path) as src:
        savi = src.read(1)
        nodata = src.nodata

    # Remove NoData and NaN
    savi_clean = savi[savi != nodata]
    savi_clean = savi_clean[~np.isnan(savi_clean)]

    # Save to CSV
    os.makedirs("outputs", exist_ok=True)
    df = pd.DataFrame(savi_clean, columns=["SAVI"])
    df.to_csv("outputs/savi_values.csv", index=False)

    print("SAVI values saved to outputs/savi_values.csv")

if __name__ == "__main__":
    main()
