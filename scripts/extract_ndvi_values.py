import rasterio
import numpy as np
import pandas as pd
import os

def main():
    # Load NDVI raster
    ndvi_path = "data/NDVI_Karur.tif"
    
    if not os.path.exists(ndvi_path):
        print(f"Error: {ndvi_path} not found.")
        return

    print("Extracting NDVI values...")
    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1)   # Read band 1
        nodata = src.nodata

    # Remove NoData pixels
    ndvi_clean = ndvi[ndvi != nodata]
    ndvi_clean = ndvi_clean[~np.isnan(ndvi_clean)]

    # Save to CSV
    os.makedirs("outputs", exist_ok=True)
    df = pd.DataFrame(ndvi_clean, columns=["NDVI"])
    df.to_csv("outputs/ndvi_values.csv", index=False)

    print("NDVI values saved to outputs/ndvi_values.csv")

if __name__ == "__main__":
    main()
