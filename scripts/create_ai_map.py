
import rasterio
import numpy as np
import joblib
import os

def main():

    raster_paths = [
        "data/NDVI_Karur.tif",
        "data/SAVI_Karur.tif",
        "data/EVI_Karur.tif"
    ]

    for path in raster_paths:
        if not os.path.exists(path):
            print(f"Error: {path} not found.")
            return

    model_path = "outputs/model_results/ensemble_model.pkl"

    if not os.path.exists(model_path):
        print("Error: Ensemble model not found.")
        return

    print("Loading trained ensemble model...")
    model = joblib.load(model_path)

    print("Loading vegetation index rasters...")

    with rasterio.open(raster_paths[0]) as ndvi, \
         rasterio.open(raster_paths[1]) as savi, \
         rasterio.open(raster_paths[2]) as evi:

        # Check raster alignment
        if not (
            ndvi.width == savi.width == evi.width and
            ndvi.height == savi.height == evi.height and
            ndvi.crs == savi.crs == evi.crs and
            ndvi.transform == savi.transform == evi.transform
        ):
            print("Error: Input rasters are not aligned.")
            return

        # Read raster values
        ndvi_arr = ndvi.read(1).astype(np.float32)
        savi_arr = savi.read(1).astype(np.float32)
        evi_arr = evi.read(1).astype(np.float32)

        # Read valid-pixel masks
        ndvi_mask = ndvi.read_masks(1) > 0
        savi_mask = savi.read_masks(1) > 0
        evi_mask = evi.read_masks(1) > 0

        # Identify pixels valid in all three rasters
        mask = (
            ndvi_mask &
            savi_mask &
            evi_mask &
            np.isfinite(ndvi_arr) &
            np.isfinite(savi_arr) &
            np.isfinite(evi_arr)
        )

        if not np.any(mask):
            print("Error: No valid pixels found.")
            return

        # Prepare model input
        valid_data = np.column_stack([
            ndvi_arr[mask],
            savi_arr[mask],
            evi_arr[mask]
        ])

        print("Predicting crop health...")

        predictions = model.predict(valid_data)

        # Convert predicted labels into numeric values
        mapping = {
            "Stressed": 1,
            "Moderate": 2,
            "Healthy": 3
        }

        if not set(predictions).issubset(mapping):
            print("Error: Unexpected crop-health label found.")
            return

        pred_numeric = np.array(
            [mapping[p] for p in predictions],
            dtype=np.uint8
        )

        # Reconstruct spatial raster
        result = np.zeros(ndvi_arr.shape, dtype=np.uint8)
        result[mask] = pred_numeric

        # Prepare output raster metadata
        meta = ndvi.meta.copy()
        meta.update(
            driver="GTiff",
            dtype="uint8",
            count=1,
            nodata=0,
            compress="lzw"
        )

        os.makedirs("outputs", exist_ok=True)

        output_path = "outputs/AI_Crop_Health_Map.tif"

        with rasterio.open(output_path, "w", **meta) as dst:
            dst.write(result, 1)

        print("AI Crop Health Map created successfully!")
        print(f"Saved to: {output_path}")

if __name__ == "__main__":
    main()
