
import rasterio
import matplotlib.pyplot as plt
import numpy as np
import os

from matplotlib.colors import ListedColormap

def main():

    tif_path = "outputs/AI_Crop_Health_Map.tif"
    output_png = "outputs/maps/AI_Crop_Health_Map_preview.png"

    if not os.path.exists(tif_path):
        print(f"Error: {tif_path} not found.")
        return

    os.makedirs("outputs/maps", exist_ok=True)

    print("Generating map preview...")

    with rasterio.open(tif_path) as src:

        data = src.read(1)

        # Mask NoData pixels
        masked_data = np.ma.masked_where(data == 0, data)

        # Crop health colour mapping
        cmap = ListedColormap([
            "red",
            "yellow",
            "green"
        ])

        plt.figure(figsize=(10, 10))

        plt.imshow(
            masked_data,
            cmap=cmap,
            vmin=1,
            vmax=3,
            interpolation="nearest"
        )

        plt.axis("off")
        plt.title("AI Predicted Crop Health Map")

        plt.savefig(
            output_png,
            bbox_inches="tight",
            pad_inches=0,
            transparent=True,
            dpi=300
        )

        plt.close()

    print(f"Map preview saved to {output_png}")

if __name__ == "__main__":
    main()
