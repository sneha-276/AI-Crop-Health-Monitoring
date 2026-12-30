import pandas as pd
import os

# Simple NDVI-based rule
def label_row(ndvi):
    if ndvi < 0.2:
        return "Stressed"
    elif ndvi < 0.5:
        return "Moderate"
    else:
        return "Healthy"

def main():
    if not os.path.exists("outputs/final_dataset.csv"):
        print("Error: outputs/final_dataset.csv not found.")
        return

    print("Creating labels...")
    data = pd.read_csv("outputs/final_dataset.csv")

    data["Label"] = data["NDVI"].apply(label_row)

    data.to_csv("outputs/labeled_dataset.csv", index=False)

    print("Labeled dataset created.")

if __name__ == "__main__":
    main()
