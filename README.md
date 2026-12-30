# AI-Based Crop Health Monitoring Using Satellite Imagery

## Project Overview

This project focuses on monitoring paddy crop health in Karur district, Tamil Nadu, using Sentinel-2 satellite imagery and machine learning techniques.

Vegetation indices such as NDVI, SAVI and EVI are used to analyse vegetation conditions and classify crop health into three categories: Healthy, Moderate and Stressed.

Random Forest, Support Vector Machine (SVM) and a Voting Classifier ensemble are used for crop-health prediction.

## Objectives

- Analyse satellite imagery to understand vegetation conditions.
- Calculate and process vegetation indices.
- Prepare a dataset using extracted vegetation-index values.
- Apply machine learning models for crop-health classification.
- Generate a spatial crop-health prediction map for Karur district.

## Technologies Used

- **Programming:** Python
- **Satellite Data:** Sentinel-2
- **Data Source:** Copernicus Data Space Ecosystem
- **GIS Software:** QGIS
- **Libraries:** NumPy, Pandas, Rasterio, Scikit-learn, Matplotlib
- **Machine Learning:** Random Forest, Linear SVM, Voting Classifier

## Project Workflow

1. Obtained Sentinel-2 satellite imagery for Karur district through Copernicus Data Space Ecosystem.
2. Preprocessed satellite imagery using QGIS.
3. Calculated NDVI, SAVI and EVI vegetation indices.
4. Extracted pixel values from the vegetation-index rasters using Python.
5. Combined the extracted values into a dataset.
6. Assigned crop-health labels using NDVI-based thresholds:
   - NDVI below 0.2: Stressed
   - NDVI from 0.2 to below 0.5: Moderate
   - NDVI 0.5 and above: Healthy
7. Trained Random Forest and SVM models.
8. Combined the classifiers using a Hard Voting ensemble.
9. Generated crop-health predictions and a spatial AI prediction map.

## Model Evaluation

The Voting Classifier ensemble achieved an accuracy of **99.89%** on the held-out test dataset.

The evaluation was performed against labels generated using NDVI thresholds. Therefore, this result measures how well the model reproduces the NDVI-based classification and should not be interpreted as independently validated field-level crop-health accuracy.

## Map Outputs

The project generates vegetation-index maps and an AI-predicted crop-health map for the Karur study area.

The crop-health map represents:
- **Red:** Stressed
- **Yellow:** Moderate
- **Green:** Healthy

![AI Predicted Crop Health Map](outputs/maps/AI_Crop_Health_Map_preview.png)

## Repository Structure

```text
Crop-Health-Monitoring/
├── data/
│   └── README.md
├── scripts/
│   ├── create_ai_map.py
│   ├── create_labels.py
│   ├── evaluate_ensemble.py
│   ├── extract_evi_values.py
│   ├── extract_ndvi_values.py
│   ├── extract_savi_values.py
│   ├── generate_map_preview.py
│   ├── predict_with_ensemble.py
│   ├── preprocess_data.py
│   ├── train_ensemble.py
│   ├── train_random_forest.py
│   └── train_svm.py
├── outputs/
│   ├── maps/
│   └── model_results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Crop-Health-Monitoring
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare input data

Obtain and process the required Sentinel-2 imagery. Place the following Karur vegetation-index rasters inside the `data/` directory:

- NDVI_Karur.tif
- SAVI_Karur.tif
- EVI_Karur.tif

The original satellite imagery and large raster datasets are not included in this repository.

### 4. Run the processing workflow

Run the Python scripts in the following order:

```bash
python scripts/extract_ndvi_values.py
python scripts/extract_savi_values.py
python scripts/extract_evi_values.py
python scripts/preprocess_data.py
python scripts/create_labels.py
python scripts/train_random_forest.py
python scripts/train_svm.py
python scripts/train_ensemble.py
python scripts/evaluate_ensemble.py
python scripts/predict_with_ensemble.py
python scripts/create_ai_map.py
python scripts/generate_map_preview.py
```

## Note

This project uses NDVI-derived labels for supervised classification. Further validation using independent field observations would be required to establish real-world crop-health detection performance.