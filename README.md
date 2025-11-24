# Lahore Air Quality Index (AQI) 72-Hour Forecasting MLOps Pipeline

This repository hosts a complete Machine Learning Operations (MLOps) project designed to provide continuous, automated 72-hour forecasts of the US Air Quality Index (AQI) for the city of Lahore, Pakistan.

The project demonstrates a production-ready pipeline, integrating **Feature Store Management (Hopsworks)**, **CI/CD Automation (GitHub Actions)**, and a **Decoupled Serving Architecture (Flask/Streamlit)**.

---

## Project Goal

To build a reliable, end-to-end system that automatically:
* Fetches daily updated meteorological and AQI data.
* Retrains the forecasting model to prevent model drift.
* Serves an accurate **72-hour autoregressive forecast** via a web API.
* Visualizes the results on an interactive dashboard.

---

## Technology Stack

| Category | Tools & Libraries | Purpose |
| :--- | :--- | :--- |
| **MLOps Core** | **Hopsworks** | Feature Store, Model Registry, Experiment Tracking |
| **Automation** | **GitHub Actions** | CI/CD pipeline for scheduled daily data fetching and model retraining. |
| **Modeling** | **XGBoost Regressor** | Final production model selected for best performance ($\text{R}^2 \approx 0.995$). |
| **Backend Serving** | **Flask** | Lightweight REST API for model inference and 72-hour autoregressive prediction. |
| **Frontend/UI** | **Streamlit** | Interactive web dashboard for real-time forecast visualization. |
| **Data Source** | **Open-Meteo API** | Source for historical and daily updated hourly AQI and weather data. |
| **Environment** | **Anaconda (Virtual Env)** | Local development and environment management. |

---

## MLOps Pipeline Architecture
The system operates in a three-tier structure with automated daily execution:

### 1. Data and Feature Engineering
* **Data Source:** **Open-Meteo API** was chosen after testing OpenWeatherMap and OpenAQ, as it provided the required one year of concurrent hourly AQI and weather data.
* **Feature Engineering:** Features like 3, 6, and 12-hour **rolling averages of AQI**, interaction terms ($\text{T} \times \text{RH}$), and temporal features (`hour`, `is_weekend`) are calculated.
* **Feature Store:** The engineered feature set is consistently stored and managed in the **Hopsworks Feature Store** to prevent **Training-Serving Skew**.

### 2. Automated Training (CI/CD via GitHub Actions)
The training pipeline is decoupled due to the Open-Meteo API providing data in 24-hour batches:
1.  **Data Update Workflow (Daily @ 00:30 UTC (5:30 AM PKT)):** Runs the data fetching and feature engineering scripts, pushing the updated feature set to Hopsworks.
2.  **Model Training Workflow (Daily @ 1:30 AM UTC (6:30 AM PKT)):** Runs one hour later. It loads the updated features, **retrains the XGBoost Regressor**, and registers the new model version in the **Hopsworks Model Registry**.

### 3. Serving and Inference
* **Flask API (`api/app.py`):** The prediction service runs on port 8000. It retrieves the **latest, best-performing model version** from the Model Registry on startup.
* **Autoregression:** The API performs a **72-step recursive prediction** loop, feeding the previous hour's prediction back into the feature calculations for the next hour.
* **Streamlit Dashboard (`app.py`):** The frontend queries the Flask API, fetches the 72 predictions, converts the timestamps to local **Asia/Karachi** time, and displays a color-coded interactive chart.

---

## Local Setup and Reproduction

To run this project locally, you must set up the Anaconda environment and provide access to your Hopsworks project.

### Prerequisites

1.  **Anaconda:** Installed and configured.
2.  **Repository:** Cloned this repository locally.
3.  **Hopsworks API Key:** You must have your **`HOPSWORKS_API_KEY`** ready.

### Steps

#### 1. Setup Environment
```bash
# Create and activate the environment
conda create -n pearls_aqi python=3.9
conda activate pearls_aqi

# Install required packages
pip install -r requirements.txt
```

#### 2. Configure API Key
Create a file named .env inside your project's api/ directory and add your Hopsworks API key:
```Code Snippet
HOPSWORKS_API_KEY="YOUR_API_KEY_HERE"
```

#### 3. Run the Backend (Flask API)
Open the first terminal and start the Flask service. This service handles model loading and predictions.
```bash
cd E:\Javeria_Batool\pearls_aqi\api
python -m flask run --host=0.0.0.0 --port=8000
```
(Keep this terminal running.)

#### 4. Run the Frontend (Streamlit Dashboard)
Open a second terminal, navigate to the project root, and run the Streamlit application:
```bash
cd E:\Javeria_Batool\pearls_aqi
streamlit run app.py
```
The Streamlit dashboard will automatically open in your browser (e.g., http://localhost:8501).

## Key Results and Model Performance

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **Primary Model** | XGBoost Regressor | Selected model for production. |
| **Model Accuracy ($\text{R}^2$)** | **$\approx 0.9964$** | High performance on the time-series test set. |
| **Inference Output** | 72 Hourly Forecasts | Provides 3 days of proactive planning information. |
| **Serving Status** | Automated Retrieval | Model automatically deploys when a new version is registered via the CI/CD pipeline. |

---

## Core MLOps Concepts Demonstrated

* **Training-Serving Skew Mitigation:** Ensured via the Hopsworks Feature Store.
* **Model Drift Prevention:** Achieved through automated daily retraining via GitHub Actions.
* **Autoregressive Strategy:** Used to generate the full 72-hour forecast, requiring high model accuracy to mitigate **Error Accumulation**.

---

## Future Improvements

1.  **External Data Integration:** Incorporate additional features like traffic data or satellite imagery to enhance prediction accuracy.
2.  **Advanced Time-Series Models:** Explore the use of Deep Learning models (e.g., LSTMs or Transformers) for potential incremental improvements in long-term forecasting.
3.  **Alerting System:** Implement a separate service to send push notifications when the AQI is predicted to exceed the "Unhealthy" threshold (AQI > 150).

### Author
**Javeria Batool**
