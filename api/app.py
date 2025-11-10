# api/app.py

import os
import hopsworks
import pandas as pd
from flask import Flask, jsonify
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
import xgboost as xgb
import traceback

# --- Load environment variables ---
load_dotenv()

# --- CONFIGURATION ---
HOPSWORKS_PROJECT_NAME = "pearls_aqi_project"
FEATURE_GROUP_NAME = "air_quality_features"
MODEL_NAME = "xgboost_aqi_model"
MODEL_VERSION = 18
HOURS_TO_FORECAST = 72

app = Flask(__name__)

# --- UTILITY FUNCTIONS ---

def get_hopsworks_connection():
    try:
        api_key = os.getenv("HOPSWORKS_API_KEY")
        if not api_key:
            raise ValueError("HOPSWORKS_API_KEY not found in environment. Check your .env file.")

        print("Connecting to Hopsworks...")

        api_key = api_key.strip('"\'')
        
        project = hopsworks.login(api_key_value=api_key)
        print(f"Connected to Hopsworks project: {project.name}")
        return project
    except Exception as e:
        print(f"Hopsworks connection failed: {e}")
        raise

def load_model_from_registry(project):
    try:
        print("Loading model from registry...")
        mr = project.get_model_registry()
        model_artifact = mr.get_model(MODEL_NAME, version=MODEL_VERSION)

        model_dir = model_artifact.download()
        print(f"Model downloaded to: {model_dir}")
        
        # List files in model directory to see what's available
        model_files = os.listdir(model_dir)
        print(f"Model files: {model_files}")
        
        # Try to find the model file
        model_path = None
        for file in model_files:
            if file.endswith('.json') or file.endswith('.joblib') or file.endswith('.pkl'):
                model_path = os.path.join(model_dir, file)
                break
        
        if not model_path:
            # If no specific file found, try common names
            possible_paths = [
                os.path.join(model_dir, "xgboost_model.json"),
                os.path.join(model_dir, "model.json"),
                os.path.join(model_dir, "model.joblib"),
                os.path.join(model_dir, "model.pkl")
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if not model_path:
            raise FileNotFoundError(f"No model file found in {model_dir}")
            
        print(f"Found model at: {model_path}")
        
        # Load model based on file type
        if model_path.endswith('.json'):
            model = xgb.XGBRegressor()
            model.load_model(model_path)
            print("XGBoost model loaded from JSON")
        else:
            import joblib
            model = joblib.load(model_path)
            print("Model loaded with joblib")
        
        # Test the model
        print(f"Model type: {type(model)}")
        if hasattr(model, 'get_booster'):
            feature_names = model.get_booster().feature_names
            print(f"Model expects {len(feature_names)} features: {feature_names}")
        
        return model
        
    except Exception as e:
        print(f"Model loading failed: {e}")
        print(f"tack trace: {traceback.format_exc()}")
        raise

def fetch_latest_features(project):
    try:
        fs = project.get_feature_store()
        fg = fs.get_feature_group(name=FEATURE_GROUP_NAME, version=1)
        
        print(f"Reading from feature group: {FEATURE_GROUP_NAME}")
    
        df_all = fg.read()
        
        # Sort by datetime descending and take the latest 12 records
        df_latest = df_all.sort_values("datetime", ascending=False).head(12)
        
        # Sort back to ascending for processing
        df_latest = df_latest.sort_values("datetime", ascending=True)
        
        print(f"Retrieved {len(df_latest)} records from feature store.")
        print(f"Date range: {df_latest['datetime'].min()} to {df_latest['datetime'].max()}")
        print(f"Columns: {list(df_latest.columns)}")
        
        return df_latest
        
    except Exception as e:
        print(f"Feature store reading failed: {e}")
        raise

def create_future_timestamps(last_time, hours):
    future_dates = pd.date_range(
        start=last_time + timedelta(hours=1),
        periods=hours,
        freq="H",
        tz=timezone.utc
    )

    df_future = pd.DataFrame({"datetime": future_dates})
    df_future["hour"] = df_future["datetime"].dt.hour
    df_future["day"] = df_future["datetime"].dt.day
    df_future["month"] = df_future["datetime"].dt.month
    df_future["weekday"] = df_future["datetime"].dt.weekday
    df_future["is_weekend"] = df_future["weekday"].isin([5, 6]).astype(int)

    return df_future

def forecast_aqi(model, df_latest):
    try:
        # Get feature names the model expects
        if hasattr(model, 'get_booster'):
            feature_columns = model.get_booster().feature_names
        else:
            # Fallback: use all numeric columns except target
            feature_columns = [col for col in df_latest.columns 
                             if col not in ['datetime', 'city', 'us_aqi', 'european_aqi'] 
                             and pd.api.types.is_numeric_dtype(df_latest[col])]
        
        print(f"Model expects {len(feature_columns)} features")
        print(f"Feature columns: {feature_columns}")
        
        raw_cols_to_keep = [
            col for col in df_latest.columns
            if col not in [
                'hour', 'day', 'month', 'weekday', 'is_weekend',
                'us_aqi_3h_avg', 'us_aqi_6h_avg', 'us_aqi_12h_avg',
                'us_aqi_change', 'us_aqi_change_rate',
                'eu_aqi_6h_avg', 'eu_aqi_change',
                'temp_humidity_interaction', 'wind_pressure_ratio', 'pollutant_ratio_pm10_pm2_5'
            ]
        ]
        
        df_input = df_latest[raw_cols_to_keep].copy().sort_values(by='datetime')
        last_time = df_input['datetime'].iloc[-1].to_pydatetime().replace(tzinfo=timezone.utc)
    
        # df_future = create_future_timestamps(last_time, HOURS_TO_FORECAST)
        df_future = create_future_timestamps(last_time, HOURS_TO_FORECAST) 
    
        forecast_results = []

        for i in range(HOURS_TO_FORECAST):  # Limit to 5 for testing
            print(f"Generating forecast for hour {i+1}/{HOURS_TO_FORECAST}")
            
            current_time = df_future['datetime'].iloc[i]
            df_current_features = df_future.iloc[i:i+1].copy()

            last_known_raw = df_input.iloc[-1].to_dict()
            for col in feature_columns:
                if col not in df_current_features.columns and col not in ['us_aqi', 'european_aqi']:
                    df_current_features[col] = last_known_raw.get(col, 0)

            df_full_context = pd.concat([df_input, df_current_features], ignore_index=True)
            df_full_context.sort_values(by='datetime', inplace=True)

            # --- Recompute engineered features ---
            us_aqi_lagged = df_full_context["us_aqi"].shift(1)
            df_full_context["us_aqi_3h_avg"] = us_aqi_lagged.rolling(3, min_periods=1).mean()
            df_full_context["us_aqi_6h_avg"] = us_aqi_lagged.rolling(6, min_periods=1).mean()
            df_full_context["us_aqi_12h_avg"] = us_aqi_lagged.rolling(12, min_periods=1).mean()

            df_full_context["us_aqi_change"] = df_full_context["us_aqi"].diff()
            df_full_context["us_aqi_change_rate"] = df_full_context["us_aqi_change"] / df_full_context["us_aqi"].shift(1)

            df_full_context["temp_humidity_interaction"] = (
                df_full_context["temperature_2m"] * df_full_context["relative_humidity_2m"]
            )
            df_full_context["wind_pressure_ratio"] = (
                df_full_context["wind_speed_10m"] / (df_full_context["pressure_msl"] + 1e-5)
            )
            df_full_context["pollutant_ratio_pm10_pm2_5"] = (
                df_full_context["pm10"] / (df_full_context["pm2_5"] + 1e-5)
            )

            X_pred = df_full_context.iloc[-1][feature_columns].fillna(0).to_frame().T
            aqi_pred = model.predict(X_pred)[0]

            df_current_features["us_aqi"] = aqi_pred
            df_current_features["european_aqi"] = aqi_pred * 0.9
            df_input = pd.concat([df_input, df_current_features], ignore_index=True)

            forecast_results.append({
                "datetime": current_time.isoformat(),
                "predicted_us_aqi": float(aqi_pred)
            })

        return forecast_results
        
    except Exception as e:
        print(f"Forecasting failed: {e}")
        print(f"Stack trace: {traceback.format_exc()}")
        raise

# --- FLASK ENDPOINT ---
@app.route("/predict_aqi", methods=["GET"])
def predict():
    try:
        print("Starting AQI prediction...")
        
        project = get_hopsworks_connection()
        model = load_model_from_registry(project)
        df_latest = fetch_latest_features(project)

        if df_latest.empty:
            return jsonify({"error": "No features available for prediction."}), 500

        print("Generating forecasts...")
        forecast = forecast_aqi(model, df_latest)

        return jsonify({
            "status": "success",
            "forecast_hours": len(forecast),
            "forecast": forecast
        })

    except ValueError as e:
        print(f"ValueError: {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"Prediction failed: {e}")
        print(f"Full stack trace: {traceback.format_exc()}")
        return jsonify({"error": f"An internal error occurred: {str(e)}"}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "message": "AQI API is running"})

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "AQI Prediction API",
        "endpoints": {
            "health": "/health",
            "predict": "/predict_aqi"
        }
    })

if __name__ == "__main__":
    print("Starting AQI Prediction API...")
    app.run(debug=True, port=8000)