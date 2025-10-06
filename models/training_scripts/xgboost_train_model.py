# models/train_model.py

import os
import hopsworks
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from datetime import datetime

def main():
    # Load API key
    load_dotenv()
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        raise ValueError(" HOPSWORKS_API_KEY not found in .env file")

    # Connect to Hopsworks
    print("Connecting to Hopsworks...")
    project = hopsworks.login(api_key_value=api_key)
    fs = project.get_feature_store()

    # Pull feature data from Feature Store
    print("Loading feature data from Hopsworks Feature Store...")
    fg = fs.get_feature_group(name="air_quality_features", version=1)
    df = fg.read()
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

    # Data cleaning
    for col in ['datetime', 'city']:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"Dropped column: {col}")

    # Handle any remaining object dtypes
    non_numeric = df.select_dtypes(include=['object']).columns
    if len(non_numeric) > 0:
        print(f"Converting non-numeric columns to numeric: {list(non_numeric)}")
        df[non_numeric] = df[non_numeric].apply(pd.to_numeric, errors='coerce')

    df = df.dropna()

    # Define target and features
    target = "us_aqi"
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Convert to DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)

    # Train model with early stopping
    print("Training XGBoost model with early stopping...")
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": 8,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42
    }

    evals = [(dtrain, "train"), (dtest, "eval")]
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=evals,
        early_stopping_rounds=30,
        verbose_eval=50
    )

    # Evaluate model
    print("\nEvaluating model...")
    preds = model.predict(dtest)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"R² Score: {r2:.3f}")

    # Save model locally
    os.makedirs("models/saved", exist_ok=True)
    model_path = "models/saved/xgboost_aqi_model.json"
    model.save_model(model_path)
    print(f"Model saved locally at: {model_path}")

    # Upload model to Hopsworks Model Registry
    print("Uploading model to Hopsworks Model Registry...")
    mr = project.get_model_registry()
    model_obj = mr.sklearn.create_model(
        name="xgboost_aqi_model",
        description="XGBoost model for AQI prediction",
        metrics={"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
    )
    model_obj.save(model_path)
    print("Model successfully uploaded and registered in Hopsworks!")

    #  Log metrics to CSV (for tracking over time)
    print("Logging metrics history...")
    os.makedirs("reports", exist_ok=True)
    metrics_path = "reports/model_metrics_history.csv"

    today = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    new_entry = pd.DataFrame([{
        "date": today,
        "MAE": round(mae, 3),
        "MSE": round(mse, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "data_points": len(df)
    }])

    if os.path.exists(metrics_path):
        old_df = pd.read_csv(metrics_path)
        updated_df = pd.concat([old_df, new_entry], ignore_index=True)
    else:
        updated_df = new_entry

    updated_df.to_csv(metrics_path, index=False)
    print(f"Metrics logged in {metrics_path}")

if __name__ == "__main__":
    main()
