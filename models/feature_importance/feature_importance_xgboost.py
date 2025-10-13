import os
import hopsworks
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
from dotenv import load_dotenv


def load_data_from_feature_store():
    load_dotenv()
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY not found in .env file")

    project = hopsworks.login(api_key_value=api_key)
    fs = project.get_feature_store()

    print("Reading data from Hopsworks Feature Store...")
    fg = fs.get_feature_group(name="air_quality_features", version=1)
    df = fg.read()
    print(f"Loaded data with {df.shape[0]} rows and {df.shape[1]} columns")

    # Drop non-feature columns
    for col in ["datetime", "city"]:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"Dropped column: {col}")

    # Separate target and features
    target = "us_aqi"
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")

    X = df.drop(columns=[target])
    y = df[target]

    print(f"Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y


def load_xgboost_model(model_path="models/saved/xgboost_aqi_model.json"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    print(f"Loading cleaned XGBoost model from {model_path}")
    
    try:
        # Try loading as XGBRegressor
        model = xgb.XGBRegressor()
        model.load_model(model_path)
        print("Model loaded successfully as XGBRegressor.")
    except Exception as e:
        print(f"XGBRegressor load failed: {e}. Trying as Booster...")
        try:
            # Try loading as Booster
            model = xgb.Booster()
            model.load_model(model_path)
            print("Model loaded successfully as Booster.")
        except Exception as e2:
            print(f"All loading methods failed: {e2}")
            raise
    
    return model


def run_shap_xgboost(X, model, output_dir="reports/shap_xgboost"):
    os.makedirs(output_dir, exist_ok=True)

    print("Running SHAP explainability analysis...")
    
    # Robust SHAP implementation
    try:
        # Method 1: Try standard TreeExplainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)
    except Exception as e:
        print(f"TreeExplainer failed: {e}. Using KernelExplainer as fallback...")
        
        def model_predict(X_array):
            if hasattr(model, 'predict'):
                return model.predict(X_array)
            else: 
                return model.predict(xgb.DMatrix(X_array))
        
        explainer = shap.KernelExplainer(model_predict, X.head(100))  # Use subset for performance
        shap_values = explainer.shap_values(X, nsamples=100)
    
    # Create and save plots
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "shap_summary_plot.png")
    plt.savefig(summary_path, dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.tight_layout()
    bar_path = os.path.join(output_dir, "shap_feature_importance_bar.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()

    print(f"SHAP plots saved successfully in: {output_dir}")
    print(f"Summary plot → {summary_path}")
    print(f"Bar plot     → {bar_path}")


def main():
    print("Starting SHAP Feature Importance for XGBoost Model...")
    X, y = load_data_from_feature_store()
    model = load_xgboost_model()
    run_shap_xgboost(X, model)
    print("SHAP analysis completed successfully!")


if __name__ == "__main__":
    main()