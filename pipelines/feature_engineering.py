import pandas as pd
import os
import hopsworks # NEW
from datetime import datetime, timedelta, timezone # NEW

# ----------------- CONFIG & HOPSWORKS SETUP -----------------
CLEAN_FILE = "data/processed/lahore_aqi_weather_cleaned.csv"
FEATURE_FILE = "data/processed/lahore_aqi_features.csv"

FEATURE_GROUP_NAME = "air_quality_features" # Confirmed from upload_features.py
FEATURE_GROUP_VERSION = 1

# Columns to fetch from Hopsworks (must include all raw inputs for feature engineering)
RAW_COLUMNS = [
    'datetime', 'temperature_2m', 'relative_humidity_2m', 'precipitation',
    'pressure_msl', 'cloud_cover', 'wind_speed_10m', 'wind_direction_10m',
    'pm10', 'pm2_5', 'carbon_monoxide', 'carbon_dioxide', 'nitrogen_dioxide',
    'methane', 'sulphur_dioxide', 'european_aqi', 'us_aqi'
]

# ----------------- HOPSWORKS DOWNLOAD UTILITY -----------------
"""This functions connects with hops work and gets the raw coluomns of the exististing data to do feature
engineering along with the now cleaned chunk of data."""
def get_historical_raw_data(fg_name, fg_version, raw_columns):
    try:
        # API Key is set via GitHub Actions environment variable
        api_key = os.environ.get("HOPSWORKS_API_KEY")
        if not api_key:
            raise ValueError("HOPSWORKS_API_KEY not set in environment.")

        print("Connecting to Hopsworks to download historical raw data...")
        project = hopsworks.login(api_key_value=api_key)
        fs = project.get_feature_store()
        
        # Get the Feature Group
        fg = fs.get_feature_group(name=fg_name, version=fg_version)
        
        # Select ONLY the raw columns needed for feature generation.
        # This prevents schema issues with pre-engineered features.
        query = fg.select(raw_columns)
        
        # Read the full history of raw values
        df_history = query.read()
        
        print(f"Downloaded historical data: {len(df_history)} records.")
        return df_history
        
    except Exception as e:
        print(f"Error during Hopsworks historical data download: {e}")
        # Return empty dataframe if failure occurs, leading to NaNs but not a crash
        return pd.DataFrame(columns=raw_columns)

# MAIN LOGIC EXECUTION

# --- Load the NEW data chunk (from the clean_data.py output) ---
print(f"Loading newly cleaned data chunk from {CLEAN_FILE}...")
df_new_chunk = pd.read_csv(CLEAN_FILE, parse_dates=["datetime"])
print(f"New data chunk loaded: {len(df_new_chunk)} new records.")

# --- Download ALL existing history from Hopsworks ---
df_history = get_historical_raw_data(FEATURE_GROUP_NAME, FEATURE_GROUP_VERSION, RAW_COLUMNS)

# --- Combine History and New Chunk ---
if not df_history.empty:
    # Ensure all columns are present and in order before concatenation
    df_history = df_history[RAW_COLUMNS] 
    df_new_chunk = df_new_chunk[RAW_COLUMNS]

    # Combine all historical raw data with the new cleaned chunk
    df_combined = pd.concat([df_history, df_new_chunk], ignore_index=True)
    
    # Deduplicate based on datetime (in case the new chunk overlaps with the last history record)
    df_combined.drop_duplicates(subset=['datetime'], keep='last', inplace=True)
    df_combined.sort_values(by='datetime', inplace=True)
    
    df = df_combined
    print(f"Combined history and new data. Total records for engineering: {len(df)}")
else:
    # Fallback if download failed (df is only the new chunk, features will be partially NaN)
    df = df_new_chunk
    print("Skipping historical context. Engineering only on new chunk (lag/rolling features will be inaccurate).")


# Time-based features
print("Generating time-based features...")

df["hour"] = df["datetime"].dt.hour
df["day"] = df["datetime"].dt.day
df["month"] = df["datetime"].dt.month
df["weekday"] = df["datetime"].dt.weekday
df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

# Rolling & lag features (based on AQI)
print("Creating rolling and lag features...")

# We use .shift(1) BEFORE the rolling mean to ensure we only look at PAST values.
# The current hour's AQI (T) is not included in its own average.
"""Creates a 1-hour lag of the target variable. This is essential for time-series forecasting, "
as the previous hour's AQI is the best predictor of the current hour's AQI."""
us_aqi_lagged = df["us_aqi"].shift(1)
eu_aqi_lagged = df["european_aqi"].shift(1)

# Rolling means (for trend smoothing)
# Because we are using the full history, these calculations are now accurate.
df["us_aqi_3h_avg"] = us_aqi_lagged.rolling(window=3, min_periods=1).mean()
df["us_aqi_6h_avg"] = us_aqi_lagged.rolling(window=6, min_periods=1).mean()
df["us_aqi_12h_avg"] = us_aqi_lagged.rolling(window=12, min_periods=1).mean()

# AQI change rate 
df["us_aqi_change"] = df["us_aqi"].diff()
df["us_aqi_change_rate"] = df["us_aqi_change"] / df["us_aqi"].shift(1)

# Same for European AQI
df["eu_aqi_6h_avg"] = eu_aqi_lagged.rolling(window=6, min_periods=1).mean()
df["eu_aqi_change"] = df["european_aqi"].diff() 

# Interaction / Derived features
print("Generating interaction features...")

df["temp_humidity_interaction"] = df["temperature_2m"] * df["relative_humidity_2m"]
df["wind_pressure_ratio"] = df["wind_speed_10m"] / (df["pressure_msl"] + 1e-5)
df["pollutant_ratio_pm10_pm2_5"] = df["pm10"] / (df["pm2_5"] + 1e-5)

# Replace any infinities or NaNs created during feature generation
df.replace([float("inf"), float("-inf")], pd.NA, inplace=True)
df.fillna(method="bfill", inplace=True)
df.fillna(method="ffill", inplace=True)

# Save final engineered dataset
os.makedirs(os.path.dirname(FEATURE_FILE), exist_ok=True)
df.to_csv(FEATURE_FILE, index=False)

print(f"Feature engineering complete! {len(df)} records, {len(df.columns)} columns")
print(f"Saved full engineered history to: {FEATURE_FILE}")
print("Ready for feature store upload or model training.")