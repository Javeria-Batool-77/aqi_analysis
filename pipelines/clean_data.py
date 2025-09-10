import pandas as pd
import numpy as np
import os

# --- PATH CONFIGURATION ---
RAW_FILE = "data/raw/lahore_aqi_weather_combined.csv"
CLEAN_FILE = "data/processed/lahore_aqi_weather_cleaned.csv"

# --- READ RAW DATA 
print("Loading raw dataset...")
df = pd.read_csv(RAW_FILE)

print(f"Raw data loaded: {df.shape[0]} records, {df.shape[1]} columns")

# --- DATETIME CLEANUP ---
print("Converting timestamps to Asia/Karachi timezone...")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
df["datetime"] = df["datetime"].dt.tz_convert("Asia/Karachi")

# --- HANDLE MISSING VALUES ---
print("Cleaning missing values...")

# Convert all numeric columns to float
numeric_cols = df.columns.drop("datetime")
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

# Fill missing numeric values
# - For AQI/pollutants: forward fill + backfill (carry nearest valid values)
# - For weather: interpolate (smooth change over time)
pollutant_cols = ["pm10", "pm2_5", "carbon_monoxide", "carbon_dioxide",
                  "nitrogen_dioxide", "methane", "sulphur_dioxide",
                  "european_aqi", "us_aqi"]
weather_cols = [col for col in numeric_cols if col not in pollutant_cols]

# Interpolate weather variables
df[weather_cols] = df[weather_cols].interpolate(method="linear", limit_direction="both")

# Forward/backward fill for AQI variables
df[pollutant_cols] = df[pollutant_cols].ffill().bfill()

# --- REMOVE DUPLICATES & SORT ---
df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime")

# --- DATA VALIDATION ---
missing_summary = df.isna().sum()
if missing_summary.any():
    print("Some missing values remain:")
    print(missing_summary[missing_summary > 0])
else:
    print("No missing values remaining.")

print(f"Final dataset shape: {df.shape}")

# --- SAVE CLEANED DATA ---
os.makedirs(os.path.dirname(CLEAN_FILE), exist_ok=True)
df.to_csv(CLEAN_FILE, index=False)

print(f"Cleaned dataset saved to: {CLEAN_FILE}")
print("Data cleaning complete!")
