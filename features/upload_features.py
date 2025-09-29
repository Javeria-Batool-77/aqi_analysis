# features/upload_features.py

import os
import pandas as pd
import hopsworks
from dotenv import load_dotenv

def main():
    # Load API key
    load_dotenv()
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        raise ValueError("API key not found in .env file")

    # Connect to Hopsworks
    project = hopsworks.login(api_key_value=api_key)
    fs = project.get_feature_store()

    print("Connected to Feature Store:", fs.name)

    # Load cleaned dataset
    data_path = "data/processed/lahore_aqi_features.csv"
    print(f"Reading dataset from {data_path}")
    df = pd.read_csv(data_path)

    print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")

    # Add city column (since data is for Lahore only)
    if "city" not in df.columns:
        df["city"] = "Lahore"

    # Convert datetime to proper datetime object (if not already)
    df["datetime"] = pd.to_datetime(df["datetime"])

    # --- Corrected Logic for Feature Group Management ---
    FEATURE_GROUP_NAME = "air_quality_features"
    FEATURE_GROUP_VERSION = 1
    
    print(f"Checking for feature group '{FEATURE_GROUP_NAME}' (v{FEATURE_GROUP_VERSION})...")

    try:
        # Try to get the existing feature group
        air_quality_fg = fs.get_feature_group(
            name=FEATURE_GROUP_NAME, 
            version=FEATURE_GROUP_VERSION
        )
        print("Feature group found. Inserting new data...")
        
    except:
        # If it doesn't exist, create it (this should only happen the very first time)
        print("Feature group not found. Creating new one...")
        air_quality_fg = fs.create_feature_group(
            name=FEATURE_GROUP_NAME,
            version=FEATURE_GROUP_VERSION,
            primary_key=["city", "datetime"],
            description="Lahore air quality dataset with engineered features",
            event_time="datetime",
            online_enabled=False
        )

    # Insert the data into Hopsworks
    # Since 'city' and 'datetime' are the primary key, inserting the new DataFrame 
    # will overwrite the old rows with the same keys, effectively updating the features.
    air_quality_fg.insert(df)
    print("Feature group successfully updated with corrected data!")

if __name__ == "__main__":
    main()