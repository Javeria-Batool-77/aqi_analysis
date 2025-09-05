import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
from datetime import datetime, timedelta, timezone
import os
import hopsworks 
from dotenv import load_dotenv

# ---------------- CONFIG & HOPSWORKS SETUP ----------------
LAT = 31.558
LON = 74.3507
TIMEZONE = "auto"
OUT_CSV = "data/raw/lahore_aqi_weather_combined.csv" 
RAW_DIR = "data/raw"
os.makedirs(RAW_DIR, exist_ok=True)

# Define the historical start date (only used on the very first run if Hopsworks is empty)
HISTORICAL_START_DATE = "2024-10-19"

# HOPSWORKS CONFIGURATION
FEATURE_GROUP_NAME = "air_quality_features" # Confirmed from upload_features.py
FEATURE_GROUP_VERSION = 1
# This fetches the key set by GitHub Secrets OR by load_dotenv() in the main function
HOPSWORKS_API_KEY = os.environ.get("HOPSWORKS_API_KEY") 

# ---------------- SETUP ----------------
cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.3)
openmeteo = openmeteo_requests.Client(session=retry_session)


# ---------------- HOPSWORKS TIMESTAMP RETRIEVAL ----------------
"""What this function does is read the last record of data(only datetime) from the feature store
and gets the last datetime and ensures that the timestamp is proper UTC timezone info. """ 

def get_latest_timestamp_from_hopsworks(fs, fg_name, fg_version):
    try:
        # Get the Feature Group
        fg = fs.get_feature_group(name=fg_name, version=fg_version)
        latest_record_df = fg.select(['datetime']).read()
        
        if latest_record_df.empty:
            print("Feature Store is empty. Cannot determine start time.")
            return None
        
        latest_date = latest_record_df['datetime'].max().to_pydatetime()
        
        if latest_date.tzinfo is None:
             latest_date = latest_date.replace(tzinfo=timezone.utc)
        
        print(f"Latest persistent timestamp retrieved from Hopsworks: {latest_date.strftime('%Y-%m-%d %H:%M:%S')} (UTC)")
        return latest_date
        
    except Exception as e:
        print(f"Error connecting to or querying Hopsworks: {e}")
        return None


# ---------------- DYNAMIC DATE & CLEANING LOGIC ----------------

"""This function gets latest date and sets the end date to 
yesterday (current date - 24 hours) then define the max hour data to fetch then gets the
hopswork Api key from the .env/github secrets and login to hopswork. once connected gets the name
of feature store and then call the function get latest timestamp from hopswork. Checks for up-to-date 
status. If the last record in the FS is already newer than the latest available data 
(yesterday 23:00 UTC), the script exits early. """

def get_clean_data_and_dates():
    # End date = yesterday 23:00 UTC (the latest fully available day)
    now_utc = datetime.now(timezone.utc)
    API_END_DATE = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
    # This represents yesterday at 23:00:00 UTC
    API_END_DATETIME_MAX = (now_utc - timedelta(days=1)).replace(
        hour=23, minute=0, second=0, microsecond=0, tzinfo=timezone.utc
    )

    # Initialize variables
    df_existing_clean = pd.DataFrame() # This will be empty in the runner but kept for local run compatibility
    latest_persistent_date = None

    # --- Attempt to get latest date from Hopsworks ---
    try:
        load_dotenv() # Load local environment variables for local testing
        api_key = os.environ.get("HOPSWORKS_API_KEY") # Prioritize environment variable (GitHub Secret)
        
        if not api_key:
            print("HOPSWORKS_API_KEY not set. Cannot check persistent store.")
            raise ValueError("API Key Missing")

        print("Connecting to Hopsworks to find the latest recorded timestamp...")
        project = hopsworks.login(api_key_value=api_key)
        fs = project.get_feature_store()
        latest_persistent_date = get_latest_timestamp_from_hopsworks(
            fs, FEATURE_GROUP_NAME, FEATURE_GROUP_VERSION
        )
        
    except Exception as e:
        print(f"Hopsworks access failed ({e}). Falling back to HISTORICAL_START_DATE.")


    # --- Determine Start Datetime ---
    if latest_persistent_date:
        # Start 1 hour after the last recorded persistent time
        API_START_DATETIME = latest_persistent_date + timedelta(hours=1)
    else:
        # Hopsworks failed or was empty: start from the historical beginning
        API_START_DATETIME = datetime.strptime(HISTORICAL_START_DATE, "%Y-%m-%d").replace(tzinfo=timezone.utc)


    # --- Check for Up-to-Date Status ---
    if API_START_DATETIME > API_END_DATETIME_MAX:
        print(f"Persistent data is up-to-date (latest: {latest_persistent_date.strftime('%Y-%m-%d %H:%M:%S') if latest_persistent_date else 'N/A'}). No new data to fetch.")
        return df_existing_clean, None, None # Exit
    
    
    # --- Return Dates for Fetching ---
    API_START_DATE = API_START_DATETIME.strftime("%Y-%m-%d")
    
    print(f"Latest persistent data is until: {latest_persistent_date.strftime('%Y-%m-%d %H:%M:%S') if latest_persistent_date else 'Start of History'}")
    print(f"Will fetch data from: {API_START_DATE} → {API_END_DATE}")
    
    # We return an empty df_existing_clean because the runner starts fresh.
    return df_existing_clean, API_START_DATE, API_END_DATE



# ---------------- FETCH WEATHER DATA ----------------
"""Function Open-Meteo Archive API for weather data.  Defines the specific weather 
variables requested. Executes the API request using the robust, retrying openmeteo client.
Converts the Open-Meteo data structure into a Pandas DataFrame. and return it."""
def fetch_weather_data(start_date, end_date):
    print("Fetching weather data...")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date, 
        "end_date": end_date,     
        "hourly": [
            "temperature_2m", "relative_humidity_2m", "precipitation", 
            "pressure_msl", "cloud_cover", "wind_speed_10m", "wind_direction_10m"
        ],
        "timezone": TIMEZONE,
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    hourly_data = {
        "datetime": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "temperature_2m": hourly.Variables(0).ValuesAsNumpy(),
        "relative_humidity_2m": hourly.Variables(1).ValuesAsNumpy(),
        "precipitation": hourly.Variables(2).ValuesAsNumpy(),
        "pressure_msl": hourly.Variables(3).ValuesAsNumpy(),
        "cloud_cover": hourly.Variables(4).ValuesAsNumpy(),
        "wind_speed_10m": hourly.Variables(5).ValuesAsNumpy(),
        "wind_direction_10m": hourly.Variables(6).ValuesAsNumpy(),
    }

    df_weather = pd.DataFrame(hourly_data)
    print(f"Weather records fetched: {len(df_weather)}")
    return df_weather


# ---------------- FETCH AIR QUALITY DATA ----------------
"""Function Open-Meteo Archive API for aqi data.  Defines the specific aqi 
variables requested. Executes the API request using the robust, retrying openmeteo client.
Converts the Open-Meteo data structure into a Pandas DataFrame. and return it."""
def fetch_aqi_data(start_date, end_date):
    print("Fetching air quality data...")
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date, 
        "end_date": end_date,     
        "hourly": [
            "pm10", "pm2_5", "carbon_monoxide", "carbon_dioxide",
            "nitrogen_dioxide", "methane", "sulphur_dioxide",
            "european_aqi", "us_aqi"
        ],
        "timezone": TIMEZONE,
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    hourly_data = {
        "datetime": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "pm10": hourly.Variables(0).ValuesAsNumpy(),
        "pm2_5": hourly.Variables(1).ValuesAsNumpy(),
        "carbon_monoxide": hourly.Variables(2).ValuesAsNumpy(),
        "carbon_dioxide": hourly.Variables(3).ValuesAsNumpy(),
        "nitrogen_dioxide": hourly.Variables(4).ValuesAsNumpy(),
        "methane": hourly.Variables(5).ValuesAsNumpy(),
        "sulphur_dioxide": hourly.Variables(6).ValuesAsNumpy(),
        "european_aqi": hourly.Variables(7).ValuesAsNumpy(),
        "us_aqi": hourly.Variables(8).ValuesAsNumpy(),
    }

    df_aqi = pd.DataFrame(hourly_data)
    print(f"Air Quality records fetched: {len(df_aqi)}")
    return df_aqi


# ---------------- MAIN FUNCTION ----------------
def main():
    # Load existing data, deduplicate, and determine fetch dates
    df_existing_clean, start_date, end_date = get_clean_data_and_dates()
    
    if start_date is None:
        return # Exit if no new data needs fetching

    print(f"\nFetching new data for Lahore ({start_date} to {end_date})\n")

    # Fetch both new datasets
    df_weather = fetch_weather_data(start_date, end_date)
    df_aqi = fetch_aqi_data(start_date, end_date)

    # Merge new data
    print("\nMerging new datasets...")
    df_new = pd.merge(df_weather, df_aqi, on="datetime", how="inner")

    if df_new.empty:
        print("Merged data frame is empty. No new records to save.")
        return

    # Combine old clean data with new data (already deduplicated by the 'clean' step)
    df_final = pd.concat([df_existing_clean, df_new], ignore_index=True)

    # Final Deduplication (important if the new fetch overlaps by a few hours/minutes)
    df_final.drop_duplicates(subset=['datetime'], keep='last', inplace=True)
    df_final.sort_values(by='datetime', inplace=True)
    
    # --- OVERWRITE THE ENTIRE FILE ---
    df_final.to_csv(OUT_CSV, index=False, mode='w')
    
    print(f"\nTotal combined and cleaned data SAVED (overwritten) to '{OUT_CSV}'")
    print(f"Total records in file: {len(df_final)}")


if __name__ == "__main__":
    main()