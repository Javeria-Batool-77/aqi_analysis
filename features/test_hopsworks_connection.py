# features/test_hopsworks_connection.py

import os
from dotenv import load_dotenv
import hopsworks

def main():
    print("Loading API key from .env...")
    load_dotenv()

    api_key = os.getenv("HOPSWORKS_API_KEY")

    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY not found in .env file. Please check it exists and is named correctly.")

    print("API key loaded successfully (not printing for security reasons).")

    print("Attempting to connect to Hopsworks...")
    try:
        project = hopsworks.login(api_key_value=api_key)
        print(f"Successfully connected to project: {project.name}")

        # Get feature store handle
        fs = project.get_feature_store()
        print(f"Feature Store connected: {fs.name}")
        print("\n Available Feature Groups:")
        try:
            feature_groups = fs.get_feature_groups()
            if feature_groups:
                for fg in feature_groups:
                    print(f" - {fg.name} (version {getattr(fg, 'version', 'N/A')})")
            else:
                print("No feature groups found yet — you’ll add some soon!")
        except Exception:
            print("Could not list feature groups (likely due to version mismatch). Connection is fine.")


    except Exception as e:
        print("Failed to connect to Hopsworks.")
        print(f"Error details: {e}")

if __name__ == "__main__":
    main()
