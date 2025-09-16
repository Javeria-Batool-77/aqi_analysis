import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths
CLEAN_FILE = "data/processed/lahore_aqi_weather_cleaned.csv"
OUTPUT_DIR = "reports/figures"

# Load Cleaned Data
print("Loading cleaned dataset...")
df = pd.read_csv(CLEAN_FILE, parse_dates=["datetime"])
print(f"Dataset loaded: {df.shape[0]} records, {df.shape[1]} columns")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Summary Statistics
print("\nSummary Statistics:")
print(df.describe().T)

# Save summary statistics to CSV
df.describe().T.to_csv("reports/summary_statistics.csv")

# Check Missing Values
missing = df.isna().sum()
print("\nMissing Values per Column:")
print(missing[missing > 0] if missing.any() else "No missing values found.")

# Correlation Heatmap
print("\nGenerating correlation heatmap...")

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap – Lahore AQI & Weather Data")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=300)
plt.close()

# AQI Time Trends
print("Plotting AQI trends over time...")

plt.figure(figsize=(14, 5))
plt.plot(df["datetime"], df["us_aqi"], label="US AQI", color="crimson", linewidth=1.2)
plt.plot(df["datetime"], df["european_aqi"], label="European AQI", color="steelblue", linewidth=1.2)
plt.title("AQI Trends Over Time")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/aqi_trends.png", dpi=300)
plt.close()

# Distribution Plots
print("Generating distribution plots for key features...")

key_features = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "pm2_5",
    "pm10",
    "us_aqi"
]

for feature in key_features:
    if feature in df.columns:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[feature].dropna(), bins=30, kde=True)
        plt.title(f"Distribution of {feature}")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/{feature}_distribution.png", dpi=300)
        plt.close()

# Pairplot
print("Creating pairplot (this may take a while)...")

subset = df[["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "pm2_5", "pm10", "us_aqi"]].dropna()
sns.pairplot(subset, diag_kind="kde", corner=True)
plt.suptitle("Feature Relationships – Weather vs AQI", y=1.02)
plt.savefig(f"{OUTPUT_DIR}/pairplot_relationships.png", dpi=300)
plt.close()

print("\nEDA complete!")
print(f"Figures saved to: {OUTPUT_DIR}")
print(f"Summary stats saved to: reports/summary_statistics.csv")
