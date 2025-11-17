# app.py

import streamlit as st
import pandas as pd
import requests
import plotly.express as px
from datetime import datetime, timedelta

# --- CONFIGURATION ---
API_URL = "http://127.0.0.1:8000/predict_aqi"
st.set_page_config(layout="wide", page_title="Lahore AQI Forecast")

# --- UI COMPONENTS ---

def display_metrics(df_forecast):
    # Calculate key metrics
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    current_aqi = df_forecast['predicted_us_aqi'].iloc[0]
    max_aqi = df_forecast['predicted_us_aqi'].max()
    avg_aqi = df_forecast['predicted_us_aqi'].mean()
    
    # Define AQI color codes for visual appeal (using US EPA standard)
    def get_aqi_color(aqi):
        if aqi <= 50: return "green"  # Good
        if aqi <= 100: return "yellow" # Moderate
        if aqi <= 150: return "orange" # Unhealthy for Sensitive Groups
        if aqi <= 200: return "red"    # Unhealthy
        if aqi <= 300: return "purple" # Very Unhealthy
        return "maroon" # Hazardous

    st.subheader(f"Current Status (As of: {current_time})")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric(
        label="Immediate Forecast (Next Hour)",
        value=f"{int(current_aqi)} US AQI",
        delta_color="off"
    )
    col2.metric(
        label="Peak Forecast (72h Max)",
        value=f"{int(max_aqi)} US AQI",
        delta=f"Color: {get_aqi_color(max_aqi).capitalize()}",
        delta_color="off"
    )
    col3.metric(
        label="72h Average AQI",
        value=f"{int(avg_aqi)} US AQI"
    )
    col4.markdown(f"**Current Risk Level**\n<h1 style='color: {get_aqi_color(current_aqi)};'>{get_aqi_color(current_aqi).upper()}</h1>", unsafe_allow_html=True)


def create_forecast_chart(df_forecast):
    """Creates a beautiful, interactive Plotly line chart."""
    
    # Create an hourly index for better visualization
    df_forecast['hour_index'] = range(len(df_forecast))

    fig = px.line(
        df_forecast,
        x="datetime",
        y="predicted_us_aqi",
        title="72-Hour Air Quality Index (US AQI) Forecast for Lahore",
        labels={"predicted_us_aqi": "Predicted US AQI", "datetime": "Time (UTC)"},
        template="plotly_white"
    )
    
    # Add colored zones based on AQI categories for visual appeal
    def add_aqi_zone(fig, upper_bound, name, color, opacity=0.15):
        fig.add_hrect(
            y0=0 if upper_bound < 51 else upper_bound - 50,
            y1=upper_bound,
            annotation_text=name,
            annotation_position="top left",
            fillcolor=color,
            opacity=opacity,
            line_width=0
        )
    
    add_aqi_zone(fig, 50, "Good", "green")
    add_aqi_zone(fig, 100, "Moderate", "yellow")
    add_aqi_zone(fig, 150, "Unhealthy (S.G.)", "orange")
    add_aqi_zone(fig, 200, "Unhealthy", "red")
    add_aqi_zone(fig, 300, "Very Unhealthy", "purple")
    add_aqi_zone(fig, df_forecast['predicted_us_aqi'].max() + 50, "Hazardous", "maroon")

    fig.update_layout(
        height=600,
        font=dict(size=14),
        hovermode="x unified"
    )
    
    st.plotly_chart(fig, use_container_width=True)


# --- MAIN STREAMLIT APP ---

def main_app():
    st.title("Lahore Air Quality Forecast Dashboard")
    st.markdown("Forecasting the US AQI for the next 72 hours using the Hopsworks-trained XGBoost Model.")
    st.divider()

    # --- Fetch Data ---
    try:
        response = requests.get(API_URL)
        response.raise_for_status() # Raises an exception for 4XX or 5XX status codes
        data = response.json()
        
        if data.get('status') == 'success':
            df_forecast = pd.DataFrame(data['forecast'])
            df_forecast['datetime'] = pd.to_datetime(df_forecast['datetime']).dt.tz_convert('Asia/Karachi') # Convert to local time
            
            # --- Display Components ---
            display_metrics(df_forecast)
            st.divider()
            create_forecast_chart(df_forecast)
            
            with st.expander("Raw Forecast Data Table"):
                st.dataframe(df_forecast)
            
        else:
            st.error(f"API Error: {data.get('error', 'Unknown error.')}")

    except requests.exceptions.RequestException as e:
        st.error(f"Connection Error: Could not connect to the Prediction API at {API_URL}.")
        st.info("Please ensure your Flask API is running locally via 'flask run --host=0.0.0.0 --port=8000' and the HOPSWORKS_API_KEY is set.")
        
if __name__ == "__main__":
    main_app()