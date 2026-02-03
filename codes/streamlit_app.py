import streamlit as st
import pandas as pd
import joblib

# ------------------------------
# Load trained model and feature columns
# ------------------------------
model = joblib.load("best_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("📦 Amazon Delivery Time Prediction")

st.sidebar.header("Order Details")

# ------------------------------
# Numeric inputs
# ------------------------------
agent_age = st.sidebar.number_input("Agent Age", min_value=18, max_value=65, value=30)
agent_rating = st.sidebar.number_input("Agent Rating", min_value=1, max_value=5, value=4)
distance_km = st.sidebar.number_input("Distance (km)", min_value=0.0, value=5.0)
hour_of_day = st.sidebar.number_input("Order Hour (0-23)", min_value=0, max_value=23, value=12)
day_of_week = st.sidebar.number_input("Day of Week (0=Mon, 6=Sun)", min_value=0, max_value=6, value=2)

# ------------------------------
# Categorical inputs
# ------------------------------
st.sidebar.subheader("Area Type")
area_urban = st.sidebar.checkbox("Urban")
area_semi = st.sidebar.checkbox("Semi-Urban")
area_other = st.sidebar.checkbox("Other")

st.sidebar.subheader("Vehicle")
vehicle_bike = st.sidebar.checkbox("Bike")
vehicle_car = st.sidebar.checkbox("Car")

st.sidebar.subheader("Traffic")
traffic_moderate = st.sidebar.checkbox("Moderate")
traffic_heavy = st.sidebar.checkbox("Heavy")

st.sidebar.subheader("Weather")
weather_clear = st.sidebar.checkbox("Clear")
weather_rainy = st.sidebar.checkbox("Rainy")

st.sidebar.subheader("Product Category")
category_electronics = st.sidebar.checkbox("Electronics")
category_clothing = st.sidebar.checkbox("Clothing")
category_books = st.sidebar.checkbox("Books")

# ------------------------------
# Create input DataFrame
# ------------------------------
input_dict = {
    "Agent_Age": [agent_age],
    "Agent_Rating": [agent_rating],
    "Distance_km": [distance_km],
    "Hour_of_Day": [hour_of_day],
    "Day_of_Week": [day_of_week],
    "Area_Urban": [1 if area_urban else 0],
    "Area_Semi-Urban": [1 if area_semi else 0],
    "Area_Other": [1 if area_other else 0],
    "Vehicle_Bike": [1 if vehicle_bike else 0],
    "Vehicle_Car": [1 if vehicle_car else 0],
    "Traffic_Moderate": [1 if traffic_moderate else 0],
    "Traffic_Heavy": [1 if traffic_heavy else 0],
    "Weather_Clear": [1 if weather_clear else 0],
    "Weather_Rainy": [1 if weather_rainy else 0],
    "Category_Electronics": [1 if category_electronics else 0],
    "Category_Clothing": [1 if category_clothing else 0],
    "Category_Books": [1 if category_books else 0]
}

input_df = pd.DataFrame(input_dict)

# ------------------------------
# Align columns with training
# ------------------------------
for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0  # add missing columns

input_df = input_df[feature_columns]  # reorder to match training

# ------------------------------
# Predict button
# ------------------------------
if st.button("Predict Delivery Time"):
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Delivery Time: {prediction:.2f} hours")
