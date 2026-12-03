
import time
import requests
import pandas as pd
import os


# 1. PROJECT CONFIGURATION

# GPS coordinates (latitude and longitude) of the four cities
# We use these coordinates to request data from Open-Meteo.

CITIES = {
    "Kathmandu": {"lat": 27.7172, "lon": 85.3240},
    "Pokhara":   {"lat": 28.2096, "lon": 83.9856},
    "Butwal":    {"lat": 27.7006, "lon": 83.4484},
    "Dharan":    {"lat": 26.8125, "lon": 87.2835},
}

# Start and end dates for collecting historical data
# Both APIs will use the same date range.

START_DATE = "2023-01-01"
END_DATE = "2026-11-25"

# Open-Meteo API endpoints
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"



# 2. FETCH AIR QUALITY DATA

def fetch_air_quality(lat, lon, start_date, end_date):

    # Parameters sent to the Air Quality API
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["pm2_5", "pm10"],
        "timezone": "Asia/Kathmandu",
    }

    # Send GET request to the API
    resp = requests.get(AQ_URL, params=params, timeout=60)

    # Raise an error if the API request fails
    resp.raise_for_status()

    # Convert the JSON response into a Pandas DataFrame
    df = pd.DataFrame(resp.json()["hourly"])

    # Convert time column into proper datetime format
    df["time"] = pd.to_datetime(df["time"])

    return df


# 3. FETCH WEATHER DATA# ============================================================

def fetch_weather(lat, lon, start_date, end_date):

    # Parameters sent to the Weather API
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "precipitation",
        ],
        "timezone": "Asia/Kathmandu",
    }

    # Send GET request to the Weather API
    resp = requests.get(WEATHER_URL, params=params, timeout=60)

    # Raise an error if the API request fails
    resp.raise_for_status()

    # Convert the JSON response into a Pandas DataFrame
    df = pd.DataFrame(resp.json()["hourly"])

    # Convert time column into proper datetime format
    df["time"] = pd.to_datetime(df["time"])

    return df


# 4. ASSIGN NEPAL'S SEASONS


def assign_nepal_season(month):

    # Categorize each month into its corresponding season

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Pre-Monsoon"

    elif month in [6, 7, 8, 9]:
        return "Monsoon"

    else:
        return "Post-Monsoon"

# 5. MAIN FUNCTION

def main():

    # Empty list to store the data of all four cities
    all_city_frames = []

    # Loop through each city and its GPS coordinates
    for city, coords in CITIES.items():

        print(f"Downloading Air Quality & Weather for {city}...")

        # Fetch air quality data for the current city
        aq_df = fetch_air_quality(
            coords["lat"], coords["lon"], START_DATE, END_DATE
        )

        # Fetch weather data for the current city
        wx_df = fetch_weather(
            coords["lat"], coords["lon"], START_DATE, END_DATE
        )

        # Combine both datasets using their matching timestamps
        merged = pd.merge(aq_df, wx_df, on="time", how="inner")

        # Add the city name to identify where the data belongs
        merged["city"] = city

        # Store the combined city dataset in our list
        all_city_frames.append(merged)

        # Pause for one second before requesting the next city
        time.sleep(1)

  
    # 6. COMBINE DATA FROM ALL FOUR CITIES

    # Stack all city DataFrames into one large DataFrame
    full_df = pd.concat(all_city_frames, ignore_index=True)

    # Rename technical column names into simpler names
    full_df = full_df.rename(columns={
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed",
        "precipitation": "rainfall",
    })

    # Sort records by city and timestamp (oldest to newest)
    full_df = full_df.sort_values(
        ["city", "time"]
    ).reset_index(drop=True)

    # 7. CHECK AND HANDLE MISSING VALUES

    # Display the number of missing values in each column
    print("\nMissing values before cleaning:")
    print(full_df.isna().sum())

    # Select numerical columns that need cleaning
    numeric_cols = [
        "pm2_5",
        "pm10",
        "temperature",
        "humidity",
        "wind_speed",
        "rainfall"
    ]

    # Fill small gaps of up to six consecutive missing hours
    # using linear interpolation, separately for each city
    full_df[numeric_cols] = full_df.groupby("city")[numeric_cols].transform(
        lambda s: s.interpolate(method="linear", limit=6)
    )

    # Remove rows that still contain missing values
    full_df = full_df.dropna().reset_index(drop=True)

    # Display missing values after cleaning
    print("\nMissing values after cleaning:")
    print(full_df.isna().sum())

   
    # 8. FEATURE ENGINEERING
  
    # Extract year, month and hour from the timestamp
    full_df["year"] = full_df["time"].dt.year
    full_df["month"] = full_df["time"].dt.month
    full_df["hour"] = full_df["time"].dt.hour

    # Extract date without the time component
    full_df["date"] = full_df["time"].dt.date

    # Assign a season based on the month
    full_df["season"] = full_df["month"].apply(assign_nepal_season)

    # Create a Boolean column indicating whether rainfall occurred
    # True = Rainfall occurred; False = No rainfall
    full_df["is_rainy"] = full_df["rainfall"] > 0.0

    # 9. SAVE THE FINAL DATASET

    # Create the data folder if it does not already exist
    os.makedirs("data", exist_ok=True)

    # Specify the output CSV file location
    output_path = "data/nepal_air_quality_weather.csv"

    # Export the cleaned DataFrame into a CSV file
    # index=False prevents Pandas from adding an extra index column
    full_df.to_csv(output_path, index=False)

    # Display the final number of records saved
    print(f"\nDone! Saved {len(full_df):,} rows to {output_path}")

# 10. PROGRAM EXECUTION

# Run main() only when this file is executed directly
if __name__ == "__main__":
    main()


