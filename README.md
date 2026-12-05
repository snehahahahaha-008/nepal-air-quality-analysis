# Nepal Air Quality Analysis & 24-Hour PM2.5 Forecasting

## Live Dashboard
**Open the Interactive Streamlit Dashboard: 
(https://nepal-air-quality-analysis.streamlit.app/)**


An end-to-end data analytics and machine learning project analyzing air pollution (`PM2.5` and `PM10`) and weather conditions across four cities in Nepal (**Kathmandu, Pokhara, Butwal, and Dharan**), along with a 24-hour-ahead PM2.5 forecasting model presented in an interactive **Streamlit** dashboard.

> **Data Note:** Air quality (`PM2.5`, `PM10`) and weather data are sourced from Open-Meteo APIs and represent **modelled atmospheric estimates** rather than physical ground-station measurements.

## Key Findings
- **City Comparison:** Among the four cities, **Butwal** recorded the highest average modelled PM2.5 concentration.
- **Seasonal & Monthly Patterns:** Pollution peaks during **Winter (especially January)** and drops to its lowest levels during the **Monsoon** season.
- **Weather Impact:** `Temperature`, `wind speed`, and `rainfall` show negative correlations with PM2.5, and rainy hours are noticeably cleaner than dry hours.

## 24-Hour PM2.5 Forecasting Results
- **Features Used:** Current PM2.5, lag features (`1h`, `3h`, `24h`), 24-hour rolling mean PM2.5, `hour`, `month`, and `city`.
- **Train / Test Split:** Chronological split (Trained on `2023–2025`, evaluated on unseen `2026` data).
- **Results on Unseen 2026 Data:**
  - **Persistence Baseline:** MAE = `[YOUR_BASELINE_MAE]` µg/m³ | RMSE = `[YOUR_BASELINE_RMSE]` µg/m³
  - **XGBoost Regressor:** MAE = `[YOUR_XGB_MAE]` µg/m³ | RMSE = `[YOUR_XGB_RMSE]` µg/m³
  - **Beat Baseline?** `[Yes / No — check models/metrics.json]`

## Tech Stack
- **Python**, **Pandas**, **NumPy**, **Requests**
- **Matplotlib**, **Seaborn**, **Plotly**
- **Scikit-learn**, **XGBoost**, **Joblib**
- **Streamlit**

## Project Structure
```text
├── app.py                              # Interactive 5-tab Streamlit dashboard
├── data/nepal_air_quality_weather.csv  # Cleaned hourly dataset (2023–2026)
├── models/                             # Saved XGBoost pipeline, metrics & test predictions
├── notebooks/eda.ipynb                 # Exploratory data analysis notebook
├── screenshots/                        # Dashboard screenshots
├── src/
│   ├── collect_data.py                 # Open-Meteo API data collection & cleaning
│   └── train_model.py                  # Chronological split, baseline & XGBoost training
└── requirements.txt