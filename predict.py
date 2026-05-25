import pandas as pd

from model_training import get_season


def prepare_forecast_features(forecast_df, historical_df, X_columns, best_version):
    forecast_features = forecast_df.copy()
    forecast_features["time"] = pd.to_datetime(forecast_features["time"])

    forecast_features["month"] = forecast_features["time"].dt.month
    forecast_features["dayofyear"] = forecast_features["time"].dt.dayofyear
    forecast_features["season"] = forecast_features["month"].apply(get_season)

    if best_version == "with_lag":
        lag_columns = [
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "wind_speed_10m_max",
            "wind_gusts_10m_max",
            "shortwave_radiation_sum",
            "et0_fao_evapotranspiration"
        ]

        last_historical_row = historical_df.sort_values("time").iloc[-1]

        for col in lag_columns:
            forecast_features[f"{col}_lag1"] = forecast_features[col].shift(1)
            forecast_features.loc[0, f"{col}_lag1"] = last_historical_row[col]

    X_forecast = forecast_features.drop(columns=["time"])
    X_forecast = X_forecast[X_columns]

    return X_forecast


def make_rain_forecast(model, forecast_df, X_forecast):
    forecast_pred = model.predict(X_forecast)
    forecast_proba = model.predict_proba(X_forecast)[:, 1]

    result = forecast_df.copy()
    result["rain_prediction"] = forecast_pred
    result["rain_probability"] = forecast_proba

    result["prediction_text"] = result["rain_prediction"].map({
        1: "Опади очікуються",
        0: "Опадів не очікується"
    })

    return result