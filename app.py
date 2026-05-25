import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import date, timedelta
import pycountry


from data_loader import search_city, load_historical_weather, load_forecast_weather
from model_training import train_full_pipeline
from predict import prepare_forecast_features, make_rain_forecast

def get_country_codes():
    countries = {}

    for country in pycountry.countries:
        countries[country.name] = country.alpha_2

    return dict(sorted(countries.items()))


COUNTRY_CODES = get_country_codes()

def get_feature_importance(model, feature_names):
    selector = model.named_steps["feature_selection"]
    model_step = model.named_steps["model"]

    feature_names = np.array(feature_names)

    if hasattr(selector, "get_support"):
        selected_features = feature_names[selector.get_support()]
    else:
        selected_features = feature_names

    if hasattr(model_step, "feature_importances_"):
        feature_importance = pd.DataFrame({
            "feature": selected_features,
            "importance": model_step.feature_importances_
        }).sort_values(by="importance", ascending=False)

    elif hasattr(model_step, "coef_"):
        feature_importance = pd.DataFrame({
            "feature": selected_features,
            "coefficient": model_step.coef_[0]
        })

        feature_importance["abs_coefficient"] = feature_importance["coefficient"].abs()

        feature_importance = feature_importance.sort_values(
            by="abs_coefficient",
            ascending=False
        )

    else:
        feature_importance = pd.DataFrame()

    return feature_importance

st.set_page_config(
    page_title="Прогноз опадів Open-Meteo",
    layout="wide"
)

st.title("Прогноз опадів на основі Open-Meteo та ML")

st.markdown(
    """
    Цей застосунок завантажує реальні метеодані з Open-Meteo,
    навчає моделі класифікації та прогнозує, чи очікуються опади.
    """
)

st.info(
    "Модель прогнозує факт наявності опадів на основі погодних показників. "
    "Цільова змінна формується через precipitation_sum, але сама ця ознака не використовується як вхідна, щоб уникнути витоку даних."
)

st.sidebar.header("Параметри")

country_name = st.sidebar.selectbox(
    "Країна",
    list(COUNTRY_CODES.keys()),
    index=list(COUNTRY_CODES.keys()).index("Ukraine")
)

country_code = COUNTRY_CODES[country_name]

st.sidebar.write(f"Код країни: `{country_code}`")

city_query = st.sidebar.text_input(
    "Почніть вводити назву міста англійською",
    value="Kyiv"
)

if st.sidebar.button("Показати варіанти міст"):
    try:
        city_results = search_city(city_query, country_code, count=10)
        st.session_state["city_results"] = city_results
        st.success("Варіанти міст знайдено.")
    except Exception as e:
        st.error(f"Помилка пошуку міста: {e}")

start_date = st.sidebar.date_input(
    "Дата початку історичного періоду",
    value=date.today() - timedelta(days=5*365)
)

end_date = st.sidebar.date_input(
    "Дата кінця історичного періоду",
    value=date.today() - timedelta(days=2)
)

forecast_days = st.sidebar.slider(
    "Кількість днів прогнозу",
    min_value=2,
    max_value=14,
    value=7
)

if "city_results" in st.session_state:
    city_results = st.session_state["city_results"].copy()

    city_results = city_results[city_results["country_code"] == country_code]

    if city_results.empty:
        st.warning("Для цієї країни не знайдено міст за введеним запитом.")
    else:
        city_results["label"] = (
            city_results["name"].astype(str) + ", " +
            city_results["country"].astype(str) + ", " +
            city_results["admin1"].fillna("").astype(str)
        )

        selected_option = st.selectbox(
            "Оберіть місто зі списку",
            city_results["label"].tolist()
        )

        selected_city = city_results[
            city_results["label"] == selected_option
        ].iloc[0]

    latitude = selected_city["latitude"]
    longitude = selected_city["longitude"]
    timezone = selected_city.get("timezone", "auto")

    st.write("Координати:", latitude, longitude)
    st.write("Timezone:", timezone)

    if st.button("2. Завантажити історичні дані"):
        try:
            weather = load_historical_weather(
                latitude,
                longitude,
                start_date,
                end_date,
                timezone
            )

            weather.to_csv("weather_daily.csv", index=False)

            st.session_state["weather"] = weather
            st.session_state["latitude"] = latitude
            st.session_state["longitude"] = longitude
            st.session_state["timezone"] = timezone

            st.success("Дані успішно завантажено.")
            st.dataframe(weather.head())

        except Exception as e:
            st.error(f"Помилка завантаження історичних даних: {e}")

if "weather" in st.session_state:
    weather = st.session_state["weather"]

    st.subheader("Історичні дані")
    st.write("Розмір датасету:", weather.shape)
    st.dataframe(weather.head())

    if st.button("3. Навчити моделі"):
        with st.spinner("Навчання моделей..."):
            final_model, comparison, best_version, best_model_name, X_columns = train_full_pipeline(weather)

        st.session_state["final_model"] = final_model
        st.session_state["comparison"] = comparison
        st.session_state["best_version"] = best_version
        st.session_state["best_model_name"] = best_model_name
        st.session_state["X_columns"] = X_columns

        st.success("Моделі навчено.")

        st.subheader("Порівняння моделей")
        st.dataframe(comparison)

        st.write("Найкраща версія:", best_version)
        st.write("Найкраща модель:", best_model_name)

        st.bar_chart(comparison.set_index("model")["f1"])

        feature_importance = get_feature_importance(
            final_model,
            X_columns
        )

        st.session_state["feature_importance"] = feature_importance



if "final_model" in st.session_state:

    st.subheader("Інтерпретація фінальної моделі")

    if "feature_importance" in st.session_state:
        feature_importance = st.session_state["feature_importance"]

        if not feature_importance.empty:
            top_features = feature_importance.head(10)

            st.write(
                "Нижче наведено 10 ознак, які мають найбільший вплив на прогноз фінальної моделі."
            )

            st.dataframe(top_features)

            fig, ax = plt.subplots(figsize=(10, 5))

            if "importance" in top_features.columns:
                ax.barh(top_features["feature"], top_features["importance"])
                ax.set_xlabel("Importance")
            else:
                ax.barh(top_features["feature"], top_features["coefficient"])
                ax.set_xlabel("Coefficient")

            ax.set_title("Top-10 найважливіших ознак")
            ax.invert_yaxis()

            st.pyplot(fig)

        else:
            st.info("Для цієї моделі неможливо автоматично отримати важливість ознак.")

    st.subheader("Прогноз опадів")

    if st.button("4. Отримати прогноз"):
        try:
            forecast = load_forecast_weather(
                st.session_state["latitude"],
                st.session_state["longitude"],
                forecast_days,
                st.session_state["timezone"]
            )

            X_forecast = prepare_forecast_features(
                forecast,
                st.session_state["weather"],
                st.session_state["X_columns"],
                st.session_state["best_version"]
            )

            forecast_result = make_rain_forecast(
                st.session_state["final_model"],
                forecast,
                X_forecast
            )

            forecast_result.to_csv("forecast_result.csv", index=False)

            st.success("Прогноз сформовано.")

            st.dataframe(
                forecast_result[[
                    "time",
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "wind_speed_10m_max",
                    "prediction_text",
                    "rain_probability"
                    ]]
)

            st.subheader("Ймовірність опадів за днями")
            st.line_chart(forecast_result.set_index("time")["rain_probability"])

        except Exception as e:
            st.error(f"Помилка прогнозу: {e}")