import os
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="ML vs DL Benchmark", page_icon="📊", layout="wide")

st.title("📊 Сравнительный анализ моделей ML и DL")
st.caption("Магистерская диссертация • Прогноз и оценка погрешности моделей в реальном времени")

dataset = st.sidebar.radio(
    "Выберите набор данных:",
    ["California Housing (Недвижимость)", "Medical Cost Insurance (Страхование)"],
)
ds_key = "california" if dataset.startswith("California") else "medical"

# ==================== CALIFORNIA HOUSING ====================
if ds_key == "california":
    st.subheader("Параметры района (California Housing)")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        med_inc = st.number_input("Медианный доход ($10k)", 0.5, 15.0, 3.87, step=0.1)
        house_age = st.slider("Возраст домов (лет)", 1, 52, 28)
    with col2:
        ave_rooms = st.number_input("Среднее кол-во комнат", 1.0, 25.0, 5.4, step=0.1)
        ave_bedrms = st.number_input("Среднее кол-во спален", 0.5, 10.0, 1.05, step=0.05)
    with col3:
        population = st.number_input("Население района", 3, 40000, 1425, step=50)
        ave_occup = st.number_input("Жильцов на домохозяйство", 0.5, 20.0, 3.0, step=0.1)
    with col4:
        latitude = st.number_input("Широта (Latitude)", 32.5, 42.0, 35.63, step=0.05)
        longitude = st.number_input("Долгота (Longitude)", -124.5, -114.0, -119.57, step=0.05)

    if st.button("🚀 Сравнить все модели", type="primary"):
        payload = {
            "MedInc": med_inc, "HouseAge": float(house_age),
            "AveRooms": ave_rooms, "AveBedrms": ave_bedrms,
            "Population": float(population), "AveOccup": ave_occup,
            "Latitude": latitude, "Longitude": longitude,
        }
        resp = requests.post(f"{API_URL}/compare/california", json=payload, timeout=15)
        resp.raise_for_status()
        df_res = pd.DataFrame(resp.json()["results"])

        df_res["Цена ($)"] = (df_res["prediction"] * 100_000).round(0).astype(int)
        df_res["Ср. ошибка (± $)"] = (df_res["test_mae"] * 100_000).round(0).astype(int)

        best = df_res.iloc[0]
        st.success(
            f"🏆 Лучшая модель по тесту: **{best['model']}** (R² = {best['test_r2']:.4f}) — "
            f"прогноз **${best['Цена ($)']:,.0f}** ± **${best['Ср. ошибка (± $)']:,.0f}** (средняя ошибка на тесте)"
        )

        c1, c2 = st.columns([1.15, 1])
        with c1:
            fig = px.bar(
                df_res,
                x="prediction",
                y="model",
                color="family",
                orientation="h",
                text="prediction",
                height=540,
                title="Прогнозы моделей (отсортировано по точности Test R²)",
                labels={"prediction": "Прогноз", "model": "", "family": "Класс модели"},
            )
            fig.update_xaxes(range=[0, df_res["prediction"].max() * 1.2])
            fig.update_traces(textposition="outside")
            fig.update_layout(
                yaxis={"categoryorder": "array", "categoryarray": df_res["model"].tolist()[::-1]},
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(t=100),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("### Прогнозы и ошибки на тестовой выборке")
            st.dataframe(
                df_res[["model", "prediction", "Цена ($)", "Ср. ошибка (± $)", "test_mse", "test_r2", "inference_ms"]].rename(
                    columns={
                        "model": "Модель",
                        "prediction": "Прогноз",
                        "test_mse": "Test MSE",
                        "test_r2": "Test R²",
                        "inference_ms": "Время (мс)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=490,
            )

# ==================== MEDICAL COST INSURANCE ====================
else:
    st.subheader("Параметры клиента (Medical Cost Personal Insurance)")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Возраст (лет)", 18, 64, 30)
        sex = st.selectbox("Пол", ["male", "female"], format_func=lambda x: "Мужской" if x == "male" else "Женский")
    with col2:
        bmi = st.number_input("Индекс массы тела (BMI)", 15.0, 55.0, 28.5, step=0.5)
        children = st.selectbox("Количество детей", [0, 1, 2, 3, 4, 5], index=1)
    with col3:
        smoker = st.selectbox("Курение", ["no", "yes"], format_func=lambda x: "Нет" if x == "no" else "Да")
        region = st.selectbox("Регион", ["southwest", "southeast", "northwest", "northeast"])

    if st.button("🚀 Сравнить все модели", type="primary"):
        payload = {"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}
        resp = requests.post(f"{API_URL}/compare/medical", json=payload, timeout=15)
        resp.raise_for_status()
        df_res = pd.DataFrame(resp.json()["results"])

        best = df_res.iloc[0]
        st.success(
            f"🏆 Лучшая модель по тесту: **{best['model']}** (R² = {best['test_r2']:.4f}) — "
            f"прогноз **${best['prediction']:,.2f}** ± **${best['test_mae']:,.2f}** (средняя ошибка на тесте)"
        )

        c1, c2 = st.columns([1.15, 1])
        with c1:
            fig = px.bar(
                df_res,
                x="prediction",
                y="model",
                color="family",
                orientation="h",
                text="prediction",
                height=540,
                title="Прогнозы стоимости страховки ($) (отсортировано по Test R²)",
                labels={"prediction": "Стоимость ($)", "model": "", "family": "Класс модели"},
            )
            fig.update_xaxes(range=[0, df_res["prediction"].max() * 1.22])
            fig.update_traces(texttemplate="%{text:.0f}$", textposition="outside")
            fig.update_layout(
                yaxis={"categoryorder": "array", "categoryarray": df_res["model"].tolist()[::-1]},
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(t=100),
            )
            st.plotly_chart(fig, use_container_width=True)


        with c2:
            st.markdown("### Прогнозы и ошибки на тестовой выборке")
            st.dataframe(
                df_res[["model", "prediction", "test_mae", "test_mse", "test_r2", "inference_ms"]].rename(
                    columns={
                        "model": "Модель",
                        "prediction": "Прогноз ($)",
                        "test_mae": "Ср. ошибка (± $)",
                        "test_mse": "Test MSE",
                        "test_r2": "Test R²",
                        "inference_ms": "Время (мс)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=490,
            )
