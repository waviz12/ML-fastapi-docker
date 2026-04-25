import streamlit as st
import requests

st.set_page_config(page_title="Iris Classifier", layout="centered")
st.title(" Классификация цветков ириса")
st.markdown("Введите параметры цветка и получите предсказание вида.")

# Поля ввода (4 признака)
sepal_length = st.slider("Длина чашелистика (см)", 4.0, 8.0, 5.0)
sepal_width  = st.slider("Ширина чашелистика (см)", 2.0, 4.5, 3.0)
petal_length = st.slider("Длина лепестка (см)", 1.0, 7.0, 4.0)
petal_width  = st.slider("Ширина лепестка (см)", 0.1, 2.5, 1.0)

features = [sepal_length, sepal_width, petal_length, petal_width]

if st.button(" Предсказать"):
    api_url = "http://localhost:8000/predict"
    payload = {"features": features}
    try:
        response = requests.post(api_url, json=payload, timeout=3)
        if response.status_code == 200:
            species = response.json()["species"]
            st.success(f"**Вид ириса:** {species}")
        else:
            st.error(f"Ошибка API: {response.status_code}")
    except Exception as e:
        st.error(f"Не удалось подключиться к API. Запустите FastAPI: uvicorn main:app --reload")