import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
from datetime import datetime
import plotly.graph_objects as go

st.set_page_config(page_title="Predicción de Bitcoin", layout="centered")
st.title("💰 Predicción del Precio de Bitcoin con Prophet")
st.text("Jose Alfredo Jimenez Casanova - 29BV")

# Paso 1: Subir archivo CSV o usar ejemplo
st.sidebar.header("Opciones de entrada")
archivo = st.sidebar.file_uploader("Sube tu archivo CSV", type="csv")

if archivo is not None:
    df = pd.read_csv(archivo)
    st.success("Archivo cargado con éxito.")
else:
    st.info("Usando datos de ejemplo preprocesados.")
    df = pd.read_csv("data_btc.csv")  # Asegúrate de tener este archivo

# Validar columnas requeridas
if 'ds' not in df.columns or 'y' not in df.columns:
    st.error("El archivo debe contener las columnas 'ds' y 'y' (fecha y valor).")
    st.stop()

# Mostrar datos
st.subheader("📊 Datos Históricos")
st.dataframe(df.head())

# Paso 2: Seleccionar días a predecir
dias = st.sidebar.slider("Selecciona los días a predecir", min_value=7, max_value=90, value=30)

# Paso 3: Entrenar modelo y predecir
if st.sidebar.button("Ejecutar Predicción"):
    with st.spinner("Entrenando modelo Prophet..."):
        df['ds'] = pd.to_datetime(df['ds']).dt.tz_localize(None)
        df['y'] = pd.to_numeric(df['y'], errors='coerce')
        df = df.dropna()

        modelo = Prophet(daily_seasonality=True)
        modelo.fit(df)

        future = modelo.make_future_dataframe(periods=dias)
        forecast = modelo.predict(future)

    st.subheader(":bar_chart: Predicción del Precio")
    st.plotly_chart(plot_plotly(modelo, forecast))

    st.subheader("Componentes del Modelo")
    st.plotly_chart(plot_components_plotly(modelo, forecast))

    # Consulta por fecha
    st.sidebar.markdown("---")
    fecha_str = st.sidebar.text_input("Consultar predicción para una fecha (YYYY-MM-DD)")
    if fecha_str:
        try:
            fecha_dt = pd.to_datetime(fecha_str).normalize()
            pred = forecast[forecast['ds'].dt.normalize() == fecha_dt]
            if not pred.empty:
                valor = pred['yhat'].values[0]
                st.sidebar.success(f"Predicción para {fecha_dt.date()}: ${valor:.2f} USD")
            else:
                st.sidebar.warning("Fecha fuera del rango de predicción.")
        except:
            st.sidebar.error("Formato de fecha inválido. Usa YYYY-MM-DD.")