import streamlit as st
from transformers import pipeline
import torch

# --- 1. Cargar el Pipeline de Hugging Face (usando st.cache_resource) ---
@st.cache_resource
def load_sentiment_pipeline():
    """
    Carga el pipeline de análisis de sentimiento de Hugging Face.
    Usa st.cache_resource para asegurar que se carga solo una vez.
    """
    # Puedes especificar un modelo particular si lo deseas, ej: "distilbert-base-uncased-finetuned-sst-2-english"
    # Si no especificas, transformers intentará descargar uno por defecto.
    sentiment_pipeline = pipeline("sentiment-analysis")
    return sentiment_pipeline

# Cargar el pipeline una única vez al inicio de la aplicación
classifier = load_sentiment_pipeline()

# --- 2. Título y Descripción de la Aplicación ---
st.title("Análisis de Sentimiento con Hugging Face 🤗")
st.write("""
Esta aplicación utiliza un modelo de Hugging Face para determinar el sentimiento
(POSITIVO o NEGATIVO) de una frase que ingreses.
""")

# --- 3. Área de Texto para la Entrada del Usuario ---
st.header("Ingresa tu Texto Aquí:")
user_input = st.text_area("Escribe una frase o párrafo en inglés:", "Me encanta Streamlit y los modelos de Hugging Face!")

# --- 4. Botón para Realizar el Análisis ---
if st.button("Analizar Sentimiento"):
    if user_input: # Asegurarse de que el usuario ha ingresado algo
        # Realizar la predicción con el pipeline
        # El pipeline devuelve una lista de diccionarios, tomamos el primero
        result = classifier(user_input)[0]

        label = result['label']
        score = result['score']

        st.subheader("Resultado del Análisis:")

        # Mostrar el sentimiento con un color y emoji adecuados
        if label == 'POSITIVE':
            st.success(f"**Sentimiento: POSITIVO** 🎉")
        elif label == 'NEGATIVE':
            st.error(f"**Sentimiento: NEGATIVO** 😔")
        else:
            st.info(f"Sentimiento: {label}") # Por si el modelo tiene otras etiquetas

        st.write(f"Confianza: **{score:.2f}**") # Mostrar la confianza con 2 decimales

        # Opcional: Mostrar detalles técnicos para los curiosos
        with st.expander("Ver Detalles Técnicos"):
            st.json(result) # Muestra el resultado RAW del pipeline
            st.write("Este análisis fue realizado por un modelo pre-entrenado de Hugging Face.")

    else:
        st.warning("Por favor, ingresa algo de texto para analizar.")

# --- 5. Información Adicional (Opcional) ---
st.sidebar.header("Acerca de")
st.sidebar.info("Este demo utiliza un pipeline de `sentiment-analysis` de la librería Hugging Face `transformers`.")
st.sidebar.info("La carga del modelo se optimiza con `st.cache_resource` para un rendimiento rápido.")
st.sidebar.info("Desarrollado con Streamlit.")