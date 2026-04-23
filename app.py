import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import joblib

# Layout config
st.set_page_config(page_title="Menu Intelligence Dashboard", page_icon="🍴", layout="wide")

st.title("🍴 Menu Engineering & NLP Insights")
st.markdown("Sentiment analysis optimized for restaurant profitability.")

# Sidebar metrics
st.sidebar.header("Model Performance")
st.sidebar.metric(label="F-Beta Score (Beta=2)", value="0.9044")

# Static Datasets
stars_data = {
    'Item': ['Burger', 'Sandwich', 'Tacos', 'Cheese', 'Pizza', 'Chicken'],
    'Mentions': [170, 170, 200, 240, 250, 270],
    'Sentiment': [0.68, 0.90, 0.82, 0.75, 0.72, 0.75]
}
df_stars = pd.DataFrame(stars_data)

alerts_data = {
    'Factor': ['Manager', 'Hour', 'Money', 'Price', 'Wait'],
    'Frequency': [55, 61, 52, 100, 45]
}
df_alerts = pd.DataFrame(alerts_data)

# Row 1: Charts
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🌟 Top 'Star' Items")
    fig_stars = px.bar(df_stars, x='Mentions', y='Item', orientation='h', 
                       color='Sentiment', color_continuous_scale='Greens')
    st.plotly_chart(fig_stars, use_container_width=True)

with col2:
    st.subheader("⚠️ Service Alerts")
    st.table(df_alerts)

# Row 2: Wordcloud
st.divider()
st.header("☁️ Common Complaints")
negative_text = "manager hour money price wait cold salty small slow bad"
wordcloud = WordCloud(width=800, height=400, background_color="white", colormap="Reds").generate(negative_text)

fig, ax = plt.subplots(figsize=(10, 5))
ax.imshow(wordcloud, interpolation='bilinear')
ax.axis("off")
st.pyplot(fig)

# Row 3: Live Predictor
st.divider()
st.header("🔮 Real-Time Sentiment Predictor")

@st.cache_resource
def load_models():
    model = joblib.load('modelo_sentimiento.pkl')
    vec = joblib.load('vectorizador_tfidf.pkl')
    return model, vec

try:
    model, vec = load_models()
    user_review = st.text_area("Paste a customer review to test the AI:")

    if user_review:
        review_vec = vec.transform([user_review])
        pred = model.predict(review_vec)[0]
        prob = model.predict_proba(review_vec)[0]

        if pred == 1:
            st.success(f"✅ POSITIVE (Confidence: {prob[1]:.2%})")
        else:
            st.error(f"❌ NEGATIVE (Confidence: {prob[0]:.2%})")
except FileNotFoundError:
    st.warning("Please run the notebook to generate the .pkl model files.")