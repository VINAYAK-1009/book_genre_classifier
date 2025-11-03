"""
📚 Enhanced Book Genre Classifier
Now includes:
✅ Model Performance Dashboard
✅ WordCloud Visualization
✅ Custom Dataset Upload
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download nltk resources
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# --------------------------
# Preprocessing
# --------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)


@st.cache_resource
def train_model(df, model_type="Naive Bayes"):
    df['clean_text'] = df['text'].apply(preprocess_text)
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['genre']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_type == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    else:
        model = MultinomialNB()

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    return model, vectorizer, acc, cm, report


# --------------------------
# STREAMLIT UI
# --------------------------
st.set_page_config(page_title="📚 Book Genre Classifier", layout="wide")

st.title("📚 Book Genre Classifier — Enhanced Edition")

# 📥 Dataset upload or default
uploaded_file = st.file_uploader("Upload your dataset (CSV with 'text' and 'genre' columns)", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Custom dataset loaded successfully!")
else:
    df = pd.read_csv("books.csv")
    st.info("Using default dataset (books.csv)")

# Choose model type
model_type = st.selectbox("Select Model", ["Naive Bayes", "Logistic Regression"])

with st.spinner("Training model... ⏳"):
    model, vectorizer, acc, cm, report = train_model(df, model_type)

st.success(f"✅ {model_type} Model Trained — Accuracy: **{acc*100:.2f}%**")

# --------------------------
# 📊 Model Performance Dashboard
# --------------------------
st.header("📊 Model Performance Dashboard")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    st.pyplot(fig)

with col2:
    st.subheader("Classification Report")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.background_gradient(cmap='Blues'))

# --------------------------
# ☁️ WordCloud Visualization
# --------------------------
st.header("☁️ WordCloud by Genre")
selected_genre = st.selectbox("Select Genre for WordCloud", df['genre'].unique())
genre_text = " ".join(df[df['genre'] == selected_genre]['text'])
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(genre_text)
fig, ax = plt.subplots(figsize=(8, 4))
ax.imshow(wordcloud, interpolation="bilinear")
ax.axis("off")
st.pyplot(fig)

# --------------------------
# 🔮 Prediction Section
# --------------------------
st.header("🔮 Predict Genre from Description")
user_input = st.text_area("Enter a book description:")

if st.button("Predict Genre"):
    if user_input.strip():
        clean_text = preprocess_text(user_input)
        vec = vectorizer.transform([clean_text])
        pred = model.predict(vec)[0]
        st.success(f"Predicted Genre: **{pred.capitalize()}**")
    else:
        st.warning("Please enter a description before predicting!")
