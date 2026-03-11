import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression

st.title("Dashboard Analisis Angket Siswa")

uploaded_file = st.file_uploader("Upload File Excel", type=["xlsx"])

if uploaded_file:

    df = pd.read_excel(uploaded_file, header=1)
    df = df.drop(columns=["Unnamed: 0"])

    st.subheader("Data Responden")
    st.dataframe(df)

    soal = df.columns[1:]

    # -----------------------------
    # Statistik Deskriptif
    # -----------------------------
    st.subheader("Statistik Deskriptif")

    desc = df[soal].describe()
    st.dataframe(desc)

    # -----------------------------
    # Rata-rata tiap soal
    # -----------------------------
    st.subheader("Rata-rata Jawaban Tiap Soal")

    mean_scores = df[soal].mean()

    fig, ax = plt.subplots()
    mean_scores.plot(kind='bar', ax=ax)
    ax.set_ylabel("Mean")
    ax.set_title("Mean per Soal")

    st.pyplot(fig)

    # -----------------------------
    # Heatmap Korelasi
    # -----------------------------
    st.subheader("Heatmap Korelasi")

    corr = df[soal].corr()

    fig2, ax2 = plt.subplots(figsize=(10,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax2)

    st.pyplot(fig2)

    # -----------------------------
    # Scatter Plot
    # -----------------------------
    st.subheader("Hubungan Antar Variabel")

    x_var = st.selectbox("Pilih Variabel X", soal)
    y_var = st.selectbox("Pilih Variabel Y", soal)

    fig3, ax3 = plt.subplots()

    ax3.scatter(df[x_var], df[y_var])
    ax3.set_xlabel(x_var)
    ax3.set_ylabel(y_var)

    st.pyplot(fig3)

    # -----------------------------
    # Regresi Linear
    # -----------------------------
    st.subheader("Regresi Linear")

    X = df[[x_var]]
    y = df[y_var]

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)

    fig4, ax4 = plt.subplots()

    ax4.scatter(X, y)
    ax4.plot(X, y_pred)

    ax4.set_xlabel(x_var)
    ax4.set_ylabel(y_var)

    st.pyplot(fig4)

    st.write("Koefisien regresi:", model.coef_[0])
    st.write("Intercept:", model.intercept_)