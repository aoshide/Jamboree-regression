import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

st.set_page_config(layout="wide", page_title="Прогноз поступления в ВУЗ")

# Загружаем данные и модель
df = pd.read_csv("data/jamboree_dataset.csv")
try:
    model = joblib.load('model_jamboree.pkl')
except:
    st.error("❌ Ошибка: Модель не найдена. Запустите train.py для обучения модели.")
    st.stop()

# Заголовок
st.title("📊 Прогноз вероятности поступления в университет")
st.write("**Тема:** Линейная регрессия в машинном обучении")
st.write("**Датасет:** Jamboree Admissions Dataset")

col_left, col_right = st.columns(2)

with col_left:
    st.header("🎯 Предсказание")
    
    # Подготовка данных для визуализации
    features = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
    X = df[features]
    y = df['Chance of Admit ']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)
    
    # График: Предсказанные vs Реальные
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, color='blue', alpha=0.5, edgecolors='k', s=50)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
            color='red', lw=2, label='Идеальный прогноз')
    ax.set_xlabel("Реальные значения (Chance of Admit)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Предсказанные значения", fontsize=11, fontweight='bold')
    ax.set_title("Результаты модели", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # Ввод данных для предсказания
    st.subheader("📝 Введите параметры студента:")
    
    col1, col2 = st.columns(2)
    with col1:
        gre = st.number_input("GRE Score (260-340)", value=320, min_value=260, max_value=340)
        university_rating = st.number_input("University Rating (1-5)", value=3, min_value=1, max_value=5)
        lor = st.number_input("LOR - Letter of Recommendation (1-5)", value=3.5, min_value=1.0, max_value=5.0, step=0.5)
    
    with col2:
        toefl = st.number_input("TOEFL Score (92-120)", value=110, min_value=92, max_value=120)
        sop = st.number_input("SOP - Statement of Purpose (1-5)", value=3.5, min_value=1.0, max_value=5.0, step=0.5)
        cgpa = st.number_input("CGPA - средний балл (6-10)", value=8.5, min_value=6.0, max_value=10.0, step=0.1)
    
    research = st.checkbox("Research experience (есть опыт исследований)")
    
    if st.button("🚀 Выполнить предсказание", use_container_width=True):
        input_row = pd.DataFrame(
            [[gre, toefl, university_rating, sop, lor, cgpa, int(research)]],
            columns=features
        )
        prediction = model.predict(input_row)[0]
        
        st.success(f"### Вероятность поступления: **{prediction:.2%}**")
        
        # Цветовая индикация
        if prediction >= 0.8:
            st.balloons()
            st.success("✓ **Высокий шанс поступления**")
        elif prediction >= 0.6:
            st.info("○ **Средний шанс поступления**")
        elif prediction >= 0.4:
            st.warning("✗ **Низкий шанс поступления**")
        else:
            st.error("✗✗ **Очень низкий шанс поступления**")

with col_right:
    st.header("📈 О датасете")
    
    st.metric("Всего записей", len(df))
    
    # Статистика
    st.subheader("📊 Статистика раздела")
    stats_df = df[features + ['Chance of Admit ']].describe().round(2)
    st.dataframe(stats_df, use_container_width=True)
    
    st.subheader("🔍 Примеры данных")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.subheader("📋 Колонки датасета")
    st.write(", ".join(df.columns))
    
    # Метрики модели
    from sklearn.metrics import r2_score, mean_absolute_error
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    st.subheader("✅ Качество модели")
    col_metrics1, col_metrics2 = st.columns(2)
    with col_metrics1:
        st.metric("R² Score (Accuracy)", f"{r2:.4f} ({r2*100:.2f}%)")
    with col_metrics2:
        st.metric("Mean Absolute Error", f"{mae:.4f}")
