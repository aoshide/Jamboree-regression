# Примеры использования модели

## Пример 1: Обучение модели

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Загружаем данные
df = pd.read_csv("data/jamboree_dataset.csv")

# Выбираем признаки
features = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
X = df[features]
y = df['Chance of Admit ']

# Разделяем на train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Обучаем модель
model = LinearRegression()
model.fit(X_train, y_train)

# Сохраняем
joblib.dump(model, 'model_jamboree.pkl')
```

## Пример 2: Предсказание для одного студента

```python
import pandas as pd
import joblib

model = joblib.load('model_jamboree.pkl')

# Данные студента
student_data = pd.DataFrame({
    'GRE Score': [330],
    'TOEFL Score': [115],
    'University Rating': [5],
    'SOP': [4.5],
    'LOR ': [4.5],
    'CGPA': [9.5],
    'Research': [1]
})

# Предсказание
probability = model.predict(student_data)[0]
print(f"Вероятность поступления: {probability:.2%}")
```

## Пример 3: Предсказание для нескольких студентов

```python
import pandas as pd
import joblib

model = joblib.load('model_jamboree.pkl')

# Данные 3 студентов
students = pd.DataFrame({
    'GRE Score': [330, 310, 295],
    'TOEFL Score': [115, 103, 100],
    'University Rating': [5, 3, 2],
    'SOP': [4.5, 3.0, 2.5],
    'LOR ': [4.5, 3.0, 2.5],
    'CGPA': [9.5, 8.0, 7.5],
    'Research': [1, 0, 0]
})

# Предсказания
probabilities = model.predict(students)
students['Predicted_Chance'] = probabilities

print(students)
```

## Пример 4: Анализ признаков

```python
import pandas as pd
import joblib

model = joblib.load('model_jamboree.pkl')

features = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']

print("Коэффициенты признаков (вес влияния на вероятность):")
print("-" * 50)

for feature, coef in zip(features, model.coef_):
    importance = abs(coef)
    influence = "↑ Позитивное" if coef > 0 else "↓ Негативное"
    print(f"{feature:20s}: {coef:10.6f} ({influence})")

print(f"\nInterceptor (смещение): {model.intercept_:.6f}")
```

## Пример 5: Оценка качества модели

```python
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("data/jamboree_dataset.csv")
model = joblib.load('model_jamboree.pkl')

features = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
X = df[features]
y = df['Chance of Admit ']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

print("Метрики качества модели:")
print("-" * 50)
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE: {mean_squared_error(y_test, y_pred) ** 0.5:.4f}")
```

## Пример 6: Визуализация результатов

```python
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/jamboree_dataset.csv")
model = joblib.load('model_jamboree.pkl')

features = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
X = df[features]
y = df['Chance of Admit ']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

# График
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Реальные значения")
plt.ylabel("Предсказанные значения")
plt.title("Линейная регрессия: Предсказание vs Реальность")
plt.grid(True, alpha=0.3)
plt.show()
```
