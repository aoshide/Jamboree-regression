import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Загружаем датасет
df = pd.read_csv("data/jamboree_dataset.csv")

# Выбираем признаки для предсказания
features = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
X = df[features]
y = df['Chance of Admit ']

# Разделяем данные на тренировочную и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Обучаем модель линейной регрессии
model = LinearRegression()
model.fit(X_train, y_train)

# Делаем предсказания
y_pred = model.predict(X_test)

# Рассчитываем метрики качества
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = mse ** 0.5

print("=" * 50)
print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ МОДЕЛИ")
print("=" * 50)
print(f"R² Score (Accuracy): {r2:.4f} ({r2*100:.2f}%)")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print("=" * 50)

# Сохраняем модель
joblib.dump(model, 'model_jamboree.pkl')
print("\n✓ Модель сохранена как 'model_jamboree.pkl'")

# Создаем визуализацию результатов
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График 1: Предсказанные vs Реальные значения
axes[0].scatter(y_test, y_pred, color='blue', alpha=0.6, edgecolors='k')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             color='red', lw=2, label='Идеальный прогноз')
axes[0].set_xlabel("Реальные значения (Chance of Admit)", fontsize=11)
axes[0].set_ylabel("Предсказанные значения", fontsize=11)
axes[0].set_title(f"Линейная регрессия (R² = {r2:.4f})", fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# График 2: Остатки (Residuals)
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, color='green', alpha=0.6, edgecolors='k')
axes[1].axhline(y=0, color='red', lw=2, linestyle='--')
axes[1].set_xlabel("Предсказанные значения", fontsize=11)
axes[1].set_ylabel("Остатки", fontsize=11)
axes[1].set_title("График остатков", fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
print("✓ График сохранен как 'model_performance.png'")
plt.show()

# Выводим коэффициенты модели
print("\n" + "=" * 50)
print("КОЭФФИЦИЕНТЫ МОДЕЛИ")
print("=" * 50)
for feature, coef in zip(features, model.coef_):
    print(f"{feature:20s}: {coef:10.6f}")
print(f"{'Intercept':20s}: {model.intercept_:10.6f}")
print("=" * 50)
