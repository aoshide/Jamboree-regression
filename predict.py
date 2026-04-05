import joblib
import pandas as pd

try:
    model = joblib.load('model_jamboree.pkl')
except FileNotFoundError:
    print("❌ Ошибка: Модель не найдена. Сначала запустите train.py")
    exit()

print("=" * 60)
print("СИСТЕМА ПРЕДСКАЗАНИЯ ВЕРОЯТНОСТИ ПОСТУПЛЕНИЯ")
print("=" * 60)

try:
    print("\nВведите параметры студента:")
    print("-" * 60)
    
    gre = float(input("GRE Score (260-340): "))
    toefl = float(input("TOEFL Score (92-120): "))
    university_rating = int(input("University Rating (1-5): "))
    sop = float(input("SOP - Statement of Purpose (1-5): "))
    lor = float(input("LOR - Letter of Recommendation (1-5): "))
    cgpa = float(input("CGPA - средний балл (6-10): "))
    research = int(input("Research experience (0-1, где 1=есть): "))

    input_data = pd.DataFrame(
        [[gre, toefl, university_rating, sop, lor, cgpa, research]],
        columns=['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
    )

    prediction = model.predict(input_data)
    probability = prediction[0]

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ ПРЕДСКАЗАНИЯ")
    print("=" * 60)
    print(f"Вероятность поступления: {probability:.2%}")
    print(f"Шанс (0-1): {probability:.4f}")
    
    if probability >= 0.8:
        print("Статус: ✓ Высокий шанс поступления")
    elif probability >= 0.6:
        print("Статус: ○ Средний шанс поступления")
    elif probability >= 0.4:
        print("Статус: ✗ Низкий шанс поступления")
    else:
        print("Статус: ✗✗ Очень низкий шанс поступления")
    print("=" * 60)

except ValueError as e:
    print(f"\n❌ Ошибка ввода: Пожалуйста, проверьте введенные данные")
    print(f"Детали: {e}")
except Exception as e:
    print(f"\n❌ Произошла ошибка: {e}")
