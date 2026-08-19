[text](url)Welcome to the II-model-Noutbook wiki!
# ПРОЕКТ: Предсказание стоимости ноутбука (Machine Learning)
# Среда: Google Colab / Любой Python интерпретатор
# Алгоритм: Random Forest Regressor (Случайный лес)
# ==============================================================================

# 1. ИМПОРТ БИБЛИОТЕК
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Настройка стиля графиков
sns.set_theme(style="whitegrid")

# ==============================================================================
# 2. ПОДГОТОВКА ДАННЫХ
# ==============================================================================

# --- ВАРИАНТ А: Синтетические данные (для мгновенного запуска без файлов) ---
np.random.seed(42)
n_samples = 1500

ram = np.random.choice([4, 8, 16, 32, 64], n_samples, p=[0.1, 0.3, 0.4, 0.15, 0.05])
inches = np.random.choice([13.3, 14.0, 15.6, 17.3], n_samples)
weight = inches * 0.15 + np.random.normal(0, 0.2, n_samples)
cpu_score = np.random.choice([10, 20, 30, 40, 50], n_samples)
gpu_score = np.random.choice([0, 10, 20, 30, 40], n_samples)
brands = np.random.choice(['Apple', 'Dell', 'HP', 'Lenovo', 'Asus'], n_samples)
types = np.random.choice(['Ultrabook', 'Gaming', 'Notebook', '2in1'], n_samples)

brand_mult = {'Apple': 1.6, 'Dell': 1.0, 'HP': 0.95, 'Lenovo': 0.9, 'Asus': 0.95}
type_mult = {'Ultrabook': 1.2, 'Gaming': 1.5, 'Notebook': 0.8, '2in1': 1.1}

base_price = 200 + (ram * 30) + (cpu_score * 15) + (gpu_score * 25)
final_price = base_price * np.array([brand_mult[b] for b in brands]) * np.array([type_mult[t] for t in types])
final_price += np.random.normal(0, 150, n_samples)
final_price = np.maximum(final_price, 400)

df = pd.DataFrame({
    'RAM_GB': ram, 'Inches': inches, 'Weight_kg': weight, 
    'CPU_Score': cpu_score, 'GPU_Score': gpu_score, 
    'Brand': brands, 'Type': types, 'Price_USD': final_price
})

# --- ВАРИАНТ Б: Загрузка реальных данных (раскомментируйте строки ниже, если есть CSV) ---
# df = pd.read_csv('laptop_price.csv')
# df = df.dropna() # Удаление пустых строк
# Убедитесь, что названия колонок в вашем CSV совпадают с теми, что ниже в numeric_features и categorical_features

print("✅ Данные загружены. Первые 5 строк:")
display(df.head())

# ==============================================================================
# 3. ОБУЧЕНИЕ МОДЕЛИ
# ==============================================================================

# Разделяем данные на признаки (X) и целевую переменную (y - Цена)
X = df.drop('Price_USD', axis=1)
y = df['Price_USD']

# Делим на обучающую (80%) и тестовую (20%) выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Определяем типы признаков
numeric_features = ['RAM_GB', 'Inches', 'Weight_kg', 'CPU_Score', 'GPU_Score']
categorical_features = ['Brand', 'Type']

# Создаем предобработчик: масштабируем числа и превращаем текст в числа (One-Hot Encoding)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Создаем конвейер (Pipeline): предобработка + модель
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42))
])

# Обучаем модель
model.fit(X_train, y_train)
print("\n✅ Модель успешно обучена!")

# ==============================================================================
# 4. ОЦЕНКА КАЧЕСТВА И ВИЗУАЛИЗАЦИЯ
# ==============================================================================

# Предсказываем цены для тестовой выборки
y_pred = model.predict(X_test)

# Считаем метрики
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Метрики качества модели ---")
print(f"Средняя абсолютная ошибка (MAE): {mae:.2f} $")
print(f"Коэффициент детерминации (R2):   {r2:.4f} (чем ближе к 1.0, тем лучше)")

# График 1: Реальная цена vs Предсказанная
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.5, color='teal', edgecolor='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Идеальное предсказание')
plt.xlabel('Реальная цена ($)')
plt.ylabel('Предсказанная цена ($)')
plt.title('Зависимость предсказанной цены от реальной')
plt.legend()
plt.show()

# График 2: Важность признаков
feature_names = numeric_features + list(model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out())
importances = model.named_steps['regressor'].feature_importances_

feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp = feat_imp.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(x='Importance', y='Feature', data=feat_imp, palette='viridis')
plt.title('Важность характеристик при формировании цены')
plt.xlabel('Вклад в предсказание')
plt.show()

# ==============================================================================
# 5. ИСПОЛЬЗОВАНИЕ МОДЕЛИ (ПРЕДСКАЗАНИЕ ДЛЯ НОВЫХ ДАННЫХ)
# ==============================================================================

def predict_laptop_price(ram, inches, weight, cpu, gpu, brand, lap_type):
    """Функция для предсказания цены нового ноутбука по его характеристикам"""
    new_data = pd.DataFrame({
        'RAM_GB': [ram], 'Inches': [inches], 'Weight_kg': [weight],
        'CPU_Score': [cpu], 'GPU_Score': [gpu],
        'Brand': [brand], 'Type': [lap_type]
    })
    predicted_price = model.predict(new_data)[0]
    return predicted_price

print("\n--- ТЕСТОВЫЕ ПРЕДСКАЗАНИЯ ---")

# Тест 1: Бюджетная "печатная машинка"
price1 = predict_laptop_price(ram=8, inches=15.6, weight=2.2, cpu=10, gpu=0, brand='Lenovo', lap_type='Notebook')
print(f"1. Бюджетный ноутбук (Lenovo, 8GB RAM): {price1:.2f} $")

# Тест 2: Топовый игровой ноутбук
price2 = predict_laptop_price(ram=32, inches=17.3, weight=2.8, cpu=50, gpu=40, brand='Asus', lap_type='Gaming')
print(f"2. Игровой ноутбук (Asus, 32GB RAM, мощная GPU): {price2:.2f} $")

# Тест 3: Премиальный ультрабук
price3 = predict_laptop_price(ram=16, inches=14.0, weight=1.4, cpu=40, gpu=10, brand='Apple', lap_type='Ultrabook')
print(f"3. Премиум ультрабук (Apple, 16GB RAM): {price3:.2f} $")

print("\n🎉 Проект успешно выполнен!")











