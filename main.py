import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

hotels_df = pd.read_csv("hotels_russia_full.csv", sep=';', encoding='cp1251')
print(f"Загружено отелей: {len(hotels_df)}")

users_df = pd.read_csv("users.csv", encoding='cp1251')
print(f"Загружено пользователей: {len(users_df)}")


def calculate_score(user, hotel):
    score = 3.0
    if user['preferred_trip_type'] == hotel['trip_type']:
        score += 1.5
    elif hotel['trip_type'] == 'бюджет' and user['preferred_trip_type'] == 'хостел':
        score += 1.0
    
    price = hotel['price']
    total_budget = user['total_budget']
    hotel_max = total_budget * 0.6
    
    if price <= hotel_max * 0.8:
        score += 1.0
    elif price <= hotel_max:
        score += 0.5
    elif price <= hotel_max * 1.2:
        score -= 0.5
    else:
        score -= 1.0
    
    if hotel['stars'] >= 4:
        score += 0.5
    elif hotel['stars'] <= 2:
        score -= 0.5
    
    if hotel['rating'] >= 9:
        score += 0.5
    elif hotel['rating'] <= 7:
        score -= 0.5
    
    if hotel['city'] == user.get('favorite_city', ''):
        score += 0.5
    
    return max(1, min(5, round(score, 1)))

X, y = [], []
for _, user in users_df.iterrows():
    for _, hotel in hotels_df.iterrows():
        score = calculate_score(user, hotel)
        features = [
            user['total_budget'],
            user['age'],
            1 if user['gender'] == 'М' else 0,
            1 if user['preferred_trip_type'] == hotel['trip_type'] else 0,
            hotel['price'],
            hotel['stars'],
            hotel['rating'],
            1 if hotel['city'] == user['favorite_city'] else 0
        ]
        X.append(features)
        y.append(score)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Модель 1: Линейная регрессия (базовая)
print("\nЛинейная регрессия")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)

print(f"   MAE: {mae_lr:.4f}")
print(f"   RMSE: {rmse_lr:.4f}")
print(f"   R²: {r2_lr:.4f}")

# Модель 2: Random Forest (ансамблевая)
print("\nRandom Forest Regressor")
rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"   MAE: {mae_rf:.4f}")
print(f"   RMSE: {rmse_rf:.4f}")
print(f"   R²: {r2_rf:.4f}")

print("Cравнение моделей")

print(f"{'Метрика':<15} {'Линейная регрессия':<20} {'Random Forest':<20}")

print(f"{'MAE':<15} {mae_lr:<20.4f} {mae_rf:<20.4f}")
print(f"{'RMSE':<15} {rmse_lr:<20.4f} {rmse_rf:<20.4f}")
print(f"{'R²':<15} {r2_lr:<20.4f} {r2_rf:<20.4f}")


best_model = "Random Forest" if r2_rf > r2_lr else "Линейная регрессия"
print(f"\nЛучшая модель: {best_model}")

# 1. Фактические vs предсказанные (две модели)
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
fig1.suptitle('Фактические vs предсказанные значения', fontsize=14, fontweight='bold')

axes1[0].scatter(y_test, y_pred_lr, alpha=0.5, color='#ff6b6b', s=20)
axes1[0].plot([1, 5], [1, 5], 'r--', linewidth=2)
axes1[0].set_xlabel('Фактическая оценка')
axes1[0].set_ylabel('Предсказанная оценка')
axes1[0].set_title(f'Линейная регрессия (R² = {r2_lr:.3f})')
axes1[0].set_xlim(1, 5)
axes1[0].set_ylim(1, 5)

axes1[1].scatter(y_test, y_pred_rf, alpha=0.5, color='#4ecdc4', s=20)
axes1[1].plot([1, 5], [1, 5], 'r--', linewidth=2)
axes1[1].set_xlabel('Фактическая оценка')
axes1[1].set_ylabel('Предсказанная оценка')
axes1[1].set_title(f'Random Forest (R² = {r2_rf:.3f})')
axes1[1].set_xlim(1, 5)
axes1[1].set_ylim(1, 5)

plt.tight_layout()
plt.savefig('predictions_comparison.png', dpi=150)

# 2. Распределение ошибок (гистограммы)
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle('Распределение ошибок моделей', fontsize=14, fontweight='bold')

errors_lr = y_test - y_pred_lr
errors_rf = y_test - y_pred_rf

axes2[0].hist(errors_lr, bins=30, color='#ff6b6b', edgecolor='black', alpha=0.7)
axes2[0].axvline(0, color='red', linestyle='--', linewidth=2)
axes2[0].set_xlabel('Ошибка предсказания')
axes2[0].set_ylabel('Количество')
axes2[0].set_title(f'Линейная регрессия\nСредняя ошибка: {np.mean(errors_lr):.3f}')

axes2[1].hist(errors_rf, bins=30, color='#4ecdc4', edgecolor='black', alpha=0.7)
axes2[1].axvline(0, color='red', linestyle='--', linewidth=2)
axes2[1].set_xlabel('Ошибка предсказания')
axes2[1].set_ylabel('Количество')
axes2[1].set_title(f'Random Forest\nСредняя ошибка: {np.mean(errors_rf):.3f}')

plt.tight_layout()
plt.savefig('errors_comparison.png', dpi=150)

# 3. Важность признаков для Random Forest
fig3, ax3 = plt.subplots(figsize=(10, 8))
feature_names = ['total_budget', 'age', 'gender_male', 'type_match', 'hotel_price', 'stars', 'hotel_rating', 'favorite_city_match']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
ax3.barh(range(len(feature_names)), importances[indices], color='teal', edgecolor='black')
ax3.set_yticks(range(len(feature_names)))
ax3.set_yticklabels([feature_names[i] for i in indices])
ax3.set_xlabel('Важность', fontsize=12)
ax3.set_title('Важность признаков (Random Forest)', fontsize=14, fontweight='bold')
ax3.invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)

# 4. Сводная таблица метрик (столбчатая диаграмма)
fig4, ax4 = plt.subplots(figsize=(10, 6))
metrics_names = ['MAE', 'RMSE', 'R²']
lr_metrics = [mae_lr, rmse_lr, r2_lr]
rf_metrics = [mae_rf, rmse_rf, r2_rf]

x = np.arange(len(metrics_names))
width = 0.35

bars1 = ax4.bar(x - width/2, lr_metrics, width, label='Линейная регрессия', color='#ff6b6b', edgecolor='black')
bars2 = ax4.bar(x + width/2, rf_metrics, width, label='Random Forest', color='#4ecdc4', edgecolor='black')

ax4.set_ylabel('Значение метрики')
ax4.set_title('Сравнение метрик моделей', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(metrics_names)
ax4.legend()

for bar in bars1:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{bar.get_height():.4f}', ha='center', fontsize=9)
for bar in bars2:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{bar.get_height():.4f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('metrics_bar_chart.png', dpi=150)

# ВСЕ ГОРОДА из датасета
all_cities = hotels_df['city'].unique().tolist()

coords = {
    "Москва": [55.75, 37.62],
    "Санкт-Петербург": [59.93, 30.33],
    "Сочи": [43.60, 39.73],
    "Новосибирск": [55.03, 82.92],
    "Казань": [55.79, 49.12],
    "Екатеринбург": [56.83, 60.60],
    "Краснодар": [45.03, 38.97],
    "Нижний Новгород": [56.33, 44.00],
    "Ростов-на-Дону": [47.23, 39.70],
    "Самара": [53.20, 50.15],
    "Уфа": [54.73, 55.97],
    "Челябинск": [55.15, 61.43],
    "Воронеж": [51.67, 39.18],
    "Пермь": [58.01, 56.25],
    "Волгоград": [48.71, 44.51],
    "Тюмень": [57.15, 65.53],
    "Саратов": [51.53, 46.03],
    "Тольятти": [53.51, 49.41]
}

result = {
    "models": {
        "linear_regression": {"mae": round(mae_lr, 4), "rmse": round(rmse_lr, 4), "r2": round(r2_lr, 4)},
        "random_forest": {"mae": round(mae_rf, 4), "rmse": round(rmse_rf, 4), "r2": round(r2_rf, 4)},
        "best_model": best_model
    },
    "cities": {}
}

for city in all_cities:
    city_hotels = hotels_df[hotels_df['city'] == city].copy()
    city_hotels = city_hotels.sort_values('rating', ascending=False).head(8)
    hotels = []
    for _, row in city_hotels.iterrows():
        hotels.append({
            "name": row['hotel_name'],
            "price": row['price'],
            "rating": row['rating'],
            "stars": row['stars'],
            "trip_type": row['trip_type']
        })
    result["cities"][city] = {
        "hotels": hotels,
        "excursions": [
            {"name": f"Обзорная экскурсия по {city}", "price": 1200},
            {"name": f"Исторический центр {city}", "price": 800},
            {"name": f"Вечерняя прогулка по {city}", "price": 600}
        ],
        "transport": {"Метро": 50, "Автобус": 40, "Такси": 35},
        "coords": coords.get(city, [55.75, 37.62])
    }

with open("hotels_data.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)