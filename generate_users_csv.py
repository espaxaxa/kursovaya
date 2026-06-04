import pandas as pd
import random

print("="*60)
print("ГЕНЕРАЦИЯ ДАТАСЕТА ПОЛЬЗОВАТЕЛЕЙ (CSV)")
print("="*60)

# Параметры
n_users = 150
trip_types = ['бизнес', 'экскурсионный', 'пляжный', 'люкс', 'бюджет', 'хостел', 'горный']
cities = ['Москва', 'Санкт-Петербург', 'Сочи', 'Новосибирск', 'Казань', 'Екатеринбург', 'Краснодар', 'Нижний Новгород']

users_data = []

for i in range(n_users):
    preferred_type = random.choice(trip_types)
    
    # Общий бюджет на поездку (сутки) в зависимости от типа отдыха
    if preferred_type in ['бюджет', 'хостел']:
        total_budget = random.randint(2000, 6000)
    elif preferred_type in ['бизнес', 'экскурсионный']:
        total_budget = random.randint(6000, 15000)
    elif preferred_type in ['пляжный', 'горный']:
        total_budget = random.randint(8000, 20000)
    else:  # люкс
        total_budget = random.randint(20000, 70000)
    
    user = {
        'user_id': i + 1,
        'age': random.randint(18, 70),
        'gender': random.choice(['М', 'Ж']),
        'city': random.choice(cities),
        'preferred_trip_type': preferred_type,
        'total_budget': total_budget,  # общий бюджет на сутки
        'favorite_city': random.choice(cities)
    }
    users_data.append(user)

df_users = pd.DataFrame(users_data)
df_users.to_csv("users.csv", index=False, encoding='cp1251')

print(f"✅ Создано {len(df_users)} пользователей")
print(f"\n📊 Первые 5 строк:")
print(df_users.head())

print(f"\n📊 Статистика по типам отдыха:")
for t, count in df_users['preferred_trip_type'].value_counts().items():
    print(f"   {t}: {count} пользователей")

print(f"\n📊 Средний общий бюджет по типам:")
for t in df_users['preferred_trip_type'].unique():
    avg = df_users[df_users['preferred_trip_type'] == t]['total_budget'].mean()
    print(f"   {t}: {avg:.0f} ₽/сутки")

print(f"\n📊 Пол: М={len(df_users[df_users['gender']=='М'])}, Ж={len(df_users[df_users['gender']=='Ж'])}")
print(f"📊 Средний возраст: {df_users['age'].mean():.0f} лет")

print("\n✅ Файл users.csv создан")