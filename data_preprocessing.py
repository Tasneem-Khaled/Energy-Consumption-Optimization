import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
file_path = "data/London_Energy_Week_Simplified.csv"

df = pd.read_csv(file_path)
# print(df.head())
# print(df.shape)
# df.info()
# print(df.describe())

df['DateTime'] = pd.to_datetime(df['DateTime'])

df = df.sort_values(by='DateTime').reset_index(drop=True)

df['Date'] = df['DateTime'].dt.date
df['Hour'] = df['DateTime'].dt.hour

# print(df.dtypes)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df['DateTime'].duplicated().sum())
print((df['Consumption_Wh'] < 0).sum())
print(df.groupby('Date').size())
print(df.groupby('Date')['Hour'].nunique())

df['Consumption_kWh'] = df['Consumption_Wh'] / 1000

df['Hourly_Cost'] = df['Consumption_kWh'] * df['Price_per_kWh']

print(df.head())

# print(df['Consumption_Wh'].sum())

# print(df['Consumption_kWh'].sum())

dates = df['Date'].unique()
for day in dates:
    day_data = df[df['Date'] == day]
    daily_energy = day_data['Consumption_Wh'].sum()
    daily_cost = day_data['Hourly_Cost'].sum()


idmax = df['Consumption_Wh'].idxmax()
idmin = df['Consumption_Wh'].idxmin()

maxHour = df.loc[idmax]
minHour = df.loc[idmin]
print(df['Price_per_kWh'].value_counts().sort_index())

plt.figure(figsize=(12, 6))

plt.plot(df['DateTime'], df['Consumption_Wh'])

plt.title('Hourly Electricity Consumption')
plt.xlabel('Date and Time')
plt.ylabel('Consumption (Wh)')

plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()

dates = df['Date'].unique()

daily_energy = []

for day in dates:
    day_data = df[df['Date'] == day]
    daily_energy.append(day_data['Consumption_Wh'].sum())

plt.figure(figsize=(10, 5))

plt.bar(dates, daily_energy)

plt.title('Daily Electricity Consumption')
plt.xlabel('Date')
plt.ylabel('Consumption (Wh)')

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


weekly_data = []

dates = df['Date'].unique()

for day in dates:

    day_data = df[df['Date'] == day]

    baseline_energy = day_data['Consumption_kWh'].tolist()
    prices = day_data['Price_per_kWh'].tolist()
    timestamps = day_data['DateTime'].tolist()

    daily_energy = sum(baseline_energy)
    daily_cost = sum(day_data['Hourly_Cost'])

    lower_bounds = []
    upper_bounds = []

    for energy in baseline_energy:
        lower = max(0, energy - 0.05)
        upper = energy + 0.05

        lower_bounds.append(lower)
        upper_bounds.append(upper)

    day_info = {
        'Date': day,
        'baseline_energy': baseline_energy,
        'prices': prices,
        'timestamps': timestamps,
        'daily_energy': daily_energy,
        'daily_cost': daily_cost,
        'lower_bounds': lower_bounds,
        'upper_bounds': upper_bounds
    }

    weekly_data.append(day_info)
