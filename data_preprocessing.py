
import pandas as pd
import matplotlib.pyplot as plt


def load_data(file_path):
    df = pd.read_csv(file_path)
    return df


def preprocess_data(df):
    df['DateTime'] = pd.to_datetime(df['DateTime'])

    df = df.sort_values(by='DateTime').reset_index(drop=True)

    df['Date'] = df['DateTime'].dt.date
    df['Hour'] = df['DateTime'].dt.hour

    return df


def validate_data(df):
    print(df.isnull().sum())
    print(df.duplicated().sum())
    print(df['DateTime'].duplicated().sum())
    print((df['Consumption_Wh'] < 0).sum())
    print(df.groupby('Date').size())
    print(df.groupby('Date')['Hour'].nunique())


def calculate_energy_cost(df):
    df['Consumption_kWh'] = df['Consumption_Wh'] / 1000

    df['Hourly_Cost'] = df['Consumption_kWh'] * df['Price_per_kWh']

    print(df.head())

    return df

def prepare_weekly_data(df):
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

    return weekly_data


def main():
    file_path = "data/London_Energy_Week_Simplified.csv"

    df = load_data(file_path)

    df = preprocess_data(df)

    validate_data(df)

    df = calculate_energy_cost(df)

    get_consumption_summary(df)

    plot_hourly_consumption(df)

    plot_daily_consumption(df)

    weekly_data = prepare_weekly_data(df)

    return df, weekly_data


if __name__ == "__main__":
    df, weekly_data = main()
