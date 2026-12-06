import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.spatial import ConvexHull
from non_convex_model import E0


def plot_dataset_hull(df):
    points = df[['Consumption_Wh', 'Price_per_kWh']].to_numpy()
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    vertices = np.vstack([vertices, vertices[0]])

    A = points[points[:, 1] == 1][0]
    B = points[points[:, 1] == 16][0]
    M = (A + B) / 2

    plt.figure(figsize=(10, 5))
    plt.scatter(points[:, 0], points[:, 1], alpha=0.6, label='Dataset')
    plt.plot(vertices[:, 0], vertices[:, 1], color='teal', label='Convex Hull')
    plt.fill(vertices[:, 0], vertices[:, 1], color='teal', alpha=0.1)
    plt.plot([A[0], B[0]], [A[1], B[1]], 'k--', label='Line AB')
    plt.scatter(M[0], M[1], color='red', label='Missing Midpoint', zorder=5)
    plt.annotate("A", A, xytext=(6, 6),textcoords="offset points")
    plt.annotate("B", B, xytext=(6, 6),textcoords="offset points")
    plt.annotate("Missing Midpoint", M, xytext=(10, 5),textcoords="offset points")
    plt.title('Dataset Convex Hull')
    plt.xlabel('Consumption (Wh)')
    plt.ylabel('Price per kWh')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


def plot_objective_change(solutions, lam=0.5):
    s = next(s for s in solutions if str(s['day']['Date']) == '2013-01-19')
    day = s['day']
    h = 17
    p = day['prices'][h]
    x0 = day['baseline_energy'][h]
    x = np.linspace(day['lower_bounds'][h], day['upper_bounds'][h], 200)

    linear = p * x
    non_convex = p * E0 * np.sqrt(x / E0)
    restored = p * x + lam * x**2
    chord = np.linspace(non_convex[0], non_convex[-1], len(x))

    plt.figure(figsize=(10, 5))
    plt.plot(x, linear, color='steelblue', label='Original Convex', linewidth=2)
    plt.plot(x, non_convex, color='darkorange', label='Non-Convex', linewidth=2)
    plt.plot(x, restored, '--', color='teal', label='Restored Convex', linewidth=2)
    plt.plot(x, chord, ':', color='gray', label='Non-Convex Chord')
    plt.title('Objective Change and Restoration | 19 Jan, 17:00')
    plt.xlabel('Consumption (kWh)')
    plt.ylabel('Hourly Objective Contribution')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(x, np.zeros_like(x), color='steelblue', label='Original Convex')
    plt.plot(x, lam * (x - x0)**2, color='teal', label='Restored Convex')
    plt.title('Original vs Restored Curvature | 19 Jan, 17:00')
    plt.xlabel('Consumption (kWh)')
    plt.ylabel('Deviation from Respective Tangent')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

def plot_balance_comparison(solutions):
    days = [str(s["day"]["Date"])[5:] for s in solutions]

    lp = [np.sum(s["lp"]["x_opt"]**2) for s in solutions]
    qp = [np.sum(s["qp"]["x_opt"]**2) for s in solutions]

    x = np.arange(len(days))

    plt.figure(figsize=(10, 5))

    plt.bar(x-0.2, lp, width=0.4, label="Original Convex")
    plt.bar(x+0.2, qp, width=0.4, label="Restored Convex")

    plt.xticks(x, days)
    plt.title("Energy Distribution Balance")
    plt.xlabel("Day")
    plt.ylabel("Sum of Squared Energy (kWh²)")
    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    plt.show()

def plot_cost_comparison(summary):
    days = pd.to_datetime(summary['date']).dt.strftime('%a')
    x = np.arange(len(days))
    w = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(x - w, summary['recorded_bill'], w, color='gray', label='Recorded')
    plt.bar(x, summary['lp_bill'], w, color='steelblue', label='Convex')
    plt.bar(x + w, summary['qp_bill'], w, color='teal', label='Restored')
    plt.xticks(x, days)
    plt.title('Daily Cost Comparison')
    plt.xlabel('Day')
    plt.ylabel('Cost (tariff units)')
    plt.legend()
    plt.grid(axis='y', alpha=0.2)
    plt.tight_layout()
    plt.show()

    totals = summary[['recorded_bill', 'lp_bill', 'qp_bill']].sum().to_numpy()
    plt.figure(figsize=(7, 5))
    bars = plt.bar(['Recorded', 'Convex', 'Restored'], totals,
                   color=['gray', 'steelblue', 'teal'])
    plt.bar_label(bars, fmt='%.3f', padding=3)
    plt.ylim(0, max(totals) * 1.15)
    plt.title('Weekly Cost Comparison')
    plt.ylabel('Cost (tariff units)')
    plt.tight_layout()
    plt.show()


def plot_daily_schedule(solutions):
    s = max(solutions, key=lambda s: s['lp']['cost_saving'])
    day = s['day']
    hours = np.arange(24)
    base = np.asarray(day['baseline_energy']) * 1000
    lp = np.asarray(s['lp']['x_opt']).flatten() * 1000
    qp = np.asarray(s['qp']['x_opt']).flatten() * 1000

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=base, mode='lines+markers',
                             name='Recorded', line=dict(color='gray')))
    fig.add_trace(go.Scatter(x=hours, y=lp, mode='lines+markers',
                             name='Convex', line=dict(color='steelblue')))
    fig.add_trace(go.Scatter(x=hours, y=qp, mode='lines+markers',
                             name='Restored', line=dict(color='teal', dash='dash'),
                             marker=dict(symbol='diamond-open')))
    fig.update_layout(title=f'Energy Consumption | {day["Date"]}',
                      xaxis_title='Hour', yaxis_title='Consumption (Wh)',
                      template='plotly_white', hovermode='x unified')
    fig.show()