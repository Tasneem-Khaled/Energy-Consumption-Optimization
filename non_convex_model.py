import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from data_preprocessing import main as load_weekly_data
from energy_model import energy_shared_model

E0 = 1.0

def build_non_convex_model(day_info):
    shared_model = energy_shared_model(day_info)
    x = shared_model["x"]
    prices = shared_model["prices"]
    constraints = shared_model["constraints"]

    objective = cp.Minimize(cp.sum(cp.multiply(prices, E0 * cp.sqrt(x / E0))))
    problem = cp.Problem(objective, constraints)

    return problem, x

def check_non_convex_model(problem):
    print("--- Non-Convex Model Check ---")
    curvature = problem.objective.expr.curvature
    is_dcp = problem.is_dcp()
    status = None
    dcp_error = None

    try:
        problem.solve()
        status = problem.status
    except cp.error.DCPError as error:
        dcp_error = str(error)

    return {
        "curvature": curvature,
        "is_dcp": is_dcp,
        "status": status,
        "dcp_error": dcp_error
    }

def plot_concave_function():
    price = 16
    lower = 0.070
    upper = 0.170
    midpoint = (lower + upper) / 2
    x_values = np.linspace(lower, upper, 100)
    y_values = price * E0 * np.sqrt(x_values / E0)
    lower_value = price * E0 * np.sqrt(lower / E0)
    upper_value = price * E0 * np.sqrt(upper / E0)
    midpoint_value = price * E0 * np.sqrt(midpoint / E0)
    chord_midpoint = (lower_value + upper_value) / 2
    chord_values = np.linspace(lower_value, upper_value, 100)

    plt.figure(figsize=(8, 5))

    plt.plot(x_values, y_values, label="Concave function")
    plt.plot(x_values, chord_values, "--", label="Chord")
    plt.scatter(midpoint, midpoint_value, color="red", zorder=5, label=f"Curve at midpoint ({midpoint_value:.3f})")
    plt.scatter(midpoint, chord_midpoint, color="green", zorder=5,label=f"Chord at midpoint ({chord_midpoint:.3f})")

    plt.xlabel("Energy (kWh)")
    plt.ylabel("Objective contribution")
    plt.title("Non-Convex Objective: Square Root Function")
    plt.legend()
    plt.grid(True)
    plt.savefig("non_convex_plot.png")
    plt.show()

def test_one_day():
    df, weekly_data = load_weekly_data()
    day_data = weekly_data[0]
    print("Testing date:", day_data['Date'])
    problem, x = build_non_convex_model(day_data)
    results = check_non_convex_model(problem)
    print("--- Results ---")
    print("Objective curvature:", results["curvature"])
    print("Is DCP:", results["is_dcp"])
    print("Solver status:", results["status"])
    if results["dcp_error"]:
        print("Expected DCP Error:", results["dcp_error"])

if __name__ == "__main__":
    print("Non-Convex Model Demonstration")
    plot_concave_function()
    test_one_day()
