import numpy as np
import cvxpy as cp

from energy_model import energy_shared_model

def solve_convex_model(day_info):
    model = energy_shared_model(day_info)
    x = model["x"]
    prices = np.asarray(model["prices"], dtype=float).flatten()
    baseline = np.asarray(model["baseline"], dtype=float).flatten()
    lower = np.asarray(model["lower_bounds"], dtype=float).flatten()
    upper = np.asarray(model["upper_bounds"], dtype=float).flatten()
    daily_energy = float(model["daily_energy"])
    baseline_cost = float(np.dot(prices, baseline))
    objective = cp.Minimize(cp.sum(cp.multiply(prices, x)))
    problem = cp.Problem(objective, model["constraints"])
    is_dcp = problem.is_dcp()
    result = {
        "status": None,
        "is_dcp": is_dcp,
        "x_opt": None,
        "baseline_cost": baseline_cost,
        "optimized_cost": None,
        "cost_saving": None,
        "constraints_satisfied": False,
    }
    if not is_dcp:
        result["status"] = "not_dcp"
        return result
    try:
        problem.solve()
    except cp.error.SolverError:
        result["status"] = "solver_error"
        return result

    result["status"] = problem.status
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return result

    if x.value is None:
        return result

    x_opt = np.asarray(x.value, dtype=float).flatten()

    if x_opt.shape != baseline.shape or not np.all(np.isfinite(x_opt)):
        result["status"] = "invalid_solution"
        return result

    optimized_cost = float(np.dot(prices, x_opt))
    cost_saving = baseline_cost - optimized_cost

    tolerance = 1e-6

    lower_ok = np.all(x_opt >= lower - tolerance)
    upper_ok = np.all(x_opt <= upper + tolerance)
    energy_ok = np.isclose(
        np.sum(x_opt),
        daily_energy,
        rtol=0,
        atol=tolerance,
    )

    constraints_satisfied = bool(lower_ok and upper_ok and energy_ok)
    result["x_opt"] = x_opt
    result["optimized_cost"] = optimized_cost
    result["cost_saving"] = cost_saving
    result["constraints_satisfied"] = constraints_satisfied

    return result
