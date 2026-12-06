import cvxpy as cp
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