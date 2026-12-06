import numpy as np
import cvxpy as cp


from energy_model import energy_shared_model

def solve_restored_model(day_info,lambda_value=0.5):
    if lambda_value <= 0:
        raise ValueError("lambda_value must be positive")
    
    
    shared_model = energy_shared_model(day_info)
    
    x=shared_model["x"]
    prices=shared_model["prices"]
    constraints=shared_model["constraints"]
    
    
    tariff_cost = cp.sum(cp.multiply(prices, x))
    quadratic_penalty = lambda_value * cp.sum_squares(x)
    
    objective=cp.Minimize(tariff_cost + quadratic_penalty)
    
    problem=cp.Problem(objective,constraints)
    is_dcp = problem.is_dcp()
    
    if is_dcp:
        problem.solve()
        status = problem.status
    else:
        status = "DCP check failed"
    
    
    
    if status == cp.OPTIMAL:
        x_opt = x.value
        gradient =prices+2*lambda_value*x_opt
        hessian = 2*lambda_value*np.eye(len(x_opt))
        eigenvalues=np.linalg.eigvalsh(hessian)
        is_positive_definite = np.all(eigenvalues > 0)
        
        lower = np.array(shared_model["lower_bounds"])
        upper = np.array(shared_model["upper_bounds"])
        daily_energy = shared_model["daily_energy"]

        tol=1e-6
        
        lower_ok = np.all(x_opt >= lower - tol)

        upper_ok = np.all(x_opt <= upper + tol)
        
        energy_ok=np.isclose(np.sum(x_opt),daily_energy,rtol=0, atol=tol)

        all_constraints_satisfied = (
            lower_ok and upper_ok and energy_ok
        )

        tariff_bill = np.dot(prices, x_opt)
        penalty_value=lambda_value*np.sum(np.square(x_opt))
        objective_score = problem.value
        baseline_cost = np.dot(
            prices,
            shared_model["baseline"]
        )
    else:
        x_opt = None
        tariff_bill = None
        penalty_value = None
        objective_score = None
        baseline_cost = None
        
        gradient = None
        hessian = None
        eigenvalues = None
        is_positive_definite = False

        lower_ok = None
        upper_ok = None
        energy_ok = None
        all_constraints_satisfied = False
    return {
        "status": status,
        "is_dcp": is_dcp,
        "x_opt": x_opt,
        "objective_score": objective_score,
        "tariff_bill": tariff_bill,
        "penalty_value": penalty_value,
        "baseline_cost": baseline_cost,
        
        "gradient": gradient,
        "hessian": hessian,
        "eigenvalues": eigenvalues,
        "is_positive_definite": is_positive_definite,
        
        "lower_ok": lower_ok,
        "upper_ok": upper_ok,
        "energy_ok": energy_ok,
        "all_constraints_satisfied": all_constraints_satisfied
    }