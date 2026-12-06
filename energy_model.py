import numpy as np
import cvxpy as cp

def energy_shared_model(day_info):

  #Extract common inputs
  baseline = np.array(day_info["baseline_energy"], dtype=float)
  prices = np.array(day_info["prices"], dtype=float)
  daily_energy = float(day_info["daily_energy"])

  lower = np.array(day_info["lower_bounds"], dtype=float)
  upper = np.array(day_info["upper_bounds"], dtype=float)

  #Check that all hourly inputs contain 24 values
  inputs = [baseline, prices, lower, upper]

  for values in inputs:
      assert values.shape == (24,), f"Each daily input must contain 24 values"
      assert np.all(np.isfinite(values)), f"Inputs must contain finite values"

  #Check daily demand
  assert np.isfinite(daily_energy), f"Daily energy must be finite"

  tol = 1e-8

  #Check bounds
  assert not np.any(lower > upper + tol), f"Lower bounds cannot exceed upper bounds"

  #Check that original consumption is within bounds
  assert not np.any(lower > baseline + tol), f"Baseline violates lower bounds"

  assert not np.any(baseline > upper + tol), f"Baseline violates upper bounds"

  #Check that daily demand matches baseline consumption
  assert np.isclose(
    np.sum(baseline),
    daily_energy,
    rtol=0,
    atol=tol
  ), f"Daily energy does not match baseline consumption"

  #Check overall feasibility
  assert np.sum(lower) <= daily_energy + tol, f"Lower bounds make the problem infeasible"

  assert np.sum(upper) >= daily_energy - tol, f"Upper bounds make the problem infeasible"

  #Define decision variables
  x = cp.Variable(24, name="energy_schedule")

  #Create shared constraints
  constraints = [x >= lower, x <= upper, cp.sum(x) == daily_energy]

  #Return reusable model components
  return {
    "x": x,
    "constraints": constraints,
    "baseline": baseline,
    "prices": prices,
    "daily_energy": daily_energy,
    "lower_bounds": lower,
    "upper_bounds": upper
  }
