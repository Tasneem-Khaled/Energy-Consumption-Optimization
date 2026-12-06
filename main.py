import numpy as np
import pandas as pd
from pathlib import Path

from data_preprocessing import (
    load_data, preprocess_data, validate_data,
    calculate_energy_cost, prepare_weekly_data
)
from convex_model import solve_convex_model
from non_convex_model import build_non_convex_model, check_non_convex_model, E0
from restored_model import solve_restored_model
import visualization as viz

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data/London_Energy_Week_Simplified.csv"
RESULTS_DIR = ROOT / "results"
LAMBDA = 0.5


def main(show_plots=True):
    df = preprocess_data(load_data(str(DATA_PATH)))
    validate_data(df)
    df = calculate_energy_cost(df)
    weekly = prepare_weekly_data(df)

    assert len(df) == 168 and len(weekly) == 7
    assert all(len(day["baseline_energy"]) == 24 for day in weekly)

    print("\n=== Dataset ===")
    print(f"Records: {len(df)}")
    print(f"Days: {len(weekly)}")
    print(f"Total Energy: {df['Consumption_Wh'].sum() / 1000:.3f} kWh")

    print("\n=== Mathematical Model ===")
    print("Original: Minimize sum(p*x)")
    print("Non-Convex: Minimize sum(p*E0*sqrt(x/E0))")
    print("Restored: Minimize sum(p*x) + lambda*sum(x^2)")
    print("Constraints: lower <= x <= upper, sum(x) = daily_energy")
    print(f"Lambda: {LAMBDA}")

    rows, solutions = [], []

    for day in weekly:
        lp = solve_convex_model(day)

        problem, _ = build_non_convex_model(day)
        nc = check_non_convex_model(problem)

        qp = solve_restored_model(day, lambda_value=LAMBDA)

        if not (
            lp["is_dcp"] and not nc["is_dcp"] and qp["is_dcp"]
            and lp["constraints_satisfied"]
            and qp["all_constraints_satisfied"]
            and qp["is_positive_definite"]
        ):
            raise RuntimeError(f"Validation failed: {day['Date']}")

        rows.append({
            "date": day["Date"],
            "recorded_bill": lp["baseline_cost"],
            "lp_bill": lp["optimized_cost"],
            "qp_bill": qp["tariff_bill"],
            "lp_saving": lp["cost_saving"],
            "qp_saving": qp["baseline_cost"] - qp["tariff_bill"],
            "lp_status": lp["status"],
            "qp_status": qp["status"],
            "lp_dcp": lp["is_dcp"],
            "nc_dcp": nc["is_dcp"],
            "qp_dcp": qp["is_dcp"],
            "lp_ok": lp["constraints_satisfied"],
            "qp_ok": qp["all_constraints_satisfied"]
        })

        solutions.append({
            "day": day, "lp": lp, "nc": nc, "qp": qp
        })

    summary = pd.DataFrame(rows)

    print("\n=== Convexity Checks ===")
    print(f"Original DCP: {summary['lp_dcp'].all()}")
    print(f"Non-Convex DCP: {summary['nc_dcp'].any()}")
    print(f"Restored DCP: {summary['qp_dcp'].all()}")
    print(f"Non-Convex Curvature: {solutions[0]['nc']['curvature']}")

    print("\n=== Second Derivative ===")
    print("Original: f''(x) = 0")
    print("Non-Convex: f''(x) = -p*sqrt(E0)/(4*x^(3/2)) < 0")
    print(f"Restored: f''(x) = {2 * LAMBDA} > 0")
    print(f"Restored Hessian Eigenvalues: {np.unique(solutions[0]['qp']['eigenvalues'])}")

    print("\n=== Constraints ===")
    print(f"Original Valid: {summary['lp_ok'].all()}")
    print(f"Restored Valid: {summary['qp_ok'].all()}")

    print("\n=== Dataset Convexity ===")
    points = df[["Consumption_Wh", "Price_per_kWh"]].to_numpy()
    A = points[points[:, 1] == 1][0]
    B = points[points[:, 1] == 16][0]
    M = (A + B) / 2

    print(f"A: {A}, B: {B}")
    print(f"Midpoint: {M}")
    print(f"Midpoint Exists: {np.any(np.all(np.isclose(points, M), axis=1))}")

    print("\n=== Daily Results ===")
    print(summary.round(3).to_string(index=False))

    rec, lp, qp = summary[["recorded_bill", "lp_bill", "qp_bill"]].sum()

    print("\n=== Weekly Results ===")
    print(f"Recorded Cost: {rec:.3f}")
    print(f"Convex Cost: {lp:.3f}")
    print(f"Restored Cost: {qp:.3f}")
    print(f"Convex Saving: {rec-lp:.3f} ({(1-lp/rec)*100:.2f}%)")
    print(f"Restored Saving: {rec-qp:.3f} ({(1-qp/rec)*100:.2f}%)")

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "daily_summary.csv", index=False)

    print("\nAll validation checks passed.")

    if show_plots:
        viz.plot_dataset_hull(df)
        viz.plot_objective_change(solutions, lam=LAMBDA)
        viz.plot_cost_comparison(summary)
        viz.plot_daily_schedule(solutions)
        viz.plot_balance_comparison(solutions)

    return summary, solutions


if __name__ == "__main__":
    main()