# Energy Consumption Optimization

A Python-based convex optimization project that minimizes household electricity costs by redistributing hourly energy consumption while preserving total daily energy demand.

The project explores the transition from a convex model to a non-convex model and restores convexity through quadratic regularization using CVXPY.

**44.582 kWh total energy · 7.93% cost savings · 8.61% reduction in squared consumption**

## Dataset

The project uses one week of household electricity consumption from the London Smart Meter dataset (January 14–20, 2013).

- 336 original half-hourly readings aggregated into 168 hourly records.
- 7 days, with 24 decision variables per day.
- Simplified electricity tariff levels: 1, 3 and 16 price units per kWh.
- Hourly consumption flexibility of ±50 Wh, with non-negative consumption.

Consumption is stored in Wh and converted to kWh for optimization. The tariff levels and flexibility limits are modeling assumptions, not verified historical tariffs or measured household flexibility.

## Mathematical Model

Let $x_t$ be optimized consumption in kWh, $b_t$ the recorded consumption and $p_t$ the electricity price at hour $t$.

### Shared constraints

$$
\max(0,b_t-0.05)\leq x_t\leq b_t+0.05
$$

$$
\sum_{t=1}^{24}x_t=\sum_{t=1}^{24}b_t
$$

### 1. Original Convex Model — Linear Programming (LP)

$$
\min_x \sum_{t=1}^{24}p_tx_t
$$

The objective is affine, with a zero Hessian, and satisfies CVXPY's DCP rules.

### 2. Non-Convex Model

$$
\min_x \sum_{t=1}^{24}p_t E_0\sqrt{\frac{x_t}{E_0}},\qquad E_0=1\ \mathrm{kWh}
$$

The objective is concave for positive consumption and positive prices. Minimizing it violates DCP rules, so CVXPY rejects the formulation and no optimized schedule is produced.

### 3. Restored Convex Model — Quadratic Programming (QP)

$$
\min_x \left(\sum_{t=1}^{24}p_tx_t+\lambda\sum_{t=1}^{24}x_t^2\right),\qquad \lambda=0.5
$$

The positive quadratic penalty restores strict convexity and encourages a more balanced energy distribution. The Hessian is $2\lambda I$, which is positive definite.

## Convexity Analysis

| Property | Original (LP) | Non-Convex | Restored (QP) |
|---|---|---|---|
| Objective | Linear | Square root | Quadratic |
| Curvature | Affine | Concave | Strictly convex |
| Second derivative (for positive consumption) | 0 | Negative | 1 |
| DCP compliant | Yes | No | Yes |
| Solver result | Optimal | DCP rejected | Optimal |

The dataset is also analyzed using its convex hull in the consumption–price plane. Two observed points, A = (73, 1) and B = (137, 16), have a midpoint (105, 8.5) that is absent from the dataset. This establishes that the observed point set is not convex; its convex hull and the model's feasible set are convex but are different sets.

## Results

| Metric | Recorded | Original (LP) | Restored (QP) |
|---|---:|---:|---:|
| Weekly energy (kWh) | 44.582 | 44.582 | 44.582 |
| Weekly electricity cost (price units) | 144.375 | 132.925 | 132.925 |
| Cost savings (price units) | — | 11.450 | 11.450 |
| Cost reduction | — | 7.93% | 7.93% |
| Sum of squared hourly consumption (kWh²) | — | 23.229 | 21.229 |

Both convex models achieved the same electricity cost at the displayed precision and satisfied all constraints across all seven days. Their hourly schedules differ on every day. The restored model reduces the sum of squared consumption by approximately 8.61% compared with the original model, without increasing the reported electricity cost. This metric does not imply that every daily peak decreases.

[View daily results](results/daily_summary.csv)

## Visualizations

- Dataset convex hull and missing midpoint.
- Original, non-convex and restored objective comparison.
- Curvature comparison and 3D objective exploration.
- Daily and weekly cost comparison.
- Hourly consumption before and after optimization.
- Energy distribution balance comparison.

[View all saved figures](results/figures/) · [Explore the visualization notebook](visualization.ipynb)

<details>
<summary>Saved figures gallery</summary>

| | |
|---|---|
| ![Saved plot 1](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.36.24%20AM.jpeg) | ![Saved plot 2](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.36.24%20AM%20%281%29.jpeg) |
| ![Saved plot 3](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.36.24%20AM%20%282%29.jpeg) | ![Saved plot 4](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.36.24%20AM%20%283%29.jpeg) |
| ![Saved plot 5](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.36.24%20AM%20%284%29.jpeg) | ![Saved plot 6](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.36.24%20AM%20%285%29.jpeg) |
| ![Saved plot 7](results/figures/WhatsApp%20Image%202026-12-07%20at%2012.41.11%20AM.jpeg) | |

</details>

## Project Structure

```text
Energy-Consumption-Optimization/
├── data/
├── docs/
├── notebooks/
├── results/
│   ├── figures/
│   └── daily_summary.csv
├── data_preprocessing.py
├── energy_model.py
├── convex_model.py
├── non_convex_model.py
├── restored_model.py
├── visualization.py
├── visualization.ipynb
├── main.py
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone https://github.com/Tasneem-Khaled/Energy-Consumption-Optimization.git
cd Energy-Consumption-Optimization
python -m pip install -r requirements.txt
python main.py
```

Running `main.py` loads the dataset, runs the three model stages, validates convexity and constraints, prints the daily and weekly results, exports `results/daily_summary.csv` and displays the final plots.

For detailed analysis, open `visualization.ipynb` in Jupyter or PyCharm. The notebook calls `main(show_plots=False)` to display plots in separate cells.

## Technologies

Python · NumPy · Pandas · CVXPY · SciPy · Matplotlib · Plotly · Jupyter Notebook

## Team Contributions

| Member | Responsibility |
|---|---|
| 1 | Data preprocessing and exploratory analysis |
| 2 | Shared energy model and constraints |
| 3 | Original convex model |
| 4 | Non-convex formulation and DCP analysis |
| 5 | Convexity restoration and quadratic model |
| 6 | Integration, validation and final visualizations |

---

Academic project — Convex Optimization
