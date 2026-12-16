# MovieLens 10M Recommendation System (`movielens-recsys-r`)

HarvardX **PH125.9x Data Science Capstone** project building a movie rating prediction system in R on the GroupLens MovieLens 10M dataset.

**Final Hold-Out Test RMSE:** **`0.799971`** *(target benchmark: `< 0.86490`)*

## Pipeline Overview

```mermaid
flowchart LR
    A[MovieLens 10M<br/>10,000,054 ratings] --> B[edx 90%<br/>9,000,055 rows]
    A --> C[final_holdout_test 10%<br/>999,999 rows<br/>Strictly Locked]
    B --> D[Internal Split<br/>80% train / 20% test]
    D --> E[Baselines & Regularization<br/>Movie, User, Genre, Year]
    D --> F[Matrix Factorization<br/>recosystem 3-Fold CV]
    F --> G[Retrain Best Model<br/>Full edx, dim=30]
    G --> H[Single Final Evaluation<br/>RMSE = 0.799971]
    C --> H
```

## Model Performance Summary

| Model | Evaluation Set | RMSE |
| :--- | :--- | :---: |
| 1. Global Mean Baseline | Internal `test_set` | 1.059904 |
| 2. Movie Effect ($b_i$) | Internal `test_set` | 0.943743 |
| 3. Movie + User Effect ($b_i + b_u$) | Internal `test_set` | 0.865932 |
| 4. Regularized Movie + User ($\lambda = 5.0$) | Internal `test_set` | 0.865242 |
| 5. Regularized Movie + User + Genre + Release Year ($\lambda = 4.5$) | Internal `test_set` | 0.864672 |
| 6. Parallel Matrix Factorization (`recosystem`, $k = 30$) | Internal `test_set` | 0.803368 |
| **Final Model: Matrix Factorization (Trained on Full `edx`)** | **`final_holdout_test`** | **`0.799971`** |

* **Final Hold-Out MAE:** `0.620990`
* **Within ±0.5 stars:** `49.7%` of predictions
* **Within ±1.0 star:** `80.5%` of predictions

## Repository Contents

* `movielens_project.R` — End-to-end R script (downloads dataset, performs EDA, builds and tunes all 6 models, and computes final hold-out RMSE).
* `movielens_report.Rmd` — R Markdown source file for the technical report.
* `movielens_report.pdf` — Knitted PDF capstone report.

## How to Reproduce

1. Clone the repository and open `MovieLens Project.Rproj` in RStudio.
2. Run `source("movielens_project.R")` (automatically downloads MovieLens 10M, installs missing CRAN packages, trains all models, and prints the final hold-out RMSE).
3. Knit `movielens_report.Rmd` to regenerate `movielens_report.pdf`.