# 🎬 MovieLens 10M Recommendation System: Matrix Factorization & Regularized Bias Modeling

[![HarvardX](https://img.shields.io/badge/HarvardX-PH125.9x%20Data%20Science%20Capstone-A51C30?style=flat&logo=edx&logoColor=white)](https://www.edx.org/certificates/professional-certificate/harvardx-data-science)
![R Version](https://img.shields.io/badge/R-4.6.2-276DC3?style=flat&logo=r&logoColor=white)
![Tidyverse](https://img.shields.io/badge/Tidyverse-2.0.0-1A162D?style=flat&logo=tidyverse&logoColor=white)
![ggplot2](https://img.shields.io/badge/Visualization-ggplot2_4.0.5-276DC3?style=flat&logo=r&logoColor=white)
![caret](https://img.shields.io/badge/ML-caret-013243?style=flat)
![recosystem](https://img.shields.io/badge/RecSys-recosystem_(LIBMF)-0f62fe?style=flat)
![Model](https://img.shields.io/badge/Model-Matrix--Factorization--(dim=30)-0466C8?style=flat)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens_10M-ff69b4?style=flat)
![R Markdown](https://img.shields.io/badge/Report-R_Markdown_%2F_LaTeX-008080?style=flat&logo=latex&logoColor=white)
[![R Capstone CI](https://github.com/HAMED-PAYANDA/movielens-recsys-r/actions/workflows/r-ci.yml/badge.svg)](https://github.com/HAMED-PAYANDA/movielens-recsys-r/actions/workflows/r-ci.yml)
![Final RMSE](https://img.shields.io/badge/Final_RMSE-0.799971-brightgreen?style=flat)
![Target Benchmark](https://img.shields.io/badge/Target-%3C_0.86490-success?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat)

## Overview

This project delivers an end-to-end movie recommendation system built in **R** using the **GroupLens MovieLens 10M dataset** (10,000,054 ratings across 10,677 movies and 69,878 users). Developed for the **HarvardX PH125.9x Data Science Capstone**, the pipeline enforces strict train/validation/hold-out isolation to eliminate data leakage while systematically progressing from baseline additive bias models through L2-regularized multi-feature modeling (movie, user, genre, and release-year effects) to **Parallel Matrix Factorization via Stochastic Gradient Descent (`recosystem` / LIBMF)**. Evaluated once on the strictly locked `final_holdout_test` set (999,999 unseen ratings), the final model achieves an **RMSE of `0.799971`**—surpassing the `< 0.86490` full-credit benchmark by **0.064929** points.

---

## 📸 Visual Proof & Demos

Here is a look at the RStudio modeling environment and key Exploratory Data Analysis (EDA) visualizations that guided model design:

### 1. RStudio Workspace, Model RMSE Progression & Git Deployment
*Full RStudio workspace showing `movielens_project.R`, the Global Environment with all six model RMSE scores (`rmse_m1` through `rmse_m6`), and verified deployment to GitHub.*
![RStudio Workspace & Modeling Results](demo1.png)

### 2. Distribution of Movie Ratings in `edx`
*Highlights the left-skewed rating distribution and clear preference for whole-star ratings (4.0 and 3.0 stars account for over 52% of all ratings).*
![Distribution of Movie Ratings](demo2.png)

### 3. Distribution of Ratings per Movie (Log10 Scale)
*Demonstrates wide popularity variance across 10,677 films—from obscure titles with single-digit ratings to blockbusters with tens of thousands—justifying L2 regularization.*
![Distribution of Ratings per Movie](demo3.png)

### 4. Distribution of Ratings per User (Log10 Scale)
*Illustrates heavy skew in user activity across 69,878 raters, motivating regularized user-bias terms and latent-factor modeling.*
![Distribution of Ratings per User](demo4.png)

### 5. Average Movie Rating by Release Year
*Shows the temporal survivorship trend across 1915–2008 with a LOESS curve, where classic films from 1930–1970 average noticeably higher ratings than modern releases.*
![Average Movie Rating by Release Year](demo5.png)

----

## 📊 Model Performance & Results

All six candidate models were trained and tuned strictly on the internal `train_set` / `test_set` split (`80% / 20%` of `edx`). Only the top-performing architecture was re-trained on the full `edx` dataset and evaluated once on `final_holdout_test`.

| Model | Evaluation Set | RMSE | Delta vs. Previous |
| :--- | :--- | :---: | :---: |
| **1. Global Mean Baseline** ($\mu$) | Internal `test_set` | `1.059904` | — |
| **2. Movie Effect** ($\mu + b_i$) | Internal `test_set` | `0.943743` | `-0.116161` |
| **3. Movie + User Effect** ($\mu + b_i + b_u$) | Internal `test_set` | `0.865932` | `-0.077811` |
| **4. Regularized Movie + User** ($\lambda = 5.0$) | Internal `test_set` | `0.865242` | `-0.000690` |
| **5. Reg. Movie + User + Genre + Year** ($\lambda = 4.5$, clamped) | Internal `test_set` | `0.864672` | `-0.000570` |
| **6. Matrix Factorization (`recosystem`, 3-fold CV, $k = 30$)** | Internal `test_set` | `0.803368` | `-0.061304` |
| **Final Model: Matrix Factorization (Full `edx`, `niter = 20`)** | **`final_holdout_test`** | **`0.799971`** | **Beats `0.86490` target** |

### Final Hold-Out Error Diagnostics

| Diagnostic Metric | Final Hold-Out Score |
| :--- | :---: |
| **Final Hold-Out RMSE** | **`0.799971`** |
| **Final Hold-Out MAE** | `0.620990` |
| **Predictions within ±0.5 Stars** | `49.7%` |
| **Predictions within ±1.0 Star** | `80.5%` |

---

## 🏗️ Architecture & Modeling Pipeline

The pipeline strictly separates exploratory analysis, internal cross-validation, and final hold-out verification to guarantee honest generalization metrics.

```mermaid
graph TD
    A["MovieLens 10M Dataset<br/>10,000,054 Ratings"] -->|90% Stratified Split| B["edx Development Set<br/>9,000,055 Rows"]
    A -->|10% Strictly Locked| C["final_holdout_test<br/>999,999 Rows"]
    B -->|80% / 20% Internal Split| D["train_set & test_set<br/>EDA & Feature Engineering"]
    D -->|Grid Search Regularization| E["Additive & Regularized Models<br/>Models 1-5: Best RMSE 0.864672"]
    D -->|3-Fold Cross-Validation| F["Matrix Factorization (recosystem)<br/>Model 6: dim=30, RMSE 0.803368"]
    F -->|Retrain Winning Model on Full edx| G["Final LIBMF Model<br/>costp_l2=0.05, costq_l2=0.1, niter=20"]
    G -->|Single Final Evaluation| H["Final Hold-Out RMSE: 0.799971<br/>Beats 0.86490 Benchmark"]
    C --> H

    classDef data fill:#276DC3,stroke:#333,stroke-width:2px,color:#fff;
    classDef locked fill:#A51C30,stroke:#333,stroke-width:2px,color:#fff;
    classDef model fill:#0f62fe,stroke:#333,stroke-width:2px,color:#fff;
    classDef result fill:#2ea44f,stroke:#333,stroke-width:2px,color:#fff;

    class A,B,D data;
    class C locked;
    class E,F,G model;
    class H result;
```

---

## ✨ Key Features

1. **Zero Data Leakage Discipline:** Strictly isolates `final_holdout_test` (999,999 rows) throughout all EDA, feature extraction, regularization tuning, and cross-validation, unlocking it only once for final scoring.
2. **Comprehensive Exploratory Analysis:** Quantifies rating left-skewness, whole-star vs. half-star preference, 98.79% matrix sparsity, and release-year survivorship trends across films from 1915 to 2008.
3. **Progressive Model Benchmarking:** Systematically evaluates six models—from global mean and unregularized biases to L2-regularized multi-feature additive models and latent-factor matrix factorization.
4. **Automated Regex Feature Extraction:** Cleanly parses movie `release_year` from raw title strings with zero missing values across all 9,000,055 development observations.
5. **Parallel Matrix Factorization (`LIBMF`):** Uses `recosystem` with 3-fold cross-validation (`dim = 30`, `costp_l2 = 0.05`, `costq_l2 = 0.1`, `lrate = 0.1`) to capture latent user-movie interaction patterns at scale.
6. **Domain-Bounded Predictions:** Applies `[0.5, 5.0]` clamping to prevent out-of-range extrapolations from penalizing squared error.
7. **Reproducible End-to-End Deliverables:** Includes a self-contained R script (`movielens_project.R`), R Markdown report source (`movielens_report.Rmd`), and publication-ready LaTeX-compiled PDF report (`movielens_report.pdf`).
8. **Automated CI/CD:** Integrated GitHub Actions workflow (`r-ci.yml`) verifies all capstone deliverables, syntax-checks `movielens_project.R` and `movielens_report.Rmd`, and runs core unit tests on every push.

---

## 🧰 Core Tech Stack

| Category | Technology / Tool | Version |
| :--- | :--- | :--- |
| **Language** | R | `4.6.2` |
| **Data Manipulation** | `tidyverse` (`dplyr`, `tidyr`, `stringr`, `lubridate`, `readr`) | `2.0.0` (`dplyr 1.2.1`) |
| **Data Visualization** | `ggplot2`, `scales` | `4.0.5` |
| **Data Partitioning** | `caret` | CRAN Latest |
| **Recommendation Engine** | `recosystem` (C++ LIBMF Parallel SGD) | CRAN Latest |
| **Reporting & Typesetting** | `rmarkdown`, `knitr`, `kableExtra`, LaTeX (`pdflatex`) | `kableExtra 1.4.1` |
| **IDE & Version Control** | RStudio, Git / GitHub | — |
| **DevOps & CI/CD** | GitHub Actions (`r-ci.yml`) | — |

---

## 📂 Repository Structure

```text
├── .github/
│   └── workflows/
│       └── r-ci.yml           # GitHub Actions CI/CD Pipeline
.
├── .gitignore                 # Excludes raw MovieLens archives (~265 MB), .rds caches & IDE state
├── LICENSE                    # MIT License
├── MovieLens Project.Rproj    # RStudio Project configuration file
├── README.md                  # Project documentation & results overview
├── demo1.png                  # Image Asset: RStudio Workspace & Model RMSE Progression
├── demo2.png                  # Image Asset: Distribution of Movie Ratings in edx
├── demo3.png                  # Image Asset: Distribution of Ratings per Movie (log10)
├── demo4.png                  # Image Asset: Distribution of Ratings per User (log10)
├── demo5.png                  # Image Asset: Average Movie Rating by Release Year
├── movielens_project.R        # Complete R script: download, EDA, 6 models & final hold-out RMSE
├── movielens_report.Rmd       # R Markdown source for the capstone report
└── movielens_report.pdf       # Knitted 8-page PDF capstone report with figures & tables
```

*(Note: Raw GroupLens `.dat`/`.zip` files and local `.rds` caches are intentionally excluded via `.gitignore` to stay well within GitHub repository size limits; `movielens_project.R` downloads and reconstructs them automatically on first run.)*

---

## 💻 Local Setup & Execution

Want to reproduce the analysis and regenerate the PDF report on your own machine? Follow these steps:

1. **Clone the repository**
```bash
git clone [https://github.com/HAMED-PAYANDA/movielens-recsys-r.git](https://github.com/HAMED-PAYANDA/movielens-recsys-r.git)
cd movielens-recsys-r
```

2. **Open the project in RStudio**
Double-click `MovieLens Project.Rproj` to launch RStudio with the correct working directory.

3. **Run the complete end-to-end modeling script**
All required CRAN packages (`tidyverse`, `caret`, `scales`, `recosystem`) and the MovieLens 10M dataset are installed and downloaded automatically:
```r
source("movielens_project.R")
```
*(Expect ~4–6 minutes total runtime for downloading 10M rows, 3-fold CV tuning, and final hold-out evaluation.)*

4. **Knit the PDF report (optional)**
Ensure `rmarkdown`, `knitr`, `kableExtra`, and a LaTeX distribution (MacTeX or `tinytex`) are installed, then open `movielens_report.Rmd` in RStudio and click **Knit** (or run):
```r
rmarkdown::render("movielens_report.Rmd", output_format = "pdf_document")
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Hamed Payanda**
- **GitHub:** [@HAMED-PAYANDA](https://github.com/HAMED-PAYANDA)
- Completed as MovieLens Project for the **HarvardX Data Science Professional Certificate (`PH125.9x`)**.
