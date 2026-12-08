# Comparison of predictive performance across models

## The 16 indicators

Units as recorded. "Logged" = natural log taken before cross-validation (the frozen list in
`bridge/model_specs.json`); every column is then standardized inside each training fold.

| # | Indicator | Description | Units | Logged | Role in M4 |
|---|---|---|---|---|---|
| 1 | Age | Age at biopsy | years | no | enters as itself |
| 2 | BMI | Body mass index | kg/m² | no | enters as itself |
| 3 | RBC | Red blood cell count | ×10¹²/L | no | Erythroid factor |
| 4 | HGB | Hemoglobin concentration | g/L | no | Erythroid factor |
| 5 | WBC | Total white blood cell count | ×10⁹/L | yes | enters as itself |
| 6 | PLT | Platelet count | ×10⁹/L | yes | enters as itself |
| 7 | PMN | Absolute neutrophil count | ×10⁹/L | yes | Leukocyte factor |
| 8 | LYMPH | Absolute lymphocyte count | ×10⁹/L | yes | enters as itself |
| 9 | MONOC | Absolute monocyte count | ×10⁹/L | yes | Leukocyte factor |
| 10 | tPSA | Total prostate-specific antigen | ng/mL | yes | Prostate factor |
| 11 | fPSA | Free prostate-specific antigen | ng/mL | yes | Prostate factor |
| 12 | PV | Prostate volume | mL | yes | enters as itself |
| 13 | GLU | Fasting blood glucose | mmol/L | yes | enters as itself |
| 14 | CRE | Serum creatinine | µmol/L | yes | enters as itself |
| 15 | ALT | Alanine aminotransferase | U/L | yes | Hepatic factor |
| 16 | AST | Aspartate aminotransferase | U/L | yes | Hepatic factor |

Outcome: biopsy result, 0 = benign, 1 = malignant.

## The M4 factor model

Four factors, each measured by a doublet of two indicators whose loadings are constrained equal; the other eight
indicators are not part of the factor model.

$$
\begin{aligned}
\text{RBC}  &= \lambda_E \cdot \text{Erythroid} + \varepsilon_1 \\
\text{HGB}  &= \lambda_E \cdot \text{Erythroid} + \varepsilon_2 \\[4pt]
\text{tPSA} &= \lambda_P \cdot \text{Prostate} + \varepsilon_3 \\
\text{fPSA} &= \lambda_P \cdot \text{Prostate} + \varepsilon_4 \\[4pt]
\text{ALT}  &= \lambda_H \cdot \text{Hepatic} + \varepsilon_5 \\
\text{AST}  &= \lambda_H \cdot \text{Hepatic} + \varepsilon_6 \\[4pt]
\text{PMN}   &= \lambda_L \cdot \text{Leukocyte} + \varepsilon_7 \\
\text{MONOC} &= \lambda_L \cdot \text{Leukocyte} + \varepsilon_8
\end{aligned}
$$

where

- **RBC, HGB, …, MONOC** are the eight indicators as they enter the model: the natural log of every indicator with
  training-set |skewness| above 1 (RBC and HGB stay unlogged), then standardized (mean 0, standard deviation 1).
- **Erythroid, Prostate, Hepatic, Leukocyte** are the four factors (latent variables). Each has mean 0 and variance
  fixed at 1, and the four are allowed to correlate with each other.
- **$\lambda_E, \lambda_P, \lambda_H, \lambda_L$** are the factor loadings: how much an indicator changes, in standard deviations, when its factor
  rises by one. Writing the same symbol in both lines of a doublet is the equal-loading constraint. Estimates:
  $\lambda_E = 0.9548$, $\lambda_P = 0.9304$, $\lambda_H = 0.8256$, $\lambda_L = 0.7140$.
- **$\varepsilon_1, \dots, \varepsilon_8$** are the residuals (unique parts): what is left of each indicator after its factor, that is,
  its own measurement noise and test-specific variation. They have mean 0 and are uncorrelated with the factors and
  with each other, so a factor is the only reason its two indicators correlate. Estimated residual variances:
  $\varepsilon_1$ 0.0933, $\varepsilon_2$ 0.0808, $\varepsilon_3$ 0.0966, $\varepsilon_4$ 0.1176, $\varepsilon_5$ 0.2956, $\varepsilon_6$ 0.3382, $\varepsilon_7$ 0.4797, $\varepsilon_8$ 0.4957.

Estimates from the development set (n = 475, robust maximum likelihood; `CFA_R_M3_M4`, refitted in
`SemPath_M4.ipynb`). These are unstandardized values; the standardized loadings in the path diagram differ slightly
within a doublet (e.g. RBC 0.9524, HGB 0.9584) because each indicator's variance is estimated separately.

| Factor | Indicators | Equal loadings |
|---|---|---|
| Erythroid | RBC, HGB | yes |
| Prostate | tPSA, fPSA | yes |
| Hepatic | ALT, AST | yes |
| Leukocyte | PMN, MONOC | yes |

## The PCA-all model

Principal component analysis of the correlation matrix of all 16 standardized indicators (development set,
n = 475; `PCA_all.ipynb`). k = 6 components by parallel analysis, keeping 69.6% of the variance. Unlike the factor model,
every component is a weighted sum of all 16 indicators, so a component does not stand for one doublet. Signs: each
component's largest absolute loading is positive. Loadings are correlations between indicator and component.

| Component | Eigenvalue | Variance (%) | Three largest loadings |
|---|---|---|---|
| PC1 | 2.79 | 17.4 | RBC (+0.82), HGB (+0.81), tPSA (−0.56) |
| PC2 | 2.66 | 16.6 | WBC (+0.90), PMN (+0.87), MONOC (+0.70) |
| PC3 | 1.79 | 11.2 | AST (+0.71), ALT (+0.65), fPSA (+0.57) |
| PC4 | 1.48 | 9.2 | AST (+0.48), ALT (+0.46), PV (−0.42) |
| PC5 | 1.27 | 8.0 | PLT (+0.60), GLU (−0.48), LYMPH (+0.40) |
| PC6 | 1.16 | 7.2 | CRE (+0.61), GLU (−0.45), LYMPH (+0.40) |

Variance of each indicator kept by the six components: lowest PV (0.33), Age (0.41) and BMI (0.50); highest WBC
(0.93), fPSA (0.93) and tPSA (0.91).

**Suitability for compression.** In this data set (biopsy-referred men from the pooled cohorts), the
indicators were not suitable for compression by PCA. Outside four strongly correlated pairs (WBC–PMN 0.92, RBC–HGB
0.91, tPSA–fPSA 0.89, ALT–AST 0.68; not all are M4 doublets, whose Leukocyte pair is PMN–MONOC, r = 0.51), most
indicators were nearly uncorrelated (|r| < 0.1 for 59% of pairs; KMO = 0.475). Six components therefore kept only
69.6% of the variance and discarded much of the unique information in single indicators, including two-thirds of
PV's variance. This is a property of the data, not of PCA, which runs and decomposes the matrix correctly; a larger
sample from the same population would narrow the correlations' confidence intervals (about ±0.09 near 0 at
n = 475) rather than strengthen them, but another population (other hospitals, a screening population, Filipino
patients) could have a different correlation structure. Whether this holds in other populations was not tested.

### Variance inflation factors (VIF)

VIF of each indicator given the other 15, on the training set of `EDA_Python.ipynb` (section 5.8; `data/train.csv`,
complete cases, n = 475; the 12 log features logged), the data the factor model was specified on:
$\text{VIF}_j = 1 / (1 - R^2_j)$, the diagonal of the inverse correlation matrix. Cut-offs from the literature: above
5 "should be investigated", above 10 "never acceptable", 1 to 3.3 "safely acceptable" (Gaskin et al., 2025, p. 10);
"above 5 or 10 is typically regarded as high" (Kyriazos & Poga, 2023, p. 6). The last two columns give each
indicator's strongest pairwise correlation.

| Indicator | VIF | VIF > 5 | VIF > 10 | Strongest pairwise $\lvert r \rvert$ | With |
|---|---|---|---|---|---|
| WBC | 41.82 | yes | yes | 0.92 | PMN |
| PMN | 33.85 | yes | yes | 0.92 | WBC |
| HGB | 6.57 | yes | | 0.91 | RBC |
| RBC | 6.55 | yes | | 0.91 | HGB |
| fPSA | 5.84 | yes | | 0.89 | tPSA |
| LYMPH | 5.68 | yes | | 0.32 | WBC |
| tPSA | 5.52 | yes | | 0.89 | fPSA |
| ALT | 2.37 | | | 0.68 | AST |
| AST | 2.19 | | | 0.68 | ALT |
| MONOC | 1.91 | | | 0.59 | WBC |
| Age | 1.29 | | | 0.28 | HGB |
| PLT | 1.27 | | | 0.31 | WBC |
| PV | 1.21 | | | 0.25 | fPSA |
| BMI | 1.17 | | | 0.21 | HGB |
| GLU | 1.13 | | | 0.20 | PMN |
| CRE | 1.12 | | | 0.12 | RBC |

Seven indicators exceed 5 (the same seven exceed 3.3); two exceed 10. These seven are the PCA_vif indicators
(VIF > 5, decided 2026-12-05). LYMPH's VIF comes from the near-linear dependence WBC ≈ PMN + LYMPH + MONOC, not
from a strong pair (its largest $\lvert r \rvert$ is 0.32).

## The PCA-vif model

Principal component analysis of the correlation matrix of the 7 indicators with VIF > 5 (WBC, PMN, HGB, RBC, fPSA,
LYMPH, tPSA; development set, n = 475; `PCA_vif.ipynb`); the other 9 indicators enter raw. k = 3 components by
parallel analysis (Kaiser also 3; MAP 0), keeping 83.9% of the variance of the 7. Signs:
each component's largest absolute loading is positive. Loadings are correlations between indicator and component.

| Component | Eigenvalue | Variance of the 7 (%) | Three largest loadings |
|---|---|---|---|
| PC1 | 2.49 | 35.6 | RBC (+0.81), HGB (+0.80), tPSA (−0.69) |
| PC2 | 2.03 | 29.1 | WBC (+0.90), PMN (+0.88), fPSA (+0.46) |
| PC3 | 1.34 | 19.2 | fPSA (+0.56), tPSA (+0.53), HGB (+0.52) |

Variance of each indicator kept by the 3 components: lowest LYMPH (0.22); the
others 0.92 to 0.99. KMO of the 7 = 0.423: they are three near-duplicate
pairs (WBC–PMN, HGB–RBC, tPSA–fPSA) that are almost uncorrelated with each other, plus LYMPH, which is nearly
determined by WBC and PMN. The components mix the pairs rather than following them. LYMPH is kept because the VIF
rule, stated in advance, selects it (agreed 2026-12-05).

## Feature sets

| Feature set | Columns | Count |
|---|---|---|
| Raw | the 16 indicators | 16 |
| FA M4 | 4 Factor scores (CFA of M4) + the 8 indicators outside the factor model | 12 |
| FMM M4 | 4 Factor scores + 1 Latent-class posterior probability ($p_{\text{class2}}$, K = 2; class 2 = the narrow class) + the same 8 indicators | 13 |
| PCA all | scores of the first 6 principal components of all 16 standardized indicators (`PCA_all.ipynb`: k = 6 by parallel analysis, 69.6% of the variance) | 6 |
| PCA vif | scores of the first 3 principal components of the 7 indicators with VIF > 5 (`PCA_vif.ipynb`: k = 3 by parallel analysis, 83.9% of their variance) + the other 9 indicators raw | 12 |

The CFA, FMM and PCA are refitted in every outer training fold (Factor scores and posteriors for the held-out fold come
from that fit); only the classifier is tuned inside the fold.

Elastic net, random forest, XGBoost, K-nearest neighbors (KNN) and Gaussian process classification (GPC), each
untuned and tuned, on the five feature sets:
raw (16 indicators), FA M4 (Factor scores), FMM M4 (Factor scores and the Latent-class posterior probability),
PCA all (6 principal components of all 16 indicators) and PCA vif (3 principal components of the 7 indicators with
VIF > 5, plus the other 9 indicators raw).

Same patients and splits for every model (seeds: split 0, outer folds 42, inner CV 67, test CIs 69, FMM 2026):
475 development patients, 15 outer folds (5 folds × 3 repeats), test set n = 118 (51 malignant). Both thresholds
come from inner-CV predictions: the Youden threshold (sensitivity, specificity, MCC) and the 95%-sensitivity
threshold. Brier = mean squared error of the predicted probability (lower is better).
The elastic-net notebooks also fit an untuned ridge and an unpenalized model; they are not shown here.

Generated from `results/cv_*_seeds.csv`, `results/test_*_seeds*.csv` and their prediction files (raw random forest:
`*_randomforest_oob_seeds*`).

## 1. Cross-validation (15 outer test folds, mean ± SD)

| Model | Tuning | Feature set | AUC | Sensitivity | Specificity | MCC | Brier | Specificity at 95% sensitivity |
|---|---|---|---|---|---|---|---|---|
| Elastic net | untuned | Raw (16 indicators) | 0.782 ± 0.033 | 0.640 ± 0.084 | 0.807 ± 0.060 | 0.457 ± 0.082 | 0.181 ± 0.013 | 0.180 ± 0.069 |
| Elastic net | untuned | FA M4 | 0.779 ± 0.030 | 0.604 ± 0.095 | 0.829 ± 0.095 | 0.455 ± 0.081 | 0.182 ± 0.012 | 0.198 ± 0.069 |
| Elastic net | untuned | FMM M4 | 0.776 ± 0.030 | 0.593 ± 0.103 | 0.812 ± 0.068 | 0.422 ± 0.072 | 0.183 ± 0.012 | 0.144 ± 0.041 |
| Elastic net | untuned | PCA all (6 components) | 0.688 ± 0.041 | 0.433 ± 0.082 | 0.850 ± 0.072 | 0.321 ± 0.091 | 0.212 ± 0.013 | 0.140 ± 0.039 |
| Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.777 ± 0.029 | 0.612 ± 0.087 | 0.823 ± 0.077 | 0.452 ± 0.093 | 0.184 ± 0.012 | 0.175 ± 0.076 |
| Elastic net | tuned | Raw (16 indicators) | 0.782 ± 0.031 | 0.655 ± 0.075 | 0.791 ± 0.049 | 0.452 ± 0.066 | 0.181 ± 0.012 | 0.181 ± 0.060 |
| Elastic net | tuned | FA M4 | 0.777 ± 0.030 | 0.612 ± 0.083 | 0.809 ± 0.079 | 0.437 ± 0.082 | 0.183 ± 0.012 | 0.209 ± 0.070 |
| Elastic net | tuned | FMM M4 | 0.777 ± 0.029 | 0.642 ± 0.092 | 0.796 ± 0.055 | 0.446 ± 0.083 | 0.183 ± 0.011 | 0.176 ± 0.052 |
| Elastic net | tuned | PCA all (6 components) | 0.675 ± 0.049 | 0.485 ± 0.132 | 0.775 ± 0.162 | 0.286 ± 0.113 | 0.222 ± 0.015 | 0.142 ± 0.065 |
| Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.773 ± 0.034 | 0.630 ± 0.085 | 0.802 ± 0.060 | 0.442 ± 0.093 | 0.186 ± 0.016 | 0.194 ± 0.080 |
| Random forest | untuned | Raw (16 indicators) | 0.808 ± 0.046 | 0.603 ± 0.084 | 0.876 ± 0.063 | 0.508 ± 0.094 | 0.171 ± 0.016 | 0.230 ± 0.043 |
| Random forest | untuned | FA M4 | 0.794 ± 0.047 | 0.603 ± 0.106 | 0.836 ± 0.065 | 0.459 ± 0.089 | 0.179 ± 0.015 | 0.234 ± 0.044 |
| Random forest | untuned | FMM M4 | 0.798 ± 0.053 | 0.599 ± 0.120 | 0.849 ± 0.065 | 0.471 ± 0.097 | 0.176 ± 0.017 | 0.219 ± 0.059 |
| Random forest | untuned | PCA all (6 components) | 0.716 ± 0.045 | 0.540 ± 0.094 | 0.784 ± 0.075 | 0.339 ± 0.083 | 0.207 ± 0.015 | 0.123 ± 0.062 |
| Random forest | untuned | PCA vif (3 components + 9 raw) | 0.806 ± 0.045 | 0.617 ± 0.082 | 0.845 ± 0.053 | 0.482 ± 0.072 | 0.178 ± 0.015 | 0.237 ± 0.052 |
| Random forest | tuned | Raw (16 indicators) | 0.806 ± 0.048 | 0.608 ± 0.093 | 0.865 ± 0.067 | 0.499 ± 0.093 | 0.172 ± 0.016 | 0.229 ± 0.044 |
| Random forest | tuned | FA M4 | 0.794 ± 0.048 | 0.621 ± 0.091 | 0.828 ± 0.063 | 0.465 ± 0.083 | 0.178 ± 0.014 | 0.241 ± 0.058 |
| Random forest | tuned | FMM M4 | 0.797 ± 0.050 | 0.614 ± 0.124 | 0.842 ± 0.059 | 0.477 ± 0.091 | 0.175 ± 0.017 | 0.220 ± 0.064 |
| Random forest | tuned | PCA all (6 components) | 0.711 ± 0.044 | 0.520 ± 0.104 | 0.795 ± 0.103 | 0.337 ± 0.074 | 0.209 ± 0.014 | 0.133 ± 0.061 |
| Random forest | tuned | PCA vif (3 components + 9 raw) | 0.806 ± 0.046 | 0.627 ± 0.071 | 0.838 ± 0.050 | 0.481 ± 0.087 | 0.177 ± 0.015 | 0.247 ± 0.059 |
| XGBoost | untuned | Raw (16 indicators) | 0.787 ± 0.039 | 0.593 ± 0.092 | 0.863 ± 0.067 | 0.484 ± 0.098 | 0.201 ± 0.030 | 0.214 ± 0.073 |
| XGBoost | untuned | FA M4 | 0.778 ± 0.046 | 0.568 ± 0.081 | 0.856 ± 0.084 | 0.455 ± 0.099 | 0.208 ± 0.030 | 0.182 ± 0.061 |
| XGBoost | untuned | FMM M4 | 0.784 ± 0.041 | 0.596 ± 0.093 | 0.836 ± 0.078 | 0.455 ± 0.088 | 0.203 ± 0.029 | 0.165 ± 0.050 |
| XGBoost | untuned | PCA all (6 components) | 0.675 ± 0.048 | 0.520 ± 0.130 | 0.729 ± 0.133 | 0.265 ± 0.083 | 0.267 ± 0.032 | 0.100 ± 0.038 |
| XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.797 ± 0.042 | 0.617 ± 0.097 | 0.813 ± 0.094 | 0.449 ± 0.083 | 0.196 ± 0.030 | 0.232 ± 0.047 |
| XGBoost | tuned | Raw (16 indicators) | 0.791 ± 0.042 | 0.603 ± 0.082 | 0.837 ± 0.076 | 0.463 ± 0.065 | 0.179 ± 0.020 | 0.214 ± 0.067 |
| XGBoost | tuned | FA M4 | 0.764 ± 0.048 | 0.612 ± 0.106 | 0.794 ± 0.072 | 0.421 ± 0.070 | 0.194 ± 0.023 | 0.224 ± 0.057 |
| XGBoost | tuned | FMM M4 | 0.781 ± 0.048 | 0.609 ± 0.104 | 0.812 ± 0.067 | 0.435 ± 0.110 | 0.186 ± 0.023 | 0.186 ± 0.047 |
| XGBoost | tuned | PCA all (6 components) | 0.676 ± 0.055 | 0.520 ± 0.113 | 0.710 ± 0.111 | 0.240 ± 0.081 | 0.233 ± 0.033 | 0.133 ± 0.052 |
| XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.785 ± 0.045 | 0.657 ± 0.070 | 0.786 ± 0.067 | 0.449 ± 0.101 | 0.185 ± 0.021 | 0.219 ± 0.060 |
| KNN | untuned | Raw (16 indicators) | 0.713 ± 0.045 | 0.528 ± 0.098 | 0.786 ± 0.103 | 0.333 ± 0.086 | 0.213 ± 0.021 | 0.084 ± 0.098 |
| KNN | untuned | FA M4 | 0.692 ± 0.044 | 0.553 ± 0.141 | 0.723 ± 0.154 | 0.290 ± 0.112 | 0.223 ± 0.019 | 0.044 ± 0.077 |
| KNN | untuned | FMM M4 | 0.709 ± 0.046 | 0.498 ± 0.098 | 0.822 ± 0.085 | 0.348 ± 0.096 | 0.215 ± 0.019 | 0.041 ± 0.085 |
| KNN | untuned | PCA all (6 components) | 0.672 ± 0.054 | 0.496 ± 0.165 | 0.717 ± 0.188 | 0.235 ± 0.109 | 0.232 ± 0.025 | 0.023 ± 0.053 |
| KNN | untuned | PCA vif (3 components + 9 raw) | 0.711 ± 0.053 | 0.565 ± 0.153 | 0.728 ± 0.140 | 0.307 ± 0.122 | 0.214 ± 0.021 | 0.125 ± 0.069 |
| KNN | tuned | Raw (16 indicators) | 0.774 ± 0.043 | 0.614 ± 0.077 | 0.833 ± 0.046 | 0.463 ± 0.080 | 0.196 ± 0.011 | 0.204 ± 0.084 |
| KNN | tuned | FA M4 | 0.757 ± 0.040 | 0.575 ± 0.078 | 0.804 ± 0.072 | 0.394 ± 0.104 | 0.209 ± 0.006 | 0.176 ± 0.055 |
| KNN | tuned | FMM M4 | 0.764 ± 0.047 | 0.565 ± 0.097 | 0.811 ± 0.085 | 0.395 ± 0.089 | 0.193 ± 0.017 | 0.172 ± 0.092 |
| KNN | tuned | PCA all (6 components) | 0.706 ± 0.040 | 0.529 ± 0.072 | 0.792 ± 0.095 | 0.341 ± 0.089 | 0.218 ± 0.018 | 0.143 ± 0.092 |
| KNN | tuned | PCA vif (3 components + 9 raw) | 0.782 ± 0.036 | 0.650 ± 0.082 | 0.794 ± 0.049 | 0.452 ± 0.075 | 0.205 ± 0.012 | 0.213 ± 0.067 |
| GPC | untuned | Raw (16 indicators) | 0.762 ± 0.049 | 0.588 ± 0.073 | 0.781 ± 0.077 | 0.380 ± 0.105 | 0.237 ± 0.003 | 0.255 ± 0.058 |
| GPC | untuned | FA M4 | 0.767 ± 0.048 | 0.577 ± 0.084 | 0.822 ± 0.066 | 0.417 ± 0.100 | 0.230 ± 0.004 | 0.243 ± 0.066 |
| GPC | untuned | FMM M4 | 0.764 ± 0.051 | 0.575 ± 0.082 | 0.839 ± 0.048 | 0.434 ± 0.100 | 0.230 ± 0.004 | 0.242 ± 0.070 |
| GPC | untuned | PCA all (6 components) | 0.692 ± 0.043 | 0.522 ± 0.100 | 0.754 ± 0.104 | 0.291 ± 0.105 | 0.221 ± 0.009 | 0.117 ± 0.043 |
| GPC | untuned | PCA vif (3 components + 9 raw) | 0.756 ± 0.049 | 0.570 ± 0.087 | 0.799 ± 0.067 | 0.384 ± 0.101 | 0.231 ± 0.004 | 0.247 ± 0.069 |
| GPC | tuned | Raw (16 indicators) | 0.787 ± 0.032 | 0.606 ± 0.082 | 0.808 ± 0.052 | 0.427 ± 0.071 | 0.179 ± 0.014 | 0.165 ± 0.079 |
| GPC | tuned | FA M4 | 0.776 ± 0.028 | 0.614 ± 0.082 | 0.796 ± 0.079 | 0.423 ± 0.084 | 0.183 ± 0.012 | 0.153 ± 0.071 |
| GPC | tuned | FMM M4 | 0.774 ± 0.031 | 0.605 ± 0.052 | 0.816 ± 0.076 | 0.436 ± 0.084 | 0.184 ± 0.013 | 0.160 ± 0.082 |
| GPC | tuned | PCA all (6 components) | 0.673 ± 0.043 | 0.476 ± 0.117 | 0.786 ± 0.093 | 0.282 ± 0.097 | 0.221 ± 0.011 | 0.114 ± 0.049 |
| GPC | tuned | PCA vif (3 components + 9 raw) | 0.787 ± 0.030 | 0.604 ± 0.084 | 0.808 ± 0.078 | 0.427 ± 0.077 | 0.181 ± 0.015 | 0.212 ± 0.058 |

## 2. Each feature set minus raw features (same model, paired over the same 15 folds)

| Model | Tuning | Feature set | AUC difference (feature set − raw) | Range | Folds feature set higher |
|---|---|---|---|---|---|
| Elastic net | untuned | FA M4 | −0.003 ± 0.014 | −0.021 to +0.025 | 6 of 15 |
| Elastic net | untuned | FMM M4 | −0.006 ± 0.015 | −0.028 to +0.037 | 4 of 15 |
| Elastic net | untuned | PCA all (6 components) | −0.094 ± 0.047 | −0.192 to +0.005 | 1 of 15 |
| Elastic net | untuned | PCA vif (3 components + 9 raw) | −0.005 ± 0.015 | −0.025 to +0.023 | 5 of 15 |
| Elastic net | tuned | FA M4 | −0.005 ± 0.011 | −0.023 to +0.021 | 5 of 15 |
| Elastic net | tuned | FMM M4 | −0.006 ± 0.013 | −0.028 to +0.017 | 6 of 15 |
| Elastic net | tuned | PCA all (6 components) | −0.107 ± 0.045 | −0.165 to −0.003 | 0 of 15 |
| Elastic net | tuned | PCA vif (3 components + 9 raw) | −0.009 ± 0.016 | −0.051 to +0.015 | 4 of 15 |
| Random forest | untuned | FA M4 | −0.014 ± 0.014 | −0.032 to +0.015 | 3 of 15 |
| Random forest | untuned | FMM M4 | −0.011 ± 0.022 | −0.060 to +0.031 | 5 of 15 |
| Random forest | untuned | PCA all (6 components) | −0.092 ± 0.036 | −0.186 to −0.040 | 0 of 15 |
| Random forest | untuned | PCA vif (3 components + 9 raw) | −0.003 ± 0.025 | −0.048 to +0.036 | 9 of 15 |
| Random forest | tuned | FA M4 | −0.011 ± 0.017 | −0.037 to +0.021 | 4 of 15 |
| Random forest | tuned | FMM M4 | −0.009 ± 0.023 | −0.060 to +0.031 | 6 of 15 |
| Random forest | tuned | PCA all (6 components) | −0.094 ± 0.042 | −0.214 to −0.040 | 0 of 15 |
| Random forest | tuned | PCA vif (3 components + 9 raw) | +0.000 ± 0.027 | −0.048 to +0.044 | 9 of 15 |
| XGBoost | untuned | FA M4 | −0.009 ± 0.025 | −0.041 to +0.043 | 6 of 15 |
| XGBoost | untuned | FMM M4 | −0.003 ± 0.022 | −0.051 to +0.028 | 8 of 15 |
| XGBoost | untuned | PCA all (6 components) | −0.112 ± 0.043 | −0.195 to −0.049 | 0 of 15 |
| XGBoost | untuned | PCA vif (3 components + 9 raw) | +0.010 ± 0.029 | −0.044 to +0.062 | 10 of 15 |
| XGBoost | tuned | FA M4 | −0.027 ± 0.038 | −0.100 to +0.023 | 6 of 15 |
| XGBoost | tuned | FMM M4 | −0.010 ± 0.025 | −0.051 to +0.029 | 6 of 15 |
| XGBoost | tuned | PCA all (6 components) | −0.115 ± 0.061 | −0.239 to −0.045 | 0 of 15 |
| XGBoost | tuned | PCA vif (3 components + 9 raw) | −0.006 ± 0.027 | −0.070 to +0.038 | 7 of 15 |
| KNN | untuned | FA M4 | −0.022 ± 0.048 | −0.096 to +0.068 | 5 of 15 |
| KNN | untuned | FMM M4 | −0.005 ± 0.042 | −0.068 to +0.105 | 5 of 15 |
| KNN | untuned | PCA all (6 components) | −0.041 ± 0.040 | −0.101 to +0.037 | 2 of 15 |
| KNN | untuned | PCA vif (3 components + 9 raw) | −0.002 ± 0.033 | −0.057 to +0.050 | 9 of 15 |
| KNN | tuned | FA M4 | −0.017 ± 0.031 | −0.079 to +0.033 | 4 of 15 |
| KNN | tuned | FMM M4 | −0.010 ± 0.043 | −0.083 to +0.057 | 6 of 15 |
| KNN | tuned | PCA all (6 components) | −0.069 ± 0.032 | −0.104 to −0.021 | 0 of 15 |
| KNN | tuned | PCA vif (3 components + 9 raw) | +0.008 ± 0.033 | −0.040 to +0.089 | 8 of 15 |
| GPC | untuned | FA M4 | +0.006 ± 0.021 | −0.037 to +0.035 | 9 of 15 |
| GPC | untuned | FMM M4 | +0.003 ± 0.019 | −0.046 to +0.033 | 8 of 15 |
| GPC | untuned | PCA all (6 components) | −0.070 ± 0.040 | −0.145 to −0.012 | 0 of 15 |
| GPC | untuned | PCA vif (3 components + 9 raw) | −0.005 ± 0.019 | −0.042 to +0.030 | 6 of 15 |
| GPC | tuned | FA M4 | −0.011 ± 0.015 | −0.037 to +0.008 | 5 of 15 |
| GPC | tuned | FMM M4 | −0.012 ± 0.017 | −0.047 to +0.006 | 4 of 15 |
| GPC | tuned | PCA all (6 components) | −0.113 ± 0.042 | −0.190 to −0.029 | 0 of 15 |
| GPC | tuned | PCA vif (3 components + 9 raw) | +0.001 ± 0.020 | −0.030 to +0.037 | 9 of 15 |

## 2b. FA M4 and FMM M4 minus PCA all (same model, paired over the same 15 folds)

The thesis question: do the factor-model features do at least as well as PCA? Descriptive here; the tests are in
section 6.

| Model | Tuning | Feature set | AUC difference (factor model − PCA all) | Range | Folds factor model higher |
|---|---|---|---|---|---|
| Elastic net | untuned | FA M4 | +0.091 ± 0.041 | +0.004 to +0.175 | 15 of 15 |
| Elastic net | untuned | FMM M4 | +0.088 ± 0.044 | −0.001 to +0.172 | 14 of 15 |
| Elastic net | tuned | FA M4 | +0.102 ± 0.046 | +0.005 to +0.186 | 15 of 15 |
| Elastic net | tuned | FMM M4 | +0.102 ± 0.048 | −0.003 to +0.174 | 14 of 15 |
| Random forest | untuned | FA M4 | +0.079 ± 0.045 | +0.014 to +0.183 | 15 of 15 |
| Random forest | untuned | FMM M4 | +0.082 ± 0.053 | +0.009 to +0.195 | 15 of 15 |
| Random forest | tuned | FA M4 | +0.083 ± 0.050 | +0.014 to +0.211 | 15 of 15 |
| Random forest | tuned | FMM M4 | +0.086 ± 0.054 | +0.009 to +0.220 | 15 of 15 |
| XGBoost | untuned | FA M4 | +0.104 ± 0.053 | +0.020 to +0.204 | 15 of 15 |
| XGBoost | untuned | FMM M4 | +0.109 ± 0.053 | +0.043 to +0.222 | 15 of 15 |
| XGBoost | tuned | FA M4 | +0.088 ± 0.071 | −0.016 to +0.242 | 13 of 15 |
| XGBoost | tuned | FMM M4 | +0.105 ± 0.067 | +0.007 to +0.251 | 15 of 15 |
| KNN | untuned | FA M4 | +0.019 ± 0.040 | −0.049 to +0.083 | 10 of 15 |
| KNN | untuned | FMM M4 | +0.036 ± 0.030 | −0.018 to +0.082 | 14 of 15 |
| KNN | tuned | FA M4 | +0.051 ± 0.044 | −0.055 to +0.130 | 14 of 15 |
| KNN | tuned | FMM M4 | +0.058 ± 0.048 | −0.058 to +0.128 | 14 of 15 |
| GPC | untuned | FA M4 | +0.075 ± 0.040 | +0.027 to +0.139 | 15 of 15 |
| GPC | untuned | FMM M4 | +0.072 ± 0.041 | +0.016 to +0.152 | 15 of 15 |
| GPC | tuned | FA M4 | +0.102 ± 0.039 | +0.033 to +0.163 | 15 of 15 |
| GPC | tuned | FMM M4 | +0.101 ± 0.039 | +0.031 to +0.156 | 15 of 15 |

## 2c. FA M4, FMM M4 and PCA all minus PCA vif (same model, paired over the same 15 folds)

The same question against PCA as a practitioner would use it against multicollinearity (only the indicators with
VIF > 5 compressed). Descriptive here; the tests are in section 6.

| Model | Tuning | Feature set | AUC difference (feature set − PCA vif) | Range | Folds feature set higher |
|---|---|---|---|---|---|
| Elastic net | untuned | FA M4 | +0.002 ± 0.004 | −0.008 to +0.008 | 10 of 15 |
| Elastic net | untuned | FMM M4 | −0.001 ± 0.012 | −0.023 to +0.016 | 7 of 15 |
| Elastic net | untuned | PCA all (6 components) | −0.089 ± 0.041 | −0.172 to −0.010 | 0 of 15 |
| Elastic net | tuned | FA M4 | +0.004 ± 0.014 | −0.012 to +0.048 | 10 of 15 |
| Elastic net | tuned | FMM M4 | +0.004 ± 0.020 | −0.017 to +0.062 | 6 of 15 |
| Elastic net | tuned | PCA all (6 components) | −0.098 ± 0.045 | −0.180 to −0.014 | 0 of 15 |
| Random forest | untuned | FA M4 | −0.011 ± 0.025 | −0.047 to +0.026 | 7 of 15 |
| Random forest | untuned | FMM M4 | −0.008 ± 0.034 | −0.079 to +0.043 | 7 of 15 |
| Random forest | untuned | PCA all (6 components) | −0.090 ± 0.040 | −0.176 to −0.035 | 0 of 15 |
| Random forest | tuned | FA M4 | −0.011 ± 0.027 | −0.051 to +0.026 | 7 of 15 |
| Random forest | tuned | FMM M4 | −0.009 ± 0.032 | −0.079 to +0.032 | 7 of 15 |
| Random forest | tuned | PCA all (6 components) | −0.094 ± 0.045 | −0.204 to −0.037 | 0 of 15 |
| XGBoost | untuned | FA M4 | −0.019 ± 0.034 | −0.080 to +0.035 | 6 of 15 |
| XGBoost | untuned | FMM M4 | −0.013 ± 0.028 | −0.054 to +0.045 | 4 of 15 |
| XGBoost | untuned | PCA all (6 components) | −0.122 ± 0.044 | −0.191 to −0.061 | 0 of 15 |
| XGBoost | tuned | FA M4 | −0.021 ± 0.037 | −0.094 to +0.020 | 5 of 15 |
| XGBoost | tuned | FMM M4 | −0.004 ± 0.031 | −0.068 to +0.046 | 9 of 15 |
| XGBoost | tuned | PCA all (6 components) | −0.109 ± 0.065 | −0.246 to −0.019 | 0 of 15 |
| KNN | untuned | FA M4 | −0.019 ± 0.034 | −0.064 to +0.057 | 3 of 15 |
| KNN | untuned | FMM M4 | −0.002 ± 0.030 | −0.049 to +0.057 | 7 of 15 |
| KNN | untuned | PCA all (6 components) | −0.039 ± 0.029 | −0.106 to −0.004 | 0 of 15 |
| KNN | tuned | FA M4 | −0.025 ± 0.041 | −0.116 to +0.046 | 4 of 15 |
| KNN | tuned | FMM M4 | −0.018 ± 0.042 | −0.119 to +0.046 | 4 of 15 |
| KNN | tuned | PCA all (6 components) | −0.076 ± 0.030 | −0.140 to −0.028 | 0 of 15 |
| GPC | untuned | FA M4 | +0.011 ± 0.014 | −0.017 to +0.028 | 11 of 15 |
| GPC | untuned | FMM M4 | +0.008 ± 0.013 | −0.019 to +0.025 | 11 of 15 |
| GPC | untuned | PCA all (6 components) | −0.064 ± 0.038 | −0.127 to −0.003 | 0 of 15 |
| GPC | tuned | FA M4 | −0.011 ± 0.020 | −0.055 to +0.019 | 5 of 15 |
| GPC | tuned | FMM M4 | −0.013 ± 0.021 | −0.061 to +0.017 | 5 of 15 |
| GPC | tuned | PCA all (6 components) | −0.114 ± 0.053 | −0.217 to −0.014 | 0 of 15 |

## 3. Test set (n = 118; 95% bootstrap CIs, seed 69)

| Model | Tuning | Feature set | AUC [95% CI] | Sensitivity | Specificity | MCC [95% CI] | Brier | Specificity at 95% sensitivity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Elastic net | untuned | Raw (16 indicators) | 0.791 [0.702, 0.862] | 0.627 | 0.791 | 0.425 [0.260, 0.584] | 0.179 | 0.194 [0.104, 0.284] |
| Elastic net | untuned | FA M4 | 0.773 [0.678, 0.850] | 0.627 | 0.866 | 0.513 [0.352, 0.657] | 0.181 | 0.209 [0.104, 0.313] |
| Elastic net | untuned | FMM M4 | 0.759 [0.660, 0.836] | 0.549 | 0.866 | 0.443 [0.277, 0.587] | 0.185 | 0.179 [0.090, 0.269] |
| Elastic net | untuned | PCA all (6 components) | 0.678 [0.573, 0.767] | 0.490 | 0.776 | 0.279 [0.114, 0.447] | 0.210 | 0.090 [0.030, 0.164] |
| Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.774 [0.679, 0.853] | 0.608 | 0.866 | 0.496 [0.332, 0.638] | 0.180 | 0.179 [0.090, 0.269] |
| Elastic net | tuned | Raw (16 indicators) | 0.798 [0.712, 0.867] | 0.667 | 0.746 | 0.413 [0.244, 0.583] | 0.175 | 0.194 [0.104, 0.284] |
| Elastic net | tuned | FA M4 | 0.779 [0.687, 0.854] | 0.667 | 0.776 | 0.445 [0.277, 0.604] | 0.178 | 0.239 [0.134, 0.343] |
| Elastic net | tuned | FMM M4 | 0.765 [0.669, 0.841] | 0.647 | 0.761 | 0.410 [0.240, 0.567] | 0.182 | 0.179 [0.090, 0.269] |
| Elastic net | tuned | PCA all (6 components) | 0.676 [0.571, 0.768] | 0.510 | 0.761 | 0.280 [0.125, 0.459] | 0.212 | 0.104 [0.045, 0.179] |
| Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.774 [0.680, 0.853] | 0.569 | 0.866 | 0.460 [0.295, 0.604] | 0.181 | 0.179 [0.090, 0.269] |
| Random forest | untuned | Raw (16 indicators) | 0.822 [0.743, 0.891] | 0.608 | 0.821 | 0.441 [0.276, 0.601] | 0.162 | 0.269 [0.179, 0.373] |
| Random forest | untuned | FA M4 | 0.846 [0.774, 0.910] | 0.647 | 0.896 | 0.568 [0.423, 0.707] | 0.158 | 0.343 [0.224, 0.463] |
| Random forest | untuned | FMM M4 | 0.820 [0.740, 0.891] | 0.588 | 0.866 | 0.478 [0.314, 0.632] | 0.165 | 0.313 [0.209, 0.433] |
| Random forest | untuned | PCA all (6 components) | 0.750 [0.648, 0.835] | 0.627 | 0.746 | 0.376 [0.194, 0.549] | 0.195 | 0.224 [0.134, 0.328] |
| Random forest | untuned | PCA vif (3 components + 9 raw) | 0.808 [0.720, 0.887] | 0.588 | 0.896 | 0.517 [0.369, 0.664] | 0.171 | 0.254 [0.149, 0.358] |
| Random forest | tuned | Raw (16 indicators) | 0.844 [0.765, 0.909] | 0.588 | 0.866 | 0.478 [0.314, 0.637] | 0.155 | 0.299 [0.194, 0.403] |
| Random forest | tuned | FA M4 | 0.846 [0.774, 0.910] | 0.647 | 0.896 | 0.568 [0.423, 0.707] | 0.158 | 0.343 [0.224, 0.463] |
| Random forest | tuned | FMM M4 | 0.821 [0.744, 0.894] | 0.647 | 0.821 | 0.477 [0.314, 0.623] | 0.164 | 0.313 [0.209, 0.418] |
| Random forest | tuned | PCA all (6 components) | 0.750 [0.648, 0.835] | 0.627 | 0.746 | 0.376 [0.194, 0.549] | 0.195 | 0.224 [0.134, 0.328] |
| Random forest | tuned | PCA vif (3 components + 9 raw) | 0.810 [0.723, 0.887] | 0.588 | 0.881 | 0.497 [0.333, 0.648] | 0.170 | 0.328 [0.224, 0.433] |
| XGBoost | untuned | Raw (16 indicators) | 0.835 [0.754, 0.909] | 0.608 | 0.881 | 0.514 [0.353, 0.664] | 0.173 | 0.224 [0.134, 0.328] |
| XGBoost | untuned | FA M4 | 0.832 [0.754, 0.903] | 0.608 | 0.866 | 0.496 [0.332, 0.648] | 0.192 | 0.134 [0.060, 0.224] |
| XGBoost | untuned | FMM M4 | 0.843 [0.770, 0.910] | 0.549 | 0.910 | 0.503 [0.335, 0.660] | 0.177 | 0.194 [0.104, 0.284] |
| XGBoost | untuned | PCA all (6 components) | 0.735 [0.631, 0.824] | 0.706 | 0.761 | 0.466 [0.287, 0.619] | 0.221 | 0.209 [0.119, 0.299] |
| XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.825 [0.739, 0.897] | 0.627 | 0.881 | 0.532 [0.370, 0.673] | 0.183 | 0.388 [0.269, 0.507] |
| XGBoost | tuned | Raw (16 indicators) | 0.861 [0.790, 0.921] | 0.882 | 0.642 | 0.527 [0.382, 0.658] | 0.157 | 0.254 [0.149, 0.358] |
| XGBoost | tuned | FA M4 | 0.833 [0.757, 0.903] | 0.686 | 0.806 | 0.496 [0.341, 0.641] | 0.161 | 0.209 [0.119, 0.313] |
| XGBoost | tuned | FMM M4 | 0.832 [0.754, 0.904] | 0.725 | 0.791 | 0.517 [0.363, 0.660] | 0.161 | 0.179 [0.090, 0.269] |
| XGBoost | tuned | PCA all (6 components) | 0.701 [0.596, 0.786] | 0.627 | 0.642 | 0.267 [0.095, 0.433] | 0.207 | 0.194 [0.104, 0.299] |
| XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.825 [0.742, 0.901] | 0.706 | 0.836 | 0.548 [0.389, 0.690] | 0.165 | 0.313 [0.209, 0.433] |
| KNN | untuned | Raw (16 indicators) | 0.797 [0.714, 0.870] | 0.843 | 0.582 | 0.430 [0.277, 0.583] | 0.181 | 0.269 [0.164, 0.373] |
| KNN | untuned | FA M4 | 0.792 [0.711, 0.865] | 0.549 | 0.910 | 0.503 [0.352, 0.648] | 0.178 | 0.209 [0.119, 0.313] |
| KNN | untuned | FMM M4 | 0.752 [0.661, 0.835] | 0.569 | 0.866 | 0.460 [0.295, 0.621] | 0.192 | 0.000 [0.000, 0.000] |
| KNN | untuned | PCA all (6 components) | 0.719 [0.620, 0.803] | 0.529 | 0.821 | 0.369 [0.199, 0.530] | 0.208 | 0.000 [0.000, 0.000] |
| KNN | untuned | PCA vif (3 components + 9 raw) | 0.735 [0.640, 0.823] | 0.490 | 0.881 | 0.409 [0.239, 0.562] | 0.207 | 0.209 [0.119, 0.313] |
| KNN | tuned | Raw (16 indicators) | 0.819 [0.736, 0.890] | 0.549 | 0.925 | 0.524 [0.376, 0.660] | 0.170 | 0.433 [0.313, 0.552] |
| KNN | tuned | FA M4 | 0.807 [0.722, 0.881] | 0.667 | 0.761 | 0.429 [0.261, 0.588] | 0.197 | 0.299 [0.194, 0.403] |
| KNN | tuned | FMM M4 | 0.802 [0.715, 0.884] | 0.569 | 0.925 | 0.540 [0.389, 0.684] | 0.170 | 0.000 [0.000, 0.000] |
| KNN | tuned | PCA all (6 components) | 0.736 [0.629, 0.824] | 0.667 | 0.746 | 0.413 [0.240, 0.570] | 0.207 | 0.179 [0.090, 0.269] |
| KNN | tuned | PCA vif (3 components + 9 raw) | 0.803 [0.711, 0.879] | 0.686 | 0.761 | 0.447 [0.281, 0.604] | 0.198 | 0.328 [0.224, 0.448] |
| GPC | untuned | Raw (16 indicators) | 0.789 [0.697, 0.872] | 0.667 | 0.851 | 0.530 [0.370, 0.672] | 0.236 | 0.313 [0.209, 0.433] |
| GPC | untuned | FA M4 | 0.778 [0.686, 0.861] | 0.549 | 0.881 | 0.462 [0.295, 0.606] | 0.227 | 0.239 [0.149, 0.343] |
| GPC | untuned | FMM M4 | 0.756 [0.659, 0.839] | 0.510 | 0.881 | 0.427 [0.257, 0.574] | 0.229 | 0.194 [0.104, 0.284] |
| GPC | untuned | PCA all (6 components) | 0.715 [0.611, 0.809] | 0.490 | 0.866 | 0.389 [0.219, 0.552] | 0.211 | 0.119 [0.045, 0.209] |
| GPC | untuned | PCA vif (3 components + 9 raw) | 0.758 [0.657, 0.848] | 0.608 | 0.851 | 0.477 [0.314, 0.624] | 0.232 | 0.194 [0.104, 0.299] |
| GPC | tuned | Raw (16 indicators) | 0.791 [0.699, 0.862] | 0.608 | 0.776 | 0.390 [0.209, 0.549] | 0.180 | 0.149 [0.075, 0.239] |
| GPC | tuned | FA M4 | 0.785 [0.693, 0.861] | 0.588 | 0.866 | 0.478 [0.314, 0.627] | 0.177 | 0.164 [0.075, 0.254] |
| GPC | tuned | FMM M4 | 0.784 [0.691, 0.861] | 0.608 | 0.866 | 0.496 [0.333, 0.644] | 0.178 | 0.164 [0.075, 0.254] |
| GPC | tuned | PCA all (6 components) | 0.715 [0.611, 0.809] | 0.490 | 0.866 | 0.389 [0.219, 0.552] | 0.211 | 0.119 [0.045, 0.209] |
| GPC | tuned | PCA vif (3 components + 9 raw) | 0.774 [0.681, 0.853] | 0.588 | 0.866 | 0.478 [0.299, 0.627] | 0.176 | 0.328 [0.224, 0.433] |

The CV estimate is the main one; the test set is small (CIs about ±0.07 AUC wide), and most models score higher on
it than in CV (exceptions, test AUC ≤ CV AUC: Elastic net tuned on FMM M4; Elastic net untuned on FA M4; Elastic net untuned on FMM M4; Elastic net untuned on PCA all (6 components); Elastic net untuned on PCA vif (3 components + 9 raw); GPC tuned on PCA vif (3 components + 9 raw); GPC untuned on FMM M4). The statistical tests
(section 6) use CV AUC only; the test set stays descriptive.

## 4. Rankings (all 50 models)

Ties (equal to 3 decimals) share a rank.

### 4.1 By CV AUC (highest first)

| Rank | Model | Tuning | Feature set | CV AUC (mean ± SD) | Test AUC |
|---|---|---|---|---|---|
| 1 | Random forest | untuned | Raw (16 indicators) | 0.808 ± 0.046 | 0.822 |
| 2 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.806 ± 0.045 | 0.808 |
| 2 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.806 ± 0.046 | 0.810 |
| 2 | Random forest | tuned | Raw (16 indicators) | 0.806 ± 0.048 | 0.844 |
| 5 | Random forest | untuned | FMM M4 | 0.798 ± 0.053 | 0.820 |
| 6 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.797 ± 0.042 | 0.825 |
| 6 | Random forest | tuned | FMM M4 | 0.797 ± 0.050 | 0.821 |
| 8 | Random forest | untuned | FA M4 | 0.794 ± 0.047 | 0.846 |
| 8 | Random forest | tuned | FA M4 | 0.794 ± 0.048 | 0.846 |
| 10 | XGBoost | tuned | Raw (16 indicators) | 0.791 ± 0.042 | 0.861 |
| 11 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.787 ± 0.030 | 0.774 |
| 11 | XGBoost | untuned | Raw (16 indicators) | 0.787 ± 0.039 | 0.835 |
| 11 | GPC | tuned | Raw (16 indicators) | 0.787 ± 0.032 | 0.791 |
| 14 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.785 ± 0.045 | 0.825 |
| 15 | XGBoost | untuned | FMM M4 | 0.784 ± 0.041 | 0.843 |
| 16 | Elastic net | tuned | Raw (16 indicators) | 0.782 ± 0.031 | 0.798 |
| 16 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.782 ± 0.036 | 0.803 |
| 16 | Elastic net | untuned | Raw (16 indicators) | 0.782 ± 0.033 | 0.791 |
| 19 | XGBoost | tuned | FMM M4 | 0.781 ± 0.048 | 0.832 |
| 20 | Elastic net | untuned | FA M4 | 0.779 ± 0.030 | 0.773 |
| 21 | XGBoost | untuned | FA M4 | 0.778 ± 0.046 | 0.832 |
| 22 | Elastic net | tuned | FA M4 | 0.777 ± 0.030 | 0.779 |
| 22 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.777 ± 0.029 | 0.774 |
| 22 | Elastic net | tuned | FMM M4 | 0.777 ± 0.029 | 0.765 |
| 25 | Elastic net | untuned | FMM M4 | 0.776 ± 0.030 | 0.759 |
| 25 | GPC | tuned | FA M4 | 0.776 ± 0.028 | 0.785 |
| 27 | KNN | tuned | Raw (16 indicators) | 0.774 ± 0.043 | 0.819 |
| 27 | GPC | tuned | FMM M4 | 0.774 ± 0.031 | 0.784 |
| 29 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.773 ± 0.034 | 0.774 |
| 30 | GPC | untuned | FA M4 | 0.767 ± 0.048 | 0.778 |
| 31 | GPC | untuned | FMM M4 | 0.764 ± 0.051 | 0.756 |
| 31 | XGBoost | tuned | FA M4 | 0.764 ± 0.048 | 0.833 |
| 31 | KNN | tuned | FMM M4 | 0.764 ± 0.047 | 0.802 |
| 34 | GPC | untuned | Raw (16 indicators) | 0.762 ± 0.049 | 0.789 |
| 35 | KNN | tuned | FA M4 | 0.757 ± 0.040 | 0.807 |
| 36 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.756 ± 0.049 | 0.758 |
| 37 | Random forest | untuned | PCA all (6 components) | 0.716 ± 0.045 | 0.750 |
| 38 | KNN | untuned | Raw (16 indicators) | 0.713 ± 0.045 | 0.797 |
| 39 | Random forest | tuned | PCA all (6 components) | 0.711 ± 0.044 | 0.750 |
| 39 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.711 ± 0.053 | 0.735 |
| 41 | KNN | untuned | FMM M4 | 0.709 ± 0.046 | 0.752 |
| 42 | KNN | tuned | PCA all (6 components) | 0.706 ± 0.040 | 0.736 |
| 43 | GPC | untuned | PCA all (6 components) | 0.692 ± 0.043 | 0.715 |
| 43 | KNN | untuned | FA M4 | 0.692 ± 0.044 | 0.792 |
| 45 | Elastic net | untuned | PCA all (6 components) | 0.688 ± 0.041 | 0.678 |
| 46 | XGBoost | tuned | PCA all (6 components) | 0.676 ± 0.055 | 0.701 |
| 47 | Elastic net | tuned | PCA all (6 components) | 0.675 ± 0.049 | 0.676 |
| 47 | XGBoost | untuned | PCA all (6 components) | 0.675 ± 0.048 | 0.735 |
| 49 | GPC | tuned | PCA all (6 components) | 0.673 ± 0.043 | 0.715 |
| 50 | KNN | untuned | PCA all (6 components) | 0.672 ± 0.054 | 0.719 |

### 4.2 By test AUC (highest first)

| Rank | Model | Tuning | Feature set | Test AUC | CV AUC |
|---|---|---|---|---|---|
| 1 | XGBoost | tuned | Raw (16 indicators) | 0.861 | 0.791 |
| 2 | Random forest | untuned | FA M4 | 0.846 | 0.794 |
| 2 | Random forest | tuned | FA M4 | 0.846 | 0.794 |
| 4 | Random forest | tuned | Raw (16 indicators) | 0.844 | 0.806 |
| 5 | XGBoost | untuned | FMM M4 | 0.843 | 0.784 |
| 6 | XGBoost | untuned | Raw (16 indicators) | 0.835 | 0.787 |
| 7 | XGBoost | tuned | FA M4 | 0.833 | 0.764 |
| 8 | XGBoost | untuned | FA M4 | 0.832 | 0.778 |
| 8 | XGBoost | tuned | FMM M4 | 0.832 | 0.781 |
| 10 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.825 | 0.785 |
| 10 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.825 | 0.797 |
| 12 | Random forest | untuned | Raw (16 indicators) | 0.822 | 0.808 |
| 13 | Random forest | tuned | FMM M4 | 0.821 | 0.797 |
| 14 | Random forest | untuned | FMM M4 | 0.820 | 0.798 |
| 15 | KNN | tuned | Raw (16 indicators) | 0.819 | 0.774 |
| 16 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.810 | 0.806 |
| 17 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.808 | 0.806 |
| 18 | KNN | tuned | FA M4 | 0.807 | 0.757 |
| 19 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.803 | 0.782 |
| 20 | KNN | tuned | FMM M4 | 0.802 | 0.764 |
| 21 | Elastic net | tuned | Raw (16 indicators) | 0.798 | 0.782 |
| 22 | KNN | untuned | Raw (16 indicators) | 0.797 | 0.713 |
| 23 | KNN | untuned | FA M4 | 0.792 | 0.692 |
| 24 | GPC | tuned | Raw (16 indicators) | 0.791 | 0.787 |
| 24 | Elastic net | untuned | Raw (16 indicators) | 0.791 | 0.782 |
| 26 | GPC | untuned | Raw (16 indicators) | 0.789 | 0.762 |
| 27 | GPC | tuned | FA M4 | 0.785 | 0.776 |
| 28 | GPC | tuned | FMM M4 | 0.784 | 0.774 |
| 29 | Elastic net | tuned | FA M4 | 0.779 | 0.777 |
| 30 | GPC | untuned | FA M4 | 0.778 | 0.767 |
| 31 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.774 | 0.773 |
| 31 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.774 | 0.787 |
| 31 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.774 | 0.777 |
| 34 | Elastic net | untuned | FA M4 | 0.773 | 0.779 |
| 35 | Elastic net | tuned | FMM M4 | 0.765 | 0.777 |
| 36 | Elastic net | untuned | FMM M4 | 0.759 | 0.776 |
| 37 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.758 | 0.756 |
| 38 | GPC | untuned | FMM M4 | 0.756 | 0.764 |
| 39 | KNN | untuned | FMM M4 | 0.752 | 0.709 |
| 40 | Random forest | untuned | PCA all (6 components) | 0.750 | 0.716 |
| 40 | Random forest | tuned | PCA all (6 components) | 0.750 | 0.711 |
| 42 | KNN | tuned | PCA all (6 components) | 0.736 | 0.706 |
| 43 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.735 | 0.711 |
| 43 | XGBoost | untuned | PCA all (6 components) | 0.735 | 0.675 |
| 45 | KNN | untuned | PCA all (6 components) | 0.719 | 0.672 |
| 46 | GPC | untuned | PCA all (6 components) | 0.715 | 0.692 |
| 46 | GPC | tuned | PCA all (6 components) | 0.715 | 0.673 |
| 48 | XGBoost | tuned | PCA all (6 components) | 0.701 | 0.676 |
| 49 | Elastic net | untuned | PCA all (6 components) | 0.678 | 0.688 |
| 50 | Elastic net | tuned | PCA all (6 components) | 0.676 | 0.675 |

### 4.3 By sensitivity at the Youden threshold (not the 95%-sensitivity threshold; highest first, ranked by CV)

The Youden threshold maximizes sensitivity + specificity − 1 on the inner-CV predictions, so sensitivity is traded
against specificity; both are shown. Test values (n = 118, 51 malignant) for reference.

| Rank | Model | Tuning | Feature set | CV sensitivity (mean ± SD) | CV specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|---|---|
| 1 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.657 ± 0.070 | 0.786 | 0.706 | 0.836 |
| 2 | Elastic net | tuned | Raw (16 indicators) | 0.655 ± 0.075 | 0.791 | 0.667 | 0.746 |
| 3 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.650 ± 0.082 | 0.794 | 0.686 | 0.761 |
| 4 | Elastic net | tuned | FMM M4 | 0.642 ± 0.092 | 0.796 | 0.647 | 0.761 |
| 5 | Elastic net | untuned | Raw (16 indicators) | 0.640 ± 0.084 | 0.807 | 0.627 | 0.791 |
| 6 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.630 ± 0.085 | 0.802 | 0.569 | 0.866 |
| 7 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.627 ± 0.071 | 0.838 | 0.588 | 0.881 |
| 8 | Random forest | tuned | FA M4 | 0.621 ± 0.091 | 0.828 | 0.647 | 0.896 |
| 9 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.617 ± 0.097 | 0.813 | 0.627 | 0.881 |
| 9 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.617 ± 0.082 | 0.845 | 0.588 | 0.896 |
| 11 | KNN | tuned | Raw (16 indicators) | 0.614 ± 0.077 | 0.833 | 0.549 | 0.925 |
| 11 | GPC | tuned | FA M4 | 0.614 ± 0.082 | 0.796 | 0.588 | 0.866 |
| 11 | Random forest | tuned | FMM M4 | 0.614 ± 0.124 | 0.842 | 0.647 | 0.821 |
| 14 | Elastic net | tuned | FA M4 | 0.612 ± 0.083 | 0.809 | 0.667 | 0.776 |
| 14 | XGBoost | tuned | FA M4 | 0.612 ± 0.106 | 0.794 | 0.686 | 0.806 |
| 14 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.612 ± 0.087 | 0.823 | 0.608 | 0.866 |
| 17 | XGBoost | tuned | FMM M4 | 0.609 ± 0.104 | 0.812 | 0.725 | 0.791 |
| 18 | Random forest | tuned | Raw (16 indicators) | 0.608 ± 0.093 | 0.865 | 0.588 | 0.866 |
| 19 | GPC | tuned | Raw (16 indicators) | 0.606 ± 0.082 | 0.808 | 0.608 | 0.776 |
| 20 | GPC | tuned | FMM M4 | 0.605 ± 0.052 | 0.816 | 0.608 | 0.866 |
| 21 | Elastic net | untuned | FA M4 | 0.604 ± 0.095 | 0.829 | 0.627 | 0.866 |
| 21 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.604 ± 0.084 | 0.808 | 0.588 | 0.866 |
| 23 | Random forest | untuned | FA M4 | 0.603 ± 0.106 | 0.836 | 0.647 | 0.896 |
| 23 | Random forest | untuned | Raw (16 indicators) | 0.603 ± 0.084 | 0.876 | 0.608 | 0.821 |
| 23 | XGBoost | tuned | Raw (16 indicators) | 0.603 ± 0.082 | 0.837 | 0.882 | 0.642 |
| 26 | Random forest | untuned | FMM M4 | 0.599 ± 0.120 | 0.849 | 0.588 | 0.866 |
| 27 | XGBoost | untuned | FMM M4 | 0.596 ± 0.093 | 0.836 | 0.549 | 0.910 |
| 28 | Elastic net | untuned | FMM M4 | 0.593 ± 0.103 | 0.812 | 0.549 | 0.866 |
| 28 | XGBoost | untuned | Raw (16 indicators) | 0.593 ± 0.092 | 0.863 | 0.608 | 0.881 |
| 30 | GPC | untuned | Raw (16 indicators) | 0.588 ± 0.073 | 0.781 | 0.667 | 0.851 |
| 31 | GPC | untuned | FA M4 | 0.577 ± 0.084 | 0.822 | 0.549 | 0.881 |
| 32 | GPC | untuned | FMM M4 | 0.575 ± 0.082 | 0.839 | 0.510 | 0.881 |
| 32 | KNN | tuned | FA M4 | 0.575 ± 0.078 | 0.804 | 0.667 | 0.761 |
| 34 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.570 ± 0.087 | 0.799 | 0.608 | 0.851 |
| 35 | XGBoost | untuned | FA M4 | 0.568 ± 0.081 | 0.856 | 0.608 | 0.866 |
| 36 | KNN | tuned | FMM M4 | 0.565 ± 0.097 | 0.811 | 0.569 | 0.925 |
| 36 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.565 ± 0.153 | 0.728 | 0.490 | 0.881 |
| 38 | KNN | untuned | FA M4 | 0.553 ± 0.141 | 0.723 | 0.549 | 0.910 |
| 39 | Random forest | untuned | PCA all (6 components) | 0.540 ± 0.094 | 0.784 | 0.627 | 0.746 |
| 40 | KNN | tuned | PCA all (6 components) | 0.529 ± 0.072 | 0.792 | 0.667 | 0.746 |
| 41 | KNN | untuned | Raw (16 indicators) | 0.528 ± 0.098 | 0.786 | 0.843 | 0.582 |
| 42 | GPC | untuned | PCA all (6 components) | 0.522 ± 0.100 | 0.754 | 0.490 | 0.866 |
| 43 | Random forest | tuned | PCA all (6 components) | 0.520 ± 0.104 | 0.795 | 0.627 | 0.746 |
| 43 | XGBoost | tuned | PCA all (6 components) | 0.520 ± 0.113 | 0.710 | 0.627 | 0.642 |
| 43 | XGBoost | untuned | PCA all (6 components) | 0.520 ± 0.130 | 0.729 | 0.706 | 0.761 |
| 46 | KNN | untuned | FMM M4 | 0.498 ± 0.098 | 0.822 | 0.569 | 0.866 |
| 47 | KNN | untuned | PCA all (6 components) | 0.496 ± 0.165 | 0.717 | 0.529 | 0.821 |
| 48 | Elastic net | tuned | PCA all (6 components) | 0.485 ± 0.132 | 0.775 | 0.510 | 0.761 |
| 49 | GPC | tuned | PCA all (6 components) | 0.476 ± 0.117 | 0.786 | 0.490 | 0.866 |
| 50 | Elastic net | untuned | PCA all (6 components) | 0.433 ± 0.082 | 0.850 | 0.490 | 0.776 |

### 4.4 By CV AUC within each machine learning model (highest first)

The rows of 4.1, ranked again within each model (10 per model: 5 feature sets × untuned/tuned). Ties (equal to 3 decimals) share a rank.

#### Elastic net

| Rank | Tuning | Feature set | CV AUC (mean ± SD) | Test AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.782 ± 0.031 | 0.798 |
| 1 | untuned | Raw (16 indicators) | 0.782 ± 0.033 | 0.791 |
| 3 | untuned | FA M4 | 0.779 ± 0.030 | 0.773 |
| 4 | tuned | FA M4 | 0.777 ± 0.030 | 0.779 |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.777 ± 0.029 | 0.774 |
| 4 | tuned | FMM M4 | 0.777 ± 0.029 | 0.765 |
| 7 | untuned | FMM M4 | 0.776 ± 0.030 | 0.759 |
| 8 | tuned | PCA vif (3 components + 9 raw) | 0.773 ± 0.034 | 0.774 |
| 9 | untuned | PCA all (6 components) | 0.688 ± 0.041 | 0.678 |
| 10 | tuned | PCA all (6 components) | 0.675 ± 0.049 | 0.676 |

#### Random forest

| Rank | Tuning | Feature set | CV AUC (mean ± SD) | Test AUC |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.808 ± 0.046 | 0.822 |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.806 ± 0.045 | 0.808 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.806 ± 0.046 | 0.810 |
| 2 | tuned | Raw (16 indicators) | 0.806 ± 0.048 | 0.844 |
| 5 | untuned | FMM M4 | 0.798 ± 0.053 | 0.820 |
| 6 | tuned | FMM M4 | 0.797 ± 0.050 | 0.821 |
| 7 | untuned | FA M4 | 0.794 ± 0.047 | 0.846 |
| 7 | tuned | FA M4 | 0.794 ± 0.048 | 0.846 |
| 9 | untuned | PCA all (6 components) | 0.716 ± 0.045 | 0.750 |
| 10 | tuned | PCA all (6 components) | 0.711 ± 0.044 | 0.750 |

#### XGBoost

| Rank | Tuning | Feature set | CV AUC (mean ± SD) | Test AUC |
|---|---|---|---|---|
| 1 | untuned | PCA vif (3 components + 9 raw) | 0.797 ± 0.042 | 0.825 |
| 2 | tuned | Raw (16 indicators) | 0.791 ± 0.042 | 0.861 |
| 3 | untuned | Raw (16 indicators) | 0.787 ± 0.039 | 0.835 |
| 4 | tuned | PCA vif (3 components + 9 raw) | 0.785 ± 0.045 | 0.825 |
| 5 | untuned | FMM M4 | 0.784 ± 0.041 | 0.843 |
| 6 | tuned | FMM M4 | 0.781 ± 0.048 | 0.832 |
| 7 | untuned | FA M4 | 0.778 ± 0.046 | 0.832 |
| 8 | tuned | FA M4 | 0.764 ± 0.048 | 0.833 |
| 9 | tuned | PCA all (6 components) | 0.676 ± 0.055 | 0.701 |
| 10 | untuned | PCA all (6 components) | 0.675 ± 0.048 | 0.735 |

#### KNN

| Rank | Tuning | Feature set | CV AUC (mean ± SD) | Test AUC |
|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.782 ± 0.036 | 0.803 |
| 2 | tuned | Raw (16 indicators) | 0.774 ± 0.043 | 0.819 |
| 3 | tuned | FMM M4 | 0.764 ± 0.047 | 0.802 |
| 4 | tuned | FA M4 | 0.757 ± 0.040 | 0.807 |
| 5 | untuned | Raw (16 indicators) | 0.713 ± 0.045 | 0.797 |
| 6 | untuned | PCA vif (3 components + 9 raw) | 0.711 ± 0.053 | 0.735 |
| 7 | untuned | FMM M4 | 0.709 ± 0.046 | 0.752 |
| 8 | tuned | PCA all (6 components) | 0.706 ± 0.040 | 0.736 |
| 9 | untuned | FA M4 | 0.692 ± 0.044 | 0.792 |
| 10 | untuned | PCA all (6 components) | 0.672 ± 0.054 | 0.719 |

#### GPC

| Rank | Tuning | Feature set | CV AUC (mean ± SD) | Test AUC |
|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.787 ± 0.030 | 0.774 |
| 1 | tuned | Raw (16 indicators) | 0.787 ± 0.032 | 0.791 |
| 3 | tuned | FA M4 | 0.776 ± 0.028 | 0.785 |
| 4 | tuned | FMM M4 | 0.774 ± 0.031 | 0.784 |
| 5 | untuned | FA M4 | 0.767 ± 0.048 | 0.778 |
| 6 | untuned | FMM M4 | 0.764 ± 0.051 | 0.756 |
| 7 | untuned | Raw (16 indicators) | 0.762 ± 0.049 | 0.789 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.756 ± 0.049 | 0.758 |
| 9 | untuned | PCA all (6 components) | 0.692 ± 0.043 | 0.715 |
| 10 | tuned | PCA all (6 components) | 0.673 ± 0.043 | 0.715 |

### 4.5 By test AUC within each machine learning model (highest first)

The rows of 4.2, ranked again within each model (10 per model: 5 feature sets × untuned/tuned). Ties (equal to 3 decimals) share a rank.

#### Elastic net

| Rank | Tuning | Feature set | Test AUC | CV AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.798 | 0.782 |
| 2 | untuned | Raw (16 indicators) | 0.791 | 0.782 |
| 3 | tuned | FA M4 | 0.779 | 0.777 |
| 4 | tuned | PCA vif (3 components + 9 raw) | 0.774 | 0.773 |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.774 | 0.777 |
| 6 | untuned | FA M4 | 0.773 | 0.779 |
| 7 | tuned | FMM M4 | 0.765 | 0.777 |
| 8 | untuned | FMM M4 | 0.759 | 0.776 |
| 9 | untuned | PCA all (6 components) | 0.678 | 0.688 |
| 10 | tuned | PCA all (6 components) | 0.676 | 0.675 |

#### Random forest

| Rank | Tuning | Feature set | Test AUC | CV AUC |
|---|---|---|---|---|
| 1 | untuned | FA M4 | 0.846 | 0.794 |
| 1 | tuned | FA M4 | 0.846 | 0.794 |
| 3 | tuned | Raw (16 indicators) | 0.844 | 0.806 |
| 4 | untuned | Raw (16 indicators) | 0.822 | 0.808 |
| 5 | tuned | FMM M4 | 0.821 | 0.797 |
| 6 | untuned | FMM M4 | 0.820 | 0.798 |
| 7 | tuned | PCA vif (3 components + 9 raw) | 0.810 | 0.806 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.808 | 0.806 |
| 9 | untuned | PCA all (6 components) | 0.750 | 0.716 |
| 9 | tuned | PCA all (6 components) | 0.750 | 0.711 |

#### XGBoost

| Rank | Tuning | Feature set | Test AUC | CV AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.861 | 0.791 |
| 2 | untuned | FMM M4 | 0.843 | 0.784 |
| 3 | untuned | Raw (16 indicators) | 0.835 | 0.787 |
| 4 | tuned | FA M4 | 0.833 | 0.764 |
| 5 | untuned | FA M4 | 0.832 | 0.778 |
| 5 | tuned | FMM M4 | 0.832 | 0.781 |
| 7 | tuned | PCA vif (3 components + 9 raw) | 0.825 | 0.785 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.825 | 0.797 |
| 9 | untuned | PCA all (6 components) | 0.735 | 0.675 |
| 10 | tuned | PCA all (6 components) | 0.701 | 0.676 |

#### KNN

| Rank | Tuning | Feature set | Test AUC | CV AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.819 | 0.774 |
| 2 | tuned | FA M4 | 0.807 | 0.757 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.803 | 0.782 |
| 4 | tuned | FMM M4 | 0.802 | 0.764 |
| 5 | untuned | Raw (16 indicators) | 0.797 | 0.713 |
| 6 | untuned | FA M4 | 0.792 | 0.692 |
| 7 | untuned | FMM M4 | 0.752 | 0.709 |
| 8 | tuned | PCA all (6 components) | 0.736 | 0.706 |
| 9 | untuned | PCA vif (3 components + 9 raw) | 0.735 | 0.711 |
| 10 | untuned | PCA all (6 components) | 0.719 | 0.672 |

#### GPC

| Rank | Tuning | Feature set | Test AUC | CV AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.791 | 0.787 |
| 2 | untuned | Raw (16 indicators) | 0.789 | 0.762 |
| 3 | tuned | FA M4 | 0.785 | 0.776 |
| 4 | tuned | FMM M4 | 0.784 | 0.774 |
| 5 | untuned | FA M4 | 0.778 | 0.767 |
| 6 | tuned | PCA vif (3 components + 9 raw) | 0.774 | 0.787 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.758 | 0.756 |
| 8 | untuned | FMM M4 | 0.756 | 0.764 |
| 9 | untuned | PCA all (6 components) | 0.715 | 0.692 |
| 9 | tuned | PCA all (6 components) | 0.715 | 0.673 |

### 4.6 By sensitivity at the Youden threshold within each machine learning model (highest first, ranked by CV)

The rows of 4.3, ranked again within each model (10 per model: 5 feature sets × untuned/tuned). Ties (equal to 3 decimals) share a rank.

#### Elastic net

| Rank | Tuning | Feature set | CV sensitivity (mean ± SD) | CV specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.655 ± 0.075 | 0.791 | 0.667 | 0.746 |
| 2 | tuned | FMM M4 | 0.642 ± 0.092 | 0.796 | 0.647 | 0.761 |
| 3 | untuned | Raw (16 indicators) | 0.640 ± 0.084 | 0.807 | 0.627 | 0.791 |
| 4 | tuned | PCA vif (3 components + 9 raw) | 0.630 ± 0.085 | 0.802 | 0.569 | 0.866 |
| 5 | tuned | FA M4 | 0.612 ± 0.083 | 0.809 | 0.667 | 0.776 |
| 5 | untuned | PCA vif (3 components + 9 raw) | 0.612 ± 0.087 | 0.823 | 0.608 | 0.866 |
| 7 | untuned | FA M4 | 0.604 ± 0.095 | 0.829 | 0.627 | 0.866 |
| 8 | untuned | FMM M4 | 0.593 ± 0.103 | 0.812 | 0.549 | 0.866 |
| 9 | tuned | PCA all (6 components) | 0.485 ± 0.132 | 0.775 | 0.510 | 0.761 |
| 10 | untuned | PCA all (6 components) | 0.433 ± 0.082 | 0.850 | 0.490 | 0.776 |

#### Random forest

| Rank | Tuning | Feature set | CV sensitivity (mean ± SD) | CV specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.627 ± 0.071 | 0.838 | 0.588 | 0.881 |
| 2 | tuned | FA M4 | 0.621 ± 0.091 | 0.828 | 0.647 | 0.896 |
| 3 | untuned | PCA vif (3 components + 9 raw) | 0.617 ± 0.082 | 0.845 | 0.588 | 0.896 |
| 4 | tuned | FMM M4 | 0.614 ± 0.124 | 0.842 | 0.647 | 0.821 |
| 5 | tuned | Raw (16 indicators) | 0.608 ± 0.093 | 0.865 | 0.588 | 0.866 |
| 6 | untuned | FA M4 | 0.603 ± 0.106 | 0.836 | 0.647 | 0.896 |
| 6 | untuned | Raw (16 indicators) | 0.603 ± 0.084 | 0.876 | 0.608 | 0.821 |
| 8 | untuned | FMM M4 | 0.599 ± 0.120 | 0.849 | 0.588 | 0.866 |
| 9 | untuned | PCA all (6 components) | 0.540 ± 0.094 | 0.784 | 0.627 | 0.746 |
| 10 | tuned | PCA all (6 components) | 0.520 ± 0.104 | 0.795 | 0.627 | 0.746 |

#### XGBoost

| Rank | Tuning | Feature set | CV sensitivity (mean ± SD) | CV specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.657 ± 0.070 | 0.786 | 0.706 | 0.836 |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.617 ± 0.097 | 0.813 | 0.627 | 0.881 |
| 3 | tuned | FA M4 | 0.612 ± 0.106 | 0.794 | 0.686 | 0.806 |
| 4 | tuned | FMM M4 | 0.609 ± 0.104 | 0.812 | 0.725 | 0.791 |
| 5 | tuned | Raw (16 indicators) | 0.603 ± 0.082 | 0.837 | 0.882 | 0.642 |
| 6 | untuned | FMM M4 | 0.596 ± 0.093 | 0.836 | 0.549 | 0.910 |
| 7 | untuned | Raw (16 indicators) | 0.593 ± 0.092 | 0.863 | 0.608 | 0.881 |
| 8 | untuned | FA M4 | 0.568 ± 0.081 | 0.856 | 0.608 | 0.866 |
| 9 | tuned | PCA all (6 components) | 0.520 ± 0.113 | 0.710 | 0.627 | 0.642 |
| 9 | untuned | PCA all (6 components) | 0.520 ± 0.130 | 0.729 | 0.706 | 0.761 |

#### KNN

| Rank | Tuning | Feature set | CV sensitivity (mean ± SD) | CV specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.650 ± 0.082 | 0.794 | 0.686 | 0.761 |
| 2 | tuned | Raw (16 indicators) | 0.614 ± 0.077 | 0.833 | 0.549 | 0.925 |
| 3 | tuned | FA M4 | 0.575 ± 0.078 | 0.804 | 0.667 | 0.761 |
| 4 | tuned | FMM M4 | 0.565 ± 0.097 | 0.811 | 0.569 | 0.925 |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.565 ± 0.153 | 0.728 | 0.490 | 0.881 |
| 6 | untuned | FA M4 | 0.553 ± 0.141 | 0.723 | 0.549 | 0.910 |
| 7 | tuned | PCA all (6 components) | 0.529 ± 0.072 | 0.792 | 0.667 | 0.746 |
| 8 | untuned | Raw (16 indicators) | 0.528 ± 0.098 | 0.786 | 0.843 | 0.582 |
| 9 | untuned | FMM M4 | 0.498 ± 0.098 | 0.822 | 0.569 | 0.866 |
| 10 | untuned | PCA all (6 components) | 0.496 ± 0.165 | 0.717 | 0.529 | 0.821 |

#### GPC

| Rank | Tuning | Feature set | CV sensitivity (mean ± SD) | CV specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|---|
| 1 | tuned | FA M4 | 0.614 ± 0.082 | 0.796 | 0.588 | 0.866 |
| 2 | tuned | Raw (16 indicators) | 0.606 ± 0.082 | 0.808 | 0.608 | 0.776 |
| 3 | tuned | FMM M4 | 0.605 ± 0.052 | 0.816 | 0.608 | 0.866 |
| 4 | tuned | PCA vif (3 components + 9 raw) | 0.604 ± 0.084 | 0.808 | 0.588 | 0.866 |
| 5 | untuned | Raw (16 indicators) | 0.588 ± 0.073 | 0.781 | 0.667 | 0.851 |
| 6 | untuned | FA M4 | 0.577 ± 0.084 | 0.822 | 0.549 | 0.881 |
| 7 | untuned | FMM M4 | 0.575 ± 0.082 | 0.839 | 0.510 | 0.881 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.570 ± 0.087 | 0.799 | 0.608 | 0.851 |
| 9 | untuned | PCA all (6 components) | 0.522 ± 0.100 | 0.754 | 0.490 | 0.866 |
| 10 | tuned | PCA all (6 components) | 0.476 ± 0.117 | 0.786 | 0.490 | 0.866 |

## 5. Accuracy rankings (all 50 models)

Accuracy at the Youden threshold (the same threshold as the sensitivity and specificity in 4.3): the share of patients classified correctly. The test set has 67 benign and 51 malignant patients, so classifying everyone as benign would give 0.568. Ties (equal to 3 decimals) share a rank.

### 5.1 By CV accuracy (highest first)

| Rank | Model | Tuning | Feature set | CV accuracy (mean ± SD) | Test accuracy |
|---|---|---|---|---|---|
| 1 | Random forest | untuned | Raw (16 indicators) | 0.759 ± 0.044 | 0.729 |
| 2 | Random forest | tuned | Raw (16 indicators) | 0.754 ± 0.044 | 0.746 |
| 3 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.747 ± 0.033 | 0.763 |
| 3 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.747 ± 0.041 | 0.754 |
| 3 | XGBoost | untuned | Raw (16 indicators) | 0.747 ± 0.046 | 0.763 |
| 6 | Random forest | tuned | FMM M4 | 0.745 ± 0.045 | 0.746 |
| 7 | Random forest | untuned | FMM M4 | 0.742 ± 0.047 | 0.746 |
| 8 | KNN | tuned | Raw (16 indicators) | 0.739 ± 0.038 | 0.763 |
| 8 | Random forest | tuned | FA M4 | 0.739 ± 0.039 | 0.788 |
| 10 | XGBoost | tuned | Raw (16 indicators) | 0.737 ± 0.031 | 0.746 |
| 11 | Random forest | untuned | FA M4 | 0.736 ± 0.043 | 0.788 |
| 12 | Elastic net | untuned | Raw (16 indicators) | 0.735 ± 0.040 | 0.720 |
| 13 | XGBoost | untuned | FMM M4 | 0.733 ± 0.041 | 0.754 |
| 13 | Elastic net | untuned | FA M4 | 0.733 ± 0.040 | 0.763 |
| 13 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.733 ± 0.046 | 0.754 |
| 13 | Elastic net | tuned | Raw (16 indicators) | 0.733 ± 0.031 | 0.712 |
| 13 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.733 ± 0.036 | 0.729 |
| 13 | XGBoost | untuned | FA M4 | 0.733 ± 0.045 | 0.754 |
| 19 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.731 ± 0.049 | 0.780 |
| 20 | Elastic net | tuned | FMM M4 | 0.730 ± 0.040 | 0.712 |
| 21 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.729 ± 0.041 | 0.771 |
| 22 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.728 ± 0.045 | 0.737 |
| 23 | GPC | untuned | FMM M4 | 0.726 ± 0.047 | 0.720 |
| 24 | Elastic net | tuned | FA M4 | 0.725 ± 0.039 | 0.729 |
| 24 | GPC | tuned | FMM M4 | 0.725 ± 0.041 | 0.754 |
| 24 | XGBoost | tuned | FMM M4 | 0.725 ± 0.052 | 0.763 |
| 27 | GPC | tuned | Raw (16 indicators) | 0.721 ± 0.033 | 0.703 |
| 27 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.721 ± 0.038 | 0.746 |
| 29 | Elastic net | untuned | FMM M4 | 0.718 ± 0.034 | 0.729 |
| 29 | GPC | tuned | FA M4 | 0.718 ± 0.041 | 0.746 |
| 31 | GPC | untuned | FA M4 | 0.716 ± 0.048 | 0.737 |
| 31 | XGBoost | tuned | FA M4 | 0.716 ± 0.032 | 0.754 |
| 33 | KNN | tuned | FA M4 | 0.706 ± 0.051 | 0.720 |
| 34 | KNN | tuned | FMM M4 | 0.705 ± 0.044 | 0.771 |
| 35 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.701 ± 0.048 | 0.746 |
| 36 | GPC | untuned | Raw (16 indicators) | 0.698 ± 0.051 | 0.771 |
| 37 | KNN | untuned | FMM M4 | 0.683 ± 0.044 | 0.737 |
| 38 | KNN | tuned | PCA all (6 components) | 0.679 ± 0.044 | 0.712 |
| 38 | Random forest | untuned | PCA all (6 components) | 0.679 ± 0.039 | 0.695 |
| 40 | Random forest | tuned | PCA all (6 components) | 0.676 ± 0.037 | 0.695 |
| 41 | KNN | untuned | Raw (16 indicators) | 0.675 ± 0.042 | 0.695 |
| 42 | Elastic net | untuned | PCA all (6 components) | 0.671 ± 0.038 | 0.653 |
| 43 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.658 ± 0.059 | 0.712 |
| 44 | GPC | untuned | PCA all (6 components) | 0.655 ± 0.051 | 0.703 |
| 45 | GPC | tuned | PCA all (6 components) | 0.653 ± 0.045 | 0.703 |
| 46 | Elastic net | tuned | PCA all (6 components) | 0.651 ± 0.059 | 0.653 |
| 46 | KNN | untuned | FA M4 | 0.651 ± 0.060 | 0.754 |
| 48 | XGBoost | untuned | PCA all (6 components) | 0.639 ± 0.043 | 0.737 |
| 49 | XGBoost | tuned | PCA all (6 components) | 0.628 ± 0.041 | 0.636 |
| 50 | KNN | untuned | PCA all (6 components) | 0.622 ± 0.060 | 0.695 |

### 5.2 By test accuracy (highest first)

| Rank | Model | Tuning | Feature set | Test accuracy | CV accuracy |
|---|---|---|---|---|---|
| 1 | Random forest | untuned | FA M4 | 0.788 | 0.736 |
| 1 | Random forest | tuned | FA M4 | 0.788 | 0.739 |
| 3 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.780 | 0.731 |
| 4 | GPC | untuned | Raw (16 indicators) | 0.771 | 0.698 |
| 4 | KNN | tuned | FMM M4 | 0.771 | 0.705 |
| 4 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.771 | 0.729 |
| 7 | Elastic net | untuned | FA M4 | 0.763 | 0.733 |
| 7 | KNN | tuned | Raw (16 indicators) | 0.763 | 0.739 |
| 7 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.763 | 0.747 |
| 7 | XGBoost | untuned | Raw (16 indicators) | 0.763 | 0.747 |
| 7 | XGBoost | tuned | FMM M4 | 0.763 | 0.725 |
| 12 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.754 | 0.733 |
| 12 | GPC | tuned | FMM M4 | 0.754 | 0.725 |
| 12 | KNN | untuned | FA M4 | 0.754 | 0.651 |
| 12 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.754 | 0.747 |
| 12 | XGBoost | untuned | FA M4 | 0.754 | 0.733 |
| 12 | XGBoost | untuned | FMM M4 | 0.754 | 0.733 |
| 12 | XGBoost | tuned | FA M4 | 0.754 | 0.716 |
| 19 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.746 | 0.701 |
| 19 | GPC | tuned | FA M4 | 0.746 | 0.718 |
| 19 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.746 | 0.721 |
| 19 | Random forest | untuned | FMM M4 | 0.746 | 0.742 |
| 19 | Random forest | tuned | FMM M4 | 0.746 | 0.745 |
| 19 | Random forest | tuned | Raw (16 indicators) | 0.746 | 0.754 |
| 19 | XGBoost | tuned | Raw (16 indicators) | 0.746 | 0.737 |
| 26 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.737 | 0.728 |
| 26 | GPC | untuned | FA M4 | 0.737 | 0.716 |
| 26 | KNN | untuned | FMM M4 | 0.737 | 0.683 |
| 26 | XGBoost | untuned | PCA all (6 components) | 0.737 | 0.639 |
| 30 | Elastic net | untuned | FMM M4 | 0.729 | 0.718 |
| 30 | Elastic net | tuned | FA M4 | 0.729 | 0.725 |
| 30 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.729 | 0.733 |
| 30 | Random forest | untuned | Raw (16 indicators) | 0.729 | 0.759 |
| 34 | Elastic net | untuned | Raw (16 indicators) | 0.720 | 0.735 |
| 34 | GPC | untuned | FMM M4 | 0.720 | 0.726 |
| 34 | KNN | tuned | FA M4 | 0.720 | 0.706 |
| 37 | Elastic net | tuned | FMM M4 | 0.712 | 0.730 |
| 37 | Elastic net | tuned | Raw (16 indicators) | 0.712 | 0.733 |
| 37 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.712 | 0.658 |
| 37 | KNN | tuned | PCA all (6 components) | 0.712 | 0.679 |
| 41 | GPC | untuned | PCA all (6 components) | 0.703 | 0.655 |
| 41 | GPC | tuned | PCA all (6 components) | 0.703 | 0.653 |
| 41 | GPC | tuned | Raw (16 indicators) | 0.703 | 0.721 |
| 44 | KNN | untuned | PCA all (6 components) | 0.695 | 0.622 |
| 44 | KNN | untuned | Raw (16 indicators) | 0.695 | 0.675 |
| 44 | Random forest | untuned | PCA all (6 components) | 0.695 | 0.679 |
| 44 | Random forest | tuned | PCA all (6 components) | 0.695 | 0.676 |
| 48 | Elastic net | untuned | PCA all (6 components) | 0.653 | 0.671 |
| 48 | Elastic net | tuned | PCA all (6 components) | 0.653 | 0.651 |
| 50 | XGBoost | tuned | PCA all (6 components) | 0.636 | 0.628 |

### 5.3 By CV accuracy within each machine learning model (highest first)

The rows of 5.1, ranked again within each model (10 per model: 5 feature sets × untuned/tuned). Ties (equal to 3 decimals) share a rank.

#### Elastic net

| Rank | Tuning | Feature set | CV accuracy (mean ± SD) | Test accuracy |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.735 ± 0.040 | 0.720 |
| 2 | untuned | FA M4 | 0.733 ± 0.040 | 0.763 |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.733 ± 0.046 | 0.754 |
| 2 | tuned | Raw (16 indicators) | 0.733 ± 0.031 | 0.712 |
| 5 | tuned | FMM M4 | 0.730 ± 0.040 | 0.712 |
| 6 | tuned | PCA vif (3 components + 9 raw) | 0.728 ± 0.045 | 0.737 |
| 7 | tuned | FA M4 | 0.725 ± 0.039 | 0.729 |
| 8 | untuned | FMM M4 | 0.718 ± 0.034 | 0.729 |
| 9 | untuned | PCA all (6 components) | 0.671 ± 0.038 | 0.653 |
| 10 | tuned | PCA all (6 components) | 0.651 ± 0.059 | 0.653 |

#### Random forest

| Rank | Tuning | Feature set | CV accuracy (mean ± SD) | Test accuracy |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.759 ± 0.044 | 0.729 |
| 2 | tuned | Raw (16 indicators) | 0.754 ± 0.044 | 0.746 |
| 3 | untuned | PCA vif (3 components + 9 raw) | 0.747 ± 0.033 | 0.763 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.747 ± 0.041 | 0.754 |
| 5 | tuned | FMM M4 | 0.745 ± 0.045 | 0.746 |
| 6 | untuned | FMM M4 | 0.742 ± 0.047 | 0.746 |
| 7 | tuned | FA M4 | 0.739 ± 0.039 | 0.788 |
| 8 | untuned | FA M4 | 0.736 ± 0.043 | 0.788 |
| 9 | untuned | PCA all (6 components) | 0.679 ± 0.039 | 0.695 |
| 10 | tuned | PCA all (6 components) | 0.676 ± 0.037 | 0.695 |

#### XGBoost

| Rank | Tuning | Feature set | CV accuracy (mean ± SD) | Test accuracy |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.747 ± 0.046 | 0.763 |
| 2 | tuned | Raw (16 indicators) | 0.737 ± 0.031 | 0.746 |
| 3 | untuned | FMM M4 | 0.733 ± 0.041 | 0.754 |
| 3 | untuned | FA M4 | 0.733 ± 0.045 | 0.754 |
| 5 | tuned | PCA vif (3 components + 9 raw) | 0.731 ± 0.049 | 0.780 |
| 6 | untuned | PCA vif (3 components + 9 raw) | 0.729 ± 0.041 | 0.771 |
| 7 | tuned | FMM M4 | 0.725 ± 0.052 | 0.763 |
| 8 | tuned | FA M4 | 0.716 ± 0.032 | 0.754 |
| 9 | untuned | PCA all (6 components) | 0.639 ± 0.043 | 0.737 |
| 10 | tuned | PCA all (6 components) | 0.628 ± 0.041 | 0.636 |

#### KNN

| Rank | Tuning | Feature set | CV accuracy (mean ± SD) | Test accuracy |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.739 ± 0.038 | 0.763 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.733 ± 0.036 | 0.729 |
| 3 | tuned | FA M4 | 0.706 ± 0.051 | 0.720 |
| 4 | tuned | FMM M4 | 0.705 ± 0.044 | 0.771 |
| 5 | untuned | FMM M4 | 0.683 ± 0.044 | 0.737 |
| 6 | tuned | PCA all (6 components) | 0.679 ± 0.044 | 0.712 |
| 7 | untuned | Raw (16 indicators) | 0.675 ± 0.042 | 0.695 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.658 ± 0.059 | 0.712 |
| 9 | untuned | FA M4 | 0.651 ± 0.060 | 0.754 |
| 10 | untuned | PCA all (6 components) | 0.622 ± 0.060 | 0.695 |

#### GPC

| Rank | Tuning | Feature set | CV accuracy (mean ± SD) | Test accuracy |
|---|---|---|---|---|
| 1 | untuned | FMM M4 | 0.726 ± 0.047 | 0.720 |
| 2 | tuned | FMM M4 | 0.725 ± 0.041 | 0.754 |
| 3 | tuned | Raw (16 indicators) | 0.721 ± 0.033 | 0.703 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.721 ± 0.038 | 0.746 |
| 5 | tuned | FA M4 | 0.718 ± 0.041 | 0.746 |
| 6 | untuned | FA M4 | 0.716 ± 0.048 | 0.737 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.701 ± 0.048 | 0.746 |
| 8 | untuned | Raw (16 indicators) | 0.698 ± 0.051 | 0.771 |
| 9 | untuned | PCA all (6 components) | 0.655 ± 0.051 | 0.703 |
| 10 | tuned | PCA all (6 components) | 0.653 ± 0.045 | 0.703 |

### 5.4 By test accuracy within each machine learning model (highest first)

The rows of 5.2, ranked again within each model (10 per model: 5 feature sets × untuned/tuned). Ties (equal to 3 decimals) share a rank.

#### Elastic net

| Rank | Tuning | Feature set | Test accuracy | CV accuracy |
|---|---|---|---|---|
| 1 | untuned | FA M4 | 0.763 | 0.733 |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.754 | 0.733 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.737 | 0.728 |
| 4 | untuned | FMM M4 | 0.729 | 0.718 |
| 4 | tuned | FA M4 | 0.729 | 0.725 |
| 6 | untuned | Raw (16 indicators) | 0.720 | 0.735 |
| 7 | tuned | FMM M4 | 0.712 | 0.730 |
| 7 | tuned | Raw (16 indicators) | 0.712 | 0.733 |
| 9 | untuned | PCA all (6 components) | 0.653 | 0.671 |
| 9 | tuned | PCA all (6 components) | 0.653 | 0.651 |

#### Random forest

| Rank | Tuning | Feature set | Test accuracy | CV accuracy |
|---|---|---|---|---|
| 1 | untuned | FA M4 | 0.788 | 0.736 |
| 1 | tuned | FA M4 | 0.788 | 0.739 |
| 3 | untuned | PCA vif (3 components + 9 raw) | 0.763 | 0.747 |
| 4 | tuned | PCA vif (3 components + 9 raw) | 0.754 | 0.747 |
| 5 | untuned | FMM M4 | 0.746 | 0.742 |
| 5 | tuned | FMM M4 | 0.746 | 0.745 |
| 5 | tuned | Raw (16 indicators) | 0.746 | 0.754 |
| 8 | untuned | Raw (16 indicators) | 0.729 | 0.759 |
| 9 | untuned | PCA all (6 components) | 0.695 | 0.679 |
| 9 | tuned | PCA all (6 components) | 0.695 | 0.676 |

#### XGBoost

| Rank | Tuning | Feature set | Test accuracy | CV accuracy |
|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.780 | 0.731 |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.771 | 0.729 |
| 3 | untuned | Raw (16 indicators) | 0.763 | 0.747 |
| 3 | tuned | FMM M4 | 0.763 | 0.725 |
| 5 | untuned | FA M4 | 0.754 | 0.733 |
| 5 | untuned | FMM M4 | 0.754 | 0.733 |
| 5 | tuned | FA M4 | 0.754 | 0.716 |
| 8 | tuned | Raw (16 indicators) | 0.746 | 0.737 |
| 9 | untuned | PCA all (6 components) | 0.737 | 0.639 |
| 10 | tuned | PCA all (6 components) | 0.636 | 0.628 |

#### KNN

| Rank | Tuning | Feature set | Test accuracy | CV accuracy |
|---|---|---|---|---|
| 1 | tuned | FMM M4 | 0.771 | 0.705 |
| 2 | tuned | Raw (16 indicators) | 0.763 | 0.739 |
| 3 | untuned | FA M4 | 0.754 | 0.651 |
| 4 | untuned | FMM M4 | 0.737 | 0.683 |
| 5 | tuned | PCA vif (3 components + 9 raw) | 0.729 | 0.733 |
| 6 | tuned | FA M4 | 0.720 | 0.706 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.712 | 0.658 |
| 7 | tuned | PCA all (6 components) | 0.712 | 0.679 |
| 9 | untuned | PCA all (6 components) | 0.695 | 0.622 |
| 9 | untuned | Raw (16 indicators) | 0.695 | 0.675 |

#### GPC

| Rank | Tuning | Feature set | Test accuracy | CV accuracy |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.771 | 0.698 |
| 2 | tuned | FMM M4 | 0.754 | 0.725 |
| 3 | untuned | PCA vif (3 components + 9 raw) | 0.746 | 0.701 |
| 3 | tuned | FA M4 | 0.746 | 0.718 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.746 | 0.721 |
| 6 | untuned | FA M4 | 0.737 | 0.716 |
| 7 | untuned | FMM M4 | 0.720 | 0.726 |
| 8 | untuned | PCA all (6 components) | 0.703 | 0.655 |
| 8 | tuned | PCA all (6 components) | 0.703 | 0.653 |
| 8 | tuned | Raw (16 indicators) | 0.703 | 0.721 |

## 6. Statistical tests on CV AUC (`NonInferiority_Tests.ipynb`)

CV AUC only (15 outer folds); the test set is not used. Only the same ML model is compared with itself (e.g. KNN on
FA M4 vs KNN on raw). Test: corrected resampled t-test on the 15 per-fold AUC differences,
$SE = \sqrt{(1/15 + 95/380)\, s_d^2}$, 14 df; the correction is needed because fold results are dependent
(Jafrasteh et al., 2025, p. 2). Margin $\delta = 0.05$ AUC (confirmed by the
adviser, 2026-12-07), the same absolute AUC margin as Kovacs et al. (2026, p. 3), who replaced one input of a fixed prediction
model within one fixed data set and argued that substantially smaller margins "would fall below the practical
resolution of the study"; 6.4 repeats step 2a with $\delta = 0.03$ and $0.02$. Holm within each model, separately for the non-inferiority tests (6) and the difference tests (7); verdicts
use the Holm-adjusted p-values, the CIs are unadjusted.

### 6.1 Step 1: tuning version per model

Mean CV AUC gain of tuning (tuned − untuned) over the 75 fold × feature-set pairs; tuned if $\ge 0.01$. No tuned vs
untuned difference is significant after Holm in any model.

| Model | Mean gain of tuning | Feature sets where tuning helps (of 5) | Version used in 6.2 |
|---|---|---|---|
| Elastic net | −0.004 | 2 | untuned |
| Random forest | −0.002 | 0 | untuned |
| XGBoost | −0.005 | 2 | untuned |
| KNN | +0.057 | 5 | tuned |
| GPC | +0.011 | 4 | tuned |

Which version had the higher mean CV AUC, per feature set (tuned − untuned in brackets; none significant after Holm):

| Model | raw | FA M4 | FMM M4 | PCA vif | PCA all | Version used in 6.2 |
|---|---|---|---|---|---|---|
| Elastic net | Tuned (+0.00042) | Untuned (−0.001) | Tuned (+0.001) | Untuned (−0.004) | Untuned (−0.013) | untuned |
| Random forest | Untuned (−0.003) | Tie (0.000) | Untuned (−0.001) | Untuned (−0.00002) | Untuned (−0.005) | untuned |
| XGBoost | Tuned (+0.004) | Untuned (−0.014) | Untuned (−0.003) | Untuned (−0.012) | Tuned (+0.001) | untuned |
| KNN | Tuned (+0.061) | Tuned (+0.065) | Tuned (+0.055) | Tuned (+0.071) | Tuned (+0.033) | tuned |
| GPC | Tuned (+0.025) | Tuned (+0.009) | Tuned (+0.010) | Tuned (+0.031) | Untuned (−0.019) | tuned |

### 6.2 Step 2: feature sets, in the chosen version

$\Delta = A - B$ in CV AUC (positive: A better). *Folds won by A*: the number of the 15 outer folds in which A had
the higher AUC. *Verdict*, Holm-adjusted: for the comparisons with raw, PCA vif and PCA all as defined in 6.3
(Superior, Non-inferior, Inconclusive or Inferior); for FA M4 vs FMM M4, Equivalent if the whole CI lies inside
$\pm\delta$, otherwise Inconclusive (no FA M4 vs FMM M4 difference is significant).

| Model | Comparison | CV AUC A | CV AUC B | $\Delta$ (A − B) | 95% CI | Folds won by A (of 15) | Verdict |
|---|---|---|---|---|---|---|---|
| Elastic net (untuned) | FA M4 vs raw | 0.779 | 0.782 | −0.003 | [−0.020, +0.014] | 6 | Non-inferior |
| Elastic net (untuned) | FMM M4 vs raw | 0.776 | 0.782 | −0.006 | [−0.024, +0.013] | 4 | Non-inferior |
| Elastic net (untuned) | FA M4 vs PCA vif | 0.779 | 0.777 | +0.002 | [−0.004, +0.007] | 10 | Non-inferior |
| Elastic net (untuned) | FMM M4 vs PCA vif | 0.776 | 0.777 | −0.001 | [−0.016, +0.014] | 7 | Non-inferior |
| Elastic net (untuned) | FA M4 vs PCA all | 0.779 | 0.688 | +0.091 | [+0.041, +0.140] | 15 | Superior |
| Elastic net (untuned) | FMM M4 vs PCA all | 0.776 | 0.688 | +0.088 | [+0.035, +0.141] | 14 | Superior |
| Elastic net (untuned) | FA M4 vs FMM M4 | 0.779 | 0.776 | +0.003 | [−0.011, +0.016] | 8 | Equivalent |
| Random forest (untuned) | FA M4 vs raw | 0.794 | 0.808 | −0.014 | [−0.031, +0.003] | 3 | Non-inferior |
| Random forest (untuned) | FMM M4 vs raw | 0.798 | 0.808 | −0.011 | [−0.038, +0.016] | 5 | Non-inferior |
| Random forest (untuned) | FA M4 vs PCA vif | 0.794 | 0.806 | −0.011 | [−0.041, +0.019] | 7 | Non-inferior |
| Random forest (untuned) | FMM M4 vs PCA vif | 0.798 | 0.806 | −0.008 | [−0.050, +0.034] | 7 | Non-inferior |
| Random forest (untuned) | FA M4 vs PCA all | 0.794 | 0.716 | +0.079 | [+0.025, +0.132] | 15 | Non-inferior |
| Random forest (untuned) | FMM M4 vs PCA all | 0.798 | 0.716 | +0.082 | [+0.018, +0.145] | 15 | Non-inferior |
| Random forest (untuned) | FA M4 vs FMM M4 | 0.794 | 0.798 | −0.003 | [−0.023, +0.017] | 6 | Equivalent |
| XGBoost (untuned) | FA M4 vs raw | 0.778 | 0.787 | −0.009 | [−0.038, +0.021] | 6 | Non-inferior |
| XGBoost (untuned) | FMM M4 vs raw | 0.784 | 0.787 | −0.003 | [−0.030, +0.024] | 8 | Non-inferior |
| XGBoost (untuned) | FA M4 vs PCA vif | 0.778 | 0.797 | −0.019 | [−0.060, +0.023] | 6 | Inconclusive |
| XGBoost (untuned) | FMM M4 vs PCA vif | 0.784 | 0.797 | −0.013 | [−0.047, +0.021] | 4 | Inconclusive |
| XGBoost (untuned) | FA M4 vs PCA all | 0.778 | 0.675 | +0.104 | [+0.040, +0.167] | 15 | Superior |
| XGBoost (untuned) | FMM M4 vs PCA all | 0.784 | 0.675 | +0.109 | [+0.046, +0.173] | 15 | Superior |
| XGBoost (untuned) | FA M4 vs FMM M4 | 0.778 | 0.784 | −0.006 | [−0.031, +0.019] | 5 | Equivalent |
| KNN (tuned) | FA M4 vs raw | 0.757 | 0.774 | −0.017 | [−0.055, +0.020] | 4 | Inconclusive |
| KNN (tuned) | FMM M4 vs raw | 0.764 | 0.774 | −0.010 | [−0.062, +0.041] | 6 | Inconclusive |
| KNN (tuned) | FA M4 vs PCA vif | 0.757 | 0.782 | −0.025 | [−0.075, +0.025] | 4 | Inconclusive |
| KNN (tuned) | FMM M4 vs PCA vif | 0.764 | 0.782 | −0.018 | [−0.068, +0.032] | 4 | Inconclusive |
| KNN (tuned) | FA M4 vs PCA all | 0.757 | 0.706 | +0.051 | [−0.002, +0.105] | 14 | Non-inferior |
| KNN (tuned) | FMM M4 vs PCA all | 0.764 | 0.706 | +0.058 | [+0.000, +0.116] | 14 | Non-inferior |
| KNN (tuned) | FA M4 vs FMM M4 | 0.757 | 0.764 | −0.007 | [−0.053, +0.039] | 7 | Inconclusive |
| GPC (tuned) | FA M4 vs raw | 0.776 | 0.787 | −0.011 | [−0.029, +0.008] | 5 | Non-inferior |
| GPC (tuned) | FMM M4 vs raw | 0.774 | 0.787 | −0.012 | [−0.032, +0.008] | 4 | Non-inferior |
| GPC (tuned) | FA M4 vs PCA vif | 0.776 | 0.787 | −0.011 | [−0.036, +0.013] | 5 | Non-inferior |
| GPC (tuned) | FMM M4 vs PCA vif | 0.774 | 0.787 | −0.013 | [−0.039, +0.013] | 5 | Non-inferior |
| GPC (tuned) | FA M4 vs PCA all | 0.776 | 0.673 | +0.102 | [+0.056, +0.149] | 15 | Superior |
| GPC (tuned) | FMM M4 vs PCA all | 0.774 | 0.673 | +0.101 | [+0.054, +0.148] | 15 | Superior |
| GPC (tuned) | FA M4 vs FMM M4 | 0.776 | 0.774 | +0.002 | [−0.006, +0.009] | 10 | Equivalent |

### 6.3 Verdicts at $\delta = 0.05$ (Holm-adjusted)

Each cell compares a latent feature set (A: FA M4 or FMM M4) with a comparison feature set (B: raw, PCA vif or PCA all)
within the same ML model.

- **Superior**: A is significantly better than B (two-sided difference test in favor of A); every Superior cell is
  also non-inferior.
- **Non-inferior**: A is not worse than B by more than $\delta$ (the non-inferiority test passes), but A is not
  significantly better.
- **Inconclusive**: neither could be shown; a loss larger than $\delta$ cannot be ruled out, and A is neither
  significantly better nor significantly worse than B.
- **Inferior**: A is significantly worse than B (two-sided difference test in favor of B). **None of the 30 cells is
  Inferior**, at this or any smaller margin.

| Model (version) | FA M4 vs raw | FMM M4 vs raw | FA M4 vs PCA vif | FMM M4 vs PCA vif | FA M4 vs PCA all | FMM M4 vs PCA all |
|---|---|---|---|---|---|---|
| Elastic net (untuned) | Non-inferior | Non-inferior | Non-inferior | Non-inferior | Superior | Superior |
| Random forest (untuned) | Non-inferior | Non-inferior | Non-inferior | Non-inferior | Non-inferior | Non-inferior |
| XGBoost (untuned) | Non-inferior | Non-inferior | Inconclusive | Inconclusive | Superior | Superior |
| KNN (tuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Non-inferior | Non-inferior |
| GPC (tuned) | Non-inferior | Non-inferior | Non-inferior | Non-inferior | Superior | Superior |

Against raw, both latent feature sets are non-inferior in four of the five models ($\Delta$ from $-0.003$ to $-0.014$, no
significant difference). Against PCA vif, non-inferior in elastic net, random forest and GPC. Against PCA all,
non-inferior in all five and significantly better in elastic net, XGBoost and GPC ($\Delta$ from $+0.088$ to $+0.109$).
KNN's inconclusive cells come from its wide CIs, not from large losses ($\Delta$ from $-0.010$ to $-0.025$). XGBoost FMM M4
vs PCA vif (CI lower bound $-0.047$) is inconclusive only after the Holm adjustment. FA M4 vs FMM M4: no significant
difference in any model; equivalent within $\pm 0.05$ in all models but KNN.

### 6.4 Sensitivity of step 2a to the margin: $\delta = 0.03$ and $\delta = 0.02$

$\delta = 0.05$ stays the main margin. Same comparisons, CIs and difference tests; only the non-inferiority test uses the
smaller margin, Holm-adjusted again within each model (`results/noninferiority_cv_delta_sensitivity.csv`).

$\delta = 0.03$:

| Model (version) | FA M4 vs raw | FMM M4 vs raw | FA M4 vs PCA vif | FMM M4 vs PCA vif | FA M4 vs PCA all | FMM M4 vs PCA all |
|---|---|---|---|---|---|---|
| Elastic net (untuned) | Non-inferior | Non-inferior | Non-inferior | Non-inferior | Superior | Superior |
| Random forest (untuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Non-inferior | Non-inferior |
| XGBoost (untuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Superior | Superior |
| KNN (tuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Non-inferior | Non-inferior |
| GPC (tuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Superior | Superior |

$\delta = 0.02$:

| Model (version) | FA M4 vs raw | FMM M4 vs raw | FA M4 vs PCA vif | FMM M4 vs PCA vif | FA M4 vs PCA all | FMM M4 vs PCA all |
|---|---|---|---|---|---|---|
| Elastic net (untuned) | Inconclusive | Inconclusive | Non-inferior | Inconclusive | Superior | Superior |
| Random forest (untuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Non-inferior | Non-inferior |
| XGBoost (untuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Superior | Superior |
| KNN (tuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Inconclusive |
| GPC (tuned) | Inconclusive | Inconclusive | Inconclusive | Inconclusive | Superior | Superior |

Against raw and PCA vif, non-inferiority holds at $\delta = 0.03$ only in the elastic net, the model with the narrowest
CIs; at $\delta = 0.02$ only elastic-net FA M4 vs PCA vif remains. In the other models the CI lower bounds lie between
$-0.029$ and $-0.075$, so a loss of 0.02–0.03 cannot be ruled out with 15 folds. Against PCA all the verdicts barely
move; only KNN drops to Inconclusive at $\delta = 0.02$. This matches the resolution argument of Kovacs et al. (2026,
p. 3). FA M4 vs FMM M4 stay equivalent within $\pm 0.03$ in elastic net, random forest and GPC, and within $\pm 0.02$ in
elastic net and GPC.

## 7. Readings moved from the model notebooks (2026-12-06)

On 2026-12-06 each model notebook's markdown was cut back to its own results (`Changes.md`, section 8). Their
readings that compared feature sets or models are kept here verbatim. They were written before section 6 existed:
where they say the margin or the test is "still to be set", section 6 now gives it ($\delta = 0.05$, corrected
t-test, Holm). Numbers come from the notebooks' outputs.

### FA-M4 readings moved out of the notebooks (verbatim)

#### Random forest, FA-M4: permutation importance of each Factor score vs grouped permutation importance of its raw doublet (raw OOB forest), tuned forests, same 15 folds (from `ML_FA_M4_RandomForest`, section 10)
| Factor score | Raw doublet | Factor score (mean ± SD) | Raw doublet (mean ± SD) | Difference (mean ± SD) |
|---|---|---|---|---|
| FA_Prostate | tPSA + fPSA | 0.177 ± 0.032 | 0.202 ± 0.044 | −0.025 ± 0.023 |
| FA_Erythroid | RBC + HGB | 0.021 ± 0.010 | 0.032 ± 0.013 | −0.011 ± 0.014 |
| FA_Hepatic | ALT + AST | 0.006 ± 0.008 | 0.008 ± 0.009 | −0.002 ± 0.010 |
| FA_Leukocyte | PMN + MONOC | 0.005 ± 0.009 | 0.005 ± 0.009 | −0.001 ± 0.012 |

#### From `ML_FA_M4_XGBoost` (section "What this shows", moved 2026-12-06)

- **Against raw features (same XGBoost, paired).** AUC FA-M4 − raw: untuned −0.009 ± 0.025 (FA-M4 higher in 6 of 15
   folds; repeat means +0.002 to −0.017), tuned −0.027 ± 0.038 (6 of 15; −0.021 to −0.035). The untuned difference is
   about 0.01 AUC, well inside the fold-to-fold SD; the tuned difference is larger because tuning hurt FA-M4 but not
   raw. Whether either is non-inferior depends on the margin, still to be set.
- **Against the random forest and the elastic net (same FA-M4 features, paired).** XGBoost is below the random forest
   (AUC −0.016 ± 0.015 untuned, better in 2 of 15 folds; −0.030 ± 0.031 tuned, 1 of 15) and about equal to the elastic
   net (−0.000 / −0.013). Test AUC: random forest 0.846, elastic net 0.773 / 0.779.

#### From `ML_FA_M4_KNN` (section "What this shows", moved 2026-12-06)

- **Against raw features (same KNN, paired).** AUC FA-M4 − raw: untuned −0.022 ± 0.048 (FA-M4 higher in 5 of 15
   folds), tuned −0.017 ± 0.031 (4 of 15; repeat means −0.016 to −0.018). One score per construct did not help the
   distance-based model: FA-M4 loses about as much with KNN as with the random forest (−0.011 to −0.014). Whether it
   is non-inferior depends on the margin, still to be set.
- **Against the other models (same FA-M4 features, paired).** Tuned KNN is below the random forest (AUC
   −0.037 ± 0.043, better in 4 of 15 folds) and the elastic net (−0.020 ± 0.032, 4 of 15) and about equal to XGBoost
   (−0.007 ± 0.049, 6 of 15). Test AUC: random forest 0.846, elastic net 0.773 / 0.779, XGBoost 0.832 / 0.833.

#### From `ML_FA_M4_GPC` (section "What this shows", moved 2026-12-06)

- **Against raw features (same GPC, paired).** AUC FA-M4 − raw: **untuned +0.006 ± 0.021** (FA-M4 higher in 9 of 15
   folds; Brier lower in all 15, MCC +0.036), **tuned −0.011 ± 0.015** (5 of 15; repeat means −0.004 to −0.016).
   Untuned GPC is the first model in which FA-M4 matches or beats raw features in CV: its kernel weighs every column
   equally, so one score per doublet removes the double-counting. The tuned kernel already removes it on raw features
   through ARD (section 10 of `ML_raw_GPC`), so the Factor scores add nothing there, and FA-M4 loses about as much as
   with the random forest (−0.011). Whether this is non-inferior depends on the margin, still to be set.
- **Against the other models (same FA-M4 features, paired, tuned).** GPC is level with the elastic net (AUC
   −0.002 ± 0.023, higher in 6 of 15 folds) and XGBoost (+0.012 ± 0.040, 9 of 15), above KNN (+0.019 ± 0.034, 11 of
   15) and below the random forest (−0.019 ± 0.037, 4 of 15). Test AUC: random forest 0.846, elastic net 0.779,
   XGBoost 0.833, KNN 0.807.
- **Factor score vs raw doublet.** FA_Prostate carries most of the tPSA + fPSA pair's importance in raw GPC (0.192 vs
   0.211 grouped, difference −0.019 ± 0.016); FA_Erythroid, FA_Hepatic and FA_Leukocyte are within 0.002 of their raw
   doublets, all near zero except FA_Erythroid (0.012).
- (XGBoost, FA-M4) Tuning: the tuned model is worse than the untuned one on FA-M4 (AUC −0.014) but not on raw; importance: FA_Prostate carries most of the raw tPSA + fPSA pair's importance (0.172 vs 0.195 grouped in raw XGBoost, difference −0.023 ± 0.027); the other three factor scores are within 0.004 of their raw doublets.
- (KNN, FA-M4) No distance dominates on FA-M4 (Manhattan 8 folds, Euclidean 6, Minkowski 1), unlike raw (Manhattan 14 of 15); k = 75 (grid edge) in 13 of 15 folds. FA_Prostate carries most of the tPSA + fPSA pair's importance in raw KNN (0.158 vs 0.176 grouped, −0.018 ± 0.039); all four factor scores are 0.010–0.018 below their raw doublets.
- (GPC, FA-M4) Fitting the kernel raised AUC by +0.009 on FA-M4 vs +0.025 on raw.


### FMM-M4 XGBoost / KNN / GPC readings moved out of the notebooks (verbatim)

- *ML_FMM_M4_XGBoost:* 4. **Against raw features (same XGBoost, paired).** AUC FMM-M4 − raw: untuned −0.003 ± 0.022 (FMM-M4 higher in 8 of 15 folds; repeat means −0.012 to +0.005), tuned −0.010 ± 0.025 (6 of 15; −0.017 to −0.006). Both differences are small against the fold-to-fold SD and smaller than FA-M4's (−0.009 / −0.027). Whether either is non-inferior depends on the margin, still to be set.
- *ML_FMM_M4_XGBoost:* 7. **Against the random forest and the elastic net (same FMM-M4 features, paired).** XGBoost is below the random forest (AUC −0.013 ± 0.027 untuned, better in 5 of 15 folds; −0.016 ± 0.028 tuned, 4 of 15) and about equal to the elastic net (+0.008 / +0.004). Test AUC: random forest 0.820 / 0.821, elastic net 0.759 / 0.765.
- *ML_FMM_M4_XGBoost, test AUC of raw XGBoost:* ; raw XGBoost 0.835 / 0.861.
- *ML_FMM_M4_XGBoost, factor vs doublet:* FMM_Prostate carries most of the raw tPSA + fPSA pair's importance, but less than FA_Prostate did (0.146 vs 0.195 grouped in raw XGBoost, difference −0.049 ± 0.036); the other three factor scores are within 0.006 of their raw doublets.
- *ML_FMM_M4_KNN:* 4. **Against raw features (same KNN, paired).** AUC FMM-M4 − raw: untuned −0.005 ± 0.042 (FMM-M4 higher in 5 of 15 folds, equal in 1), tuned −0.010 ± 0.043 (6 of 15; repeat means +0.017 to −0.034). The loss is smaller than FA-M4's (−0.022 / −0.017) and small against the fold-to-fold SD; the Brier score is about equal (−0.003). Whether it is non-inferior depends on the margin, still to be set.
- *ML_FMM_M4_KNN:* 7. **Against the other models (same FMM-M4 features, paired).** Tuned KNN is below the random forest (AUC −0.033 ± 0.055, better in 4 of 15 folds) and about equal to the elastic net (−0.013 ± 0.046, 8 of 15) and XGBoost (−0.017 ± 0.058, 7 of 15). Test AUC: random forest 0.820 / 0.821, elastic net 0.759 / 0.765, XGBoost 0.843 / 0.832.
- *ML_FMM_M4_KNN, p_class2 vs XGBoost:* , far more than in XGBoost, 0.013)
- *ML_FMM_M4_KNN, test AUC of raw KNN:* ; raw KNN 0.797 / 0.819.
- *ML_FMM_M4_KNN, factor vs doublet:* FMM_Prostate carries clearly less than the raw tPSA + fPSA pair in raw KNN (0.105 vs 0.176 grouped, difference −0.071 ± 0.045); part of the PSA-related signal appears to move to $p_{\text{class2}}$. The other three factor scores are 0.007–0.009 below their raw doublets.
- *ML_FMM_M4_GPC:* 4. **Against raw features (same GPC, paired).** AUC FMM-M4 − raw: **untuned +0.003 ± 0.019** (FMM-M4 higher in 8 of 15 folds; Brier lower in all 15, MCC +0.054, higher in 12 of 15), **tuned −0.012 ± 0.017** (4 of 15; repeat means −0.004 to −0.018). As with FA-M4, one score per doublet helps the untuned kernel, which weighs every column equally, and adds nothing once ARD can down-weight a redundant partner itself. Whether this is non-inferior depends on the margin, still to be set.
- *ML_FMM_M4_GPC:* 7. **Against the other models (same FMM-M4 features, paired, tuned).** GPC is level with the elastic net (AUC −0.003 ± 0.024, higher in 8 of 15 folds), XGBoost (−0.007 ± 0.037, 7 of 15) and KNN (+0.010 ± 0.046, 6 of 15) and below the random forest (−0.023 ± 0.039, 5 of 15). Test AUC: random forest 0.821, elastic net 0.765, XGBoost 0.832, KNN 0.802.
- *ML_FMM_M4_GPC:* 9. **Factor score vs raw doublet.** FMM_Prostate carries most of the tPSA + fPSA pair's importance in raw GPC (0.194 vs 0.211 grouped, difference −0.017 ± 0.015); FMM_Erythroid, FMM_Hepatic and FMM_Leukocyte are within 0.002 of their raw doublets, all near zero except FMM_Erythroid (0.010).
- *ML_FMM_M4_GPC, tuning gain on raw:* ; raw: +0.025)
- *ML_FMM_M4_GPC, test AUC of raw GPC:* ; raw GPC 0.789 / 0.791.


### PCA-all XGBoost / KNN / GPC / random forest readings moved out of the notebooks (verbatim)

#### ML_PCA_all_XGBoost.ipynb

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.675 ± 0.048, tuned 0.676 ± 0.055 (raw 0.787 / 0.791, FA-M4 0.778 / 0.764, FMM-M4 0.784 / 0.781) |
| CV MCC, Brier | MCC 0.265 (untuned) and 0.240 (tuned); Brier 0.267 and 0.233 |
| Tuning | the default won the inner CV in 1 of 15 folds; dropout (DART) chosen in 7 of 15; depth, learning rate and number of trees vary from fold to fold; tuned and untuned AUC equal (0.676 vs 0.675) |
| Against raw features (same folds and models) | AUC −0.112 (untuned, SD 0.043) and −0.115 (tuned, SD 0.061); PCA higher in **0 of 15** folds for both |
| FA-M4 − PCA (paired) | AUC +0.104 (untuned, 15 of 15 folds) and +0.088 (tuned, 13 of 15); Brier lower with FA-M4 in 15 and 13 of 15 |
| FMM-M4 − PCA (paired) | AUC +0.109 (untuned) and +0.105 (tuned), FMM-M4 higher in **15 of 15** folds for both; Brier lower in 15 of 15 |
| Against the other models (same PCA features) | XGBoost below the random forest (AUC −0.041 untuned, −0.036 tuned; higher in 0 and 1 of 15 folds) and level with the elastic net (−0.013 and +0.001) |
| Importance (tuned, 15 folds) | PC1 first for permutation (0.076), SHAP (0.102) and gain (0.227); the other five components close together and in a different order for each method; the fold-to-fold agreement of the rankings is low (Spearman 0.36–0.55) |
| Test set (118 patients) | AUC 0.735 [0.631, 0.824] untuned, 0.701 [0.596, 0.786] tuned; raw XGBoost 0.835–0.861, FA-M4 0.832–0.833, FMM-M4 0.832–0.843, random forest on PCA 0.750 |

**Reading.** XGBoost loses the most of all models with PCA: about 0.11 CV AUC against the raw indicators, in every
fold, while the Factor scores lose 0.009–0.027 (FA-M4) and 0.003–0.010 (FMM-M4) against raw with the same model. FA-M4
and FMM-M4 are higher than PCA in 13–15 of 15 folds, by about 0.09–0.11 AUC, and the test set shows the same gap
(0.83–0.84 against 0.70–0.74; with 118 patients the confidence intervals still overlap). As with the random forest and the
elastic net, the reason is in the loadings (section 10): PC1, the most important component for every method, mixes
the red-cell indicators (RBC, HGB, +0.82 and +0.81) with tPSA and fPSA (−0.56, −0.54), and the PSA signal is spread
over PC1, PC3 and PC4, so a tree has to split on several mixed components to recover what one PSA column gives it
directly. PV keeps only 33% of its variance in the six components. Tuning does not help on six features (the default
setting and the tuned one give the same mean AUC); the tuned model's lower Brier (0.233 vs 0.267) comes from less
extreme probabilities, not from better ranking. Descriptive: the margin and the statistical test are still to be set.
#### ML_PCA_all_KNN.ipynb

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.672 ± 0.054, tuned 0.706 ± 0.040 (raw 0.713 / 0.774, FA-M4 0.692 / 0.757, FMM-M4 0.709 / 0.764) |
| CV MCC | 0.235 (untuned) and 0.341 (tuned) |
| Tuning | the default (k = 5, uniform vote, Euclidean) never won the inner CV (0 of 15 folds); distance-weighted vote chosen in all 15; k = 75 in 8 folds, k = 5 or 11 in the other 7; the distance (p = 1, 2, 3) changes from fold to fold with near-equal inner AUCs; final model k = 75, distance-weighted, Manhattan |
| Against raw features (same folds and models) | AUC −0.041 (untuned, SD 0.040; PCA higher in 2 of 15 folds) and −0.069 (tuned, SD 0.032; **0 of 15**) |
| FA-M4 − PCA (paired) | AUC +0.019 (untuned, 10 of 15 folds) and +0.051 (tuned, 14 of 15) |
| FMM-M4 − PCA (paired) | AUC +0.036 (untuned) and +0.058 (tuned), FMM-M4 higher in 14 of 15 folds for both; Brier lower in 12 and 14 of 15 |
| Against the other models (same PCA features) | tuned KNN level with the random forest (AUC −0.006, higher in 6 of 15 folds) and above the elastic net (+0.030) and XGBoost (+0.030) |
| Importance (tuned, 15 folds) | PC1 first for permutation (0.083) and SHAP (0.067); the other components close together; permutation rankings change a lot from fold to fold (Spearman 0.07), SHAP rankings less (0.54) |
| Test set (118 patients) | AUC 0.719 [0.620, 0.803] untuned, 0.736 [0.629, 0.824] tuned; raw KNN 0.797–0.819, FA-M4 0.792–0.807, FMM-M4 0.752–0.802 |
| 95%-sensitivity threshold, test | untuned KNN's threshold is 0 (it has only six possible probabilities), so every patient is called malignant: sensitivity 1.000, specificity 0.000 |

**Reading.** KNN loses the least of the tree and kernel models with PCA (−0.04 to −0.07 CV AUC against raw), but FA-M4
and FMM-M4 still beat PCA, by 0.02–0.06, in 10–14 of 15 folds, and on the test set (0.79–0.81 for tuned FA-M4 and
FMM-M4 against 0.74). KNN gives each of the six standardized components the same weight in the distance, whatever
its eigenvalue, so PC5 and PC6 (small components mostly made of PLT, GLU, CRE and LYMPH) count as much as PC1; the
distance-weighted vote with many neighbors (k = 75) is how the tuned model smooths out that noise, and it gains
0.034 AUC over the default. The component that carries the signal, PC1, again mixes the red cells with tPSA and fPSA
(section 10). Descriptive: the margin and the statistical test are still to be set.
#### ML_PCA_all_GPC.ipynb

Updated 2026-12-07 after the GPC rerun with the default kernel in the tuned search (only the tuned rows changed;
before: tuned CV AUC 0.669 ± 0.040, test 0.641).

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.692 ± 0.043, tuned 0.673 ± 0.043 (raw 0.762 / 0.787, FA-M4 0.767 / 0.776, FMM-M4 0.764 / 0.774) |
| CV MCC | untuned 0.291, tuned 0.282 |
| Tuning | the default kernel won 8 of 15 folds, RBF-ARD 4, Matérn-ARD 3; tuned − untuned AUC −0.019 (in the 7 folds an ARD kernel won, it scored below the default in 6); final model: the default kernel, so the final tuned model is the untuned one |
| Against raw features (same folds and models) | AUC −0.070 (untuned, SD 0.040) and −0.113 (tuned, SD 0.042); PCA higher in **0 of 15** folds for both; untuned Brier slightly better with PCA (−0.016, 14 of 15 folds) |
| FA-M4 − PCA (paired) | AUC +0.075 (untuned) and +0.102 (tuned), FA-M4 higher in **15 of 15** folds for both |
| FMM-M4 − PCA (paired) | AUC +0.072 (untuned) and +0.101 (tuned), FMM-M4 higher in **15 of 15** folds for both |
| Against the other models (same PCA features) | GPC below the random forest (AUC −0.024 untuned, −0.038 tuned), level with the elastic net (+0.004 / −0.002) and XGBoost (+0.017 / −0.003); untuned GPC above untuned KNN (+0.020), tuned GPC below tuned KNN (−0.032) |
| Importance (tuned; ARD from the 7 folds with an ARD kernel, permutation from all 15) | PC1 first for ARD relevance (0.39) and permutation (0.074); the rest small and unstable (PC4 at the length-scale bound in 2 of the 7 folds, PC5 in 1); ARD and permutation rankings agree moderately (Spearman 0.47) |
| Test set (118 patients) | AUC 0.715 [0.611, 0.809] for both (same final model); raw GPC 0.789–0.791, FA-M4 0.778–0.785, FMM-M4 0.756–0.784; at 95% sensitivity the specificity is 0.119 |

**Reading.** GPC on PCA follows the other four models: about −0.07 to −0.11 CV AUC against the raw indicators, and
FA-M4 and FMM-M4 above PCA in every fold, by 0.07–0.11. ARD does not rescue PCA (the inner CV prefers the fixed default kernel in 8 of 15 folds and for the final model): it was meant to down-weight
redundant columns, but the components are already uncorrelated, and the information GPC needs (PSA, PV) is mixed
with other indicators inside PC1, PC3 and PC4 (section 10) or largely lost (PV keeps 33% of its variance), so no
length scale can separate it again. On six features the extra length scales mainly add noise (tuned below untuned
in CV). Descriptive: the margin and the statistical test are still to be set.
#### ML_PCA_all_RandomForest.ipynb

1. **Tuning rule.** The default was kept in 7 of 15 outer folds; for the final model (all development patients) the
   default was kept (the OOB winner was the default itself). Tuned − untuned AUC −0.005 ± 0.009: tuning adds nothing.
2. **Cross-validation (15 folds, mean ± SD).** Untuned AUC 0.716 ± 0.045, MCC 0.339 ± 0.083; tuned AUC 0.711 ± 0.044,
   MCC 0.337 ± 0.074. Brier 0.207 and 0.209.
3. **Test set (n = 118, 95% CI from 1,000 stratified bootstrap resamples).** Both forests are the same model (default
   kept): AUC 0.750 [0.648, 0.835], MCC 0.376 [0.194, 0.549]. At the 95%-sensitivity threshold: sensitivity 0.922,
   specificity 0.224, 4 cancers missed.
4. **Against raw features (same forests, same folds, paired).** CV AUC PCA − raw: untuned −0.092 ± 0.036, tuned
   −0.094 ± 0.042; PCA is lower in **all 15 folds** (worst −0.214, best −0.040). Test AUC 0.750 vs raw 0.822 / 0.844.
5. **FA-M4 and FMM-M4 against PCA (paired; the thesis question).** CV AUC FA-M4 − PCA: untuned +0.079 ± 0.045, tuned
   +0.083 ± 0.050; FMM-M4 − PCA: +0.082 ± 0.053 and +0.086 ± 0.054. Both factor-model feature sets are higher in **all
   15 folds** (smallest difference +0.009), with lower Brier in all 15 and higher specificity at 95% sensitivity in
   13–14. Test AUC: FA-M4 0.846, FMM-M4 0.820–0.821, PCA 0.750. Descriptive: the margin and the test are still to be
   set, but the difference is several times the fold-to-fold SD.
6. **Importance (tuned forest, mean over 15 folds).** Permutation: PC1 (0.093), then PC2 (0.050), PC6 (0.042), PC3
   (0.041). SHAP ranks PC1 first as well; MDI spreads almost evenly (0.15–0.22). Section 10: PC1 is mainly RBC and HGB
   (loadings +0.82, +0.81) with tPSA and fPSA in the opposite direction (−0.56, −0.54); tPSA and fPSA also load on
   PC3 and PC4. **The PSA information is split over several components** and mixed with the red cells and the liver
   enzymes, whereas FA-M4 keeps it in one Factor score (FA_Prostate, the top feature there).
7. **PV and Age are poorly kept.** The six components keep 33% of PV's variance and 41% of Age's, and PV was the
   second most important raw feature in the FA-M4 forest. Together with point 6 this is the likely reason for the
   gap: PCA keeps the directions of largest variance (the blood counts), not the directions that predict cancer.
8. **Direction of the effects is not stable across folds.** Only PC3 has the same SHAP direction in all 15 folds; PC1
   and PC6 in 14 (one fold's component points the other way: `PCA_all.ipynb`, section 5, sign flips), PC4 in 8 and PC5
   in 11. A component's meaning can change slightly between folds (sign flips, and PC5/PC6 swap in one fold), which
   makes PCA features harder to interpret than the Factor scores.

### PCA-vif readings moved out of the notebooks (verbatim)

#### ML_PCA_vif_XGBoost.ipynb

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.797 ± 0.042, tuned 0.785 ± 0.045 (raw 0.787 / 0.791, FA-M4 0.778 / 0.764, FMM-M4 0.784 / 0.781) |
| CV MCC, Brier | MCC 0.449 for both; Brier 0.196 (untuned) and 0.185 (tuned) |
| Tuning | the default never won the inner CV (0 of 15 folds); dropout (DART) chosen in 11 of 15; depth, learning rate and number of trees vary from fold to fold; tuned − untuned AUC −0.012 ± 0.034 (tuned higher in 7 of 15) |
| Against raw features (same folds and models) | AUC +0.010 (untuned, SD 0.029; PCA-vif higher in 10 of 15 folds) and −0.006 (tuned, SD 0.027; 7 of 15) |
| FA-M4 − PCA-vif (paired) | AUC −0.019 (untuned, SD 0.034; FA-M4 higher in 6 of 15 folds) and −0.021 (tuned, SD 0.037; 5 of 15) |
| FMM-M4 − PCA-vif (paired) | AUC −0.013 (untuned, SD 0.028; 4 of 15) and −0.004 (tuned, SD 0.031; 9 of 15) |
| PCA-all − PCA-vif (paired) | AUC −0.122 (untuned) and −0.109 (tuned); PCA-all lower in **15 of 15** folds for both |
| Against the other models (same PCA-vif features) | XGBoost below the random forest (AUC −0.008 untuned, −0.021 tuned; higher in 4 and 3 of 15 folds) and above the elastic net (+0.020 and +0.012; 12 and 11 of 15) |
| Importance (tuned, 15 folds) | PC1 first for permutation (0.129), SHAP (0.143) and gain (0.123); then PC3 and PV (permutation 0.073 each), PC2, Age; fold-to-fold agreement of the rankings 0.73–0.87 (Spearman); PC1, PC2, PC3, PV, Age, BMI, AST and CRE have the same SHAP direction in all 15 folds |
| Test set (118 patients) | AUC 0.825 [0.739, 0.897] (untuned) and 0.825 [0.742, 0.901] (tuned); MCC 0.532 and 0.548; at 95% sensitivity specificity 0.388 / 0.313, 5 cancers missed; raw 0.835 / 0.861, FA-M4 0.832 / 0.833, FMM-M4 0.843 / 0.832, PCA-all 0.735 / 0.701 |

**Reading.** With boosted trees PCA-vif is level with raw features and slightly above the Factor scores in CV
(FA-M4 −0.019 to −0.021, FMM-M4 −0.004 to −0.013), each difference within one fold-to-fold SD; on the test set the
order is reversed (FA-M4 and FMM-M4 0.832–0.843 against 0.825), again within the CIs. PCA-all is about 0.11–0.12
lower in every fold. PC1 is mainly RBC and HGB (+0.81, +0.80) against tPSA and fPSA (−0.69, −0.65); PC2 is WBC and PMN (+0.90, +0.88); PC3 is fPSA, tPSA and HGB (+0.56, +0.53, +0.52). The nine indicators outside the VIF subset, PV and Age among them, enter unchanged. The importance pattern is the forest's: PC1, PC3 and PV carry most of the signal.
Descriptive: the margin and the statistical test are still to be set.
#### ML_PCA_vif_KNN.ipynb

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.711 ± 0.053, tuned 0.782 ± 0.036 (raw 0.713 / 0.774, FA-M4 0.692 / 0.757, FMM-M4 0.709 / 0.764) |
| CV MCC | 0.307 (untuned) and 0.452 (tuned) |
| Tuning | the default (k = 5, uniform vote, Euclidean) never won the inner CV (0 of 15 folds); distance-weighted vote chosen in all 15; k = 75 in 11 folds; Manhattan distance in 14; tuned − untuned AUC +0.071 ± 0.046 (tuned higher in 14 of 15); final model k = 75, distance-weighted, Manhattan |
| Against raw features (same folds and models) | AUC −0.002 (untuned, SD 0.033; PCA-vif higher in 9 of 15 folds) and +0.008 (tuned, SD 0.033; 8 of 15) |
| FA-M4 − PCA-vif (paired) | AUC −0.019 (untuned, SD 0.034; FA-M4 higher in 3 of 15 folds) and −0.025 (tuned, SD 0.041; 4 of 15) |
| FMM-M4 − PCA-vif (paired) | AUC −0.002 (untuned, SD 0.030; 7 of 15) and −0.018 (tuned, SD 0.042; 4 of 15); tuned Brier lower with FMM-M4 in 12 of 15 |
| PCA-all − PCA-vif (paired) | AUC −0.039 (untuned) and −0.076 (tuned); PCA-all lower in **15 of 15** folds for both |
| Against the other models (same PCA-vif features) | tuned KNN below the random forest (AUC −0.023, higher in 4 of 15 folds), level with the elastic net (+0.009) and XGBoost (−0.003) |
| Importance (tuned, 15 folds) | PC1 first for permutation (0.116) and SHAP (0.050), then PV, PC3, PC2, Age; permutation rankings change more from fold to fold (Spearman 0.60) than SHAP rankings (0.80) |
| Test set (118 patients) | AUC 0.735 [0.640, 0.823] (untuned) and 0.803 [0.711, 0.879] (tuned); MCC 0.409 and 0.447; at 95% sensitivity specificity 0.209 / 0.328, 5 and 6 cancers missed; raw 0.797 / 0.819, FA-M4 0.792 / 0.807, FMM-M4 0.752 / 0.802, PCA-all 0.719 / 0.736 |

**Reading.** KNN shows the largest gap in favor of PCA-vif over the Factor scores in CV (FA-M4 −0.019 to −0.025,
FMM-M4 −0.002 to −0.018), still within one fold-to-fold SD; on the test set the tuned models are level (0.802–0.807
against 0.803). PCA-all is 0.04–0.08 lower in every fold. PC1 is mainly RBC and HGB (+0.81, +0.80) against tPSA and fPSA (−0.69, −0.65); PC2 is WBC and PMN (+0.90, +0.88); PC3 is fPSA, tPSA and HGB (+0.56, +0.53, +0.52). The nine indicators outside the VIF subset, PV and Age among them, enter unchanged. Descriptive: the margin and the statistical test are still to be set.
#### ML_PCA_vif_GPC.ipynb

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.756 ± 0.049, tuned 0.787 ± 0.030 (raw 0.762 / 0.787, FA-M4 0.767 / 0.776, FMM-M4 0.764 / 0.774) |
| CV MCC | untuned 0.384, tuned 0.427 |
| Tuning | Matérn-ARD chosen in 11 of 15 folds, RBF-ARD in 4, with inner AUCs within 0.022 of each other; tuned − untuned AUC +0.031 ± 0.039 (tuned higher in 12 of 15); final model Matérn-ARD |
| Against raw features (same folds and models) | AUC −0.005 (untuned, SD 0.019; PCA-vif higher in 6 of 15 folds) and +0.001 (tuned, SD 0.020; 9 of 15); untuned Brier slightly lower with PCA-vif (−0.006, 15 of 15 folds) |
| FA-M4 − PCA-vif (paired) | AUC +0.011 (untuned, SD 0.014; FA-M4 higher in 11 of 15 folds) and −0.011 (tuned, SD 0.020; 5 of 15) |
| FMM-M4 − PCA-vif (paired) | AUC +0.008 (untuned, SD 0.013; 11 of 15) and −0.013 (tuned, SD 0.021; 5 of 15) |
| PCA-all − PCA-vif (paired) | AUC −0.064 (untuned) and −0.118 (tuned); PCA-all lower in **15 of 15** folds for both |
| Against the other models (same PCA-vif features) | tuned GPC below the random forest (AUC −0.018, higher in 3 of 15 folds), above the elastic net (+0.014, 11 of 15), level with XGBoost (+0.002) |
| Importance (tuned, 15 folds) | ARD relevance: PC3 (0.42), PC1 (0.33), PV (0.27), PC2 (0.20), Age (0.18); ALT, GLU, PLT and MONOC switched off (length scale at the bound) in 15, 13, 11 and 12 of 15 folds; permutation: PC1 (0.118), PC3 (0.090), PV (0.087); ARD and permutation agree (Spearman 0.85) |
| Test set (118 patients) | AUC 0.758 [0.657, 0.848] (untuned) and 0.774 [0.681, 0.853] (tuned); MCC 0.477 and 0.478; at 95% sensitivity specificity 0.194 / 0.328, 6 cancers missed; raw 0.789 / 0.791, FA-M4 0.778 / 0.785, FMM-M4 0.756 / 0.784, PCA-all 0.715 / 0.641 |

**Reading.** The direction of the Factor-score difference depends on the kernel: with the fixed RBF kernel FA-M4
and FMM-M4 are above PCA-vif in 11 of 15 folds (+0.008 to +0.011), with the ARD kernels below in 10 of 15 (−0.011
to −0.013); all differences are within one fold-to-fold SD. ARD on 12 features can weight PV and Age separately
and switch off the uninformative indicators, which the fixed kernel cannot. PCA-all is 0.06–0.12 lower in every
fold. PC1 is mainly RBC and HGB (+0.81, +0.80) against tPSA and fPSA (−0.69, −0.65); PC2 is WBC and PMN (+0.90, +0.88); PC3 is fPSA, tPSA and HGB (+0.56, +0.53, +0.52). The nine indicators outside the VIF subset, PV and Age among them, enter unchanged. Descriptive: the margin and the statistical test are still to be set.
#### ML_PCA_vif_RandomForest.ipynb

1. **Tuning rule.** The default was kept in 9 of 15 outer folds; for the final model (all development patients) the
   OOB winner (entropy, √p features) was adopted (gap 0.0099 > 1 SE 0.0062). Tuned − untuned AUC −0.000 ± 0.003:
   tuning adds nothing.
2. **Cross-validation (15 folds, mean ± SD).** Untuned AUC 0.806 ± 0.045, MCC 0.482 ± 0.072; tuned AUC 0.806 ± 0.046,
   MCC 0.481 ± 0.087. Brier 0.178 and 0.177.
3. **Test set (n = 118, 95% CI from 1,000 stratified bootstrap resamples).** AUC 0.808 [0.720, 0.887] (untuned) and
   0.810 [0.723, 0.887] (tuned); MCC 0.517 and 0.497. At the 95%-sensitivity threshold: sensitivity 0.882,
   specificity 0.254 / 0.328, 6 cancers missed.
4. **Against raw features (same forests, same folds, paired).** CV AUC PCA-vif − raw: untuned −0.003 ± 0.025, tuned
   0.000 ± 0.027; PCA-vif higher in 9 of 15 folds for both. **Compressing the seven high-VIF indicators costs
   nothing** with a forest. Test AUC 0.808 / 0.810 vs raw 0.822 / 0.844.
5. **FA-M4 and FMM-M4 against PCA-vif (paired; the thesis question).** CV AUC FA-M4 − PCA-vif: −0.011 ± 0.025
   (untuned) and −0.011 ± 0.027 (tuned), FA-M4 higher in 7 of 15 folds; FMM-M4 − PCA-vif: −0.008 ± 0.034 and
   −0.009 ± 0.032, higher in 7 of 15. Brier differences ≤ 0.002. The factor-model feature sets are level with
   PCA-vif, slightly below on average, the difference well inside the fold-to-fold SD. Test AUC: FA-M4 0.846,
   FMM-M4 0.820–0.821, PCA-vif 0.808–0.810. Descriptive: the margin and the test are still to be set.
6. **Against PCA-all.** PCA-all − PCA-vif: AUC −0.090 ± 0.040 (untuned) and −0.094 ± 0.045 (tuned), PCA-all lower in
   **all 15 folds**; test AUC 0.750. Restricting PCA to the collinear indicators removes the whole PCA-all loss.
7. **Importance (tuned forest, mean over 15 folds).** Permutation: PC1 (0.128), PC3 (0.075), PV (0.066), PC2
   (0.019), then Age (0.010); SHAP and MDI give the same top four. Section 10: PC1 is mainly RBC and HGB (+0.81, +0.80) against tPSA and fPSA (−0.69, −0.65); PC2 is WBC and PMN (+0.90, +0.88); PC3 is fPSA, tPSA and HGB (+0.56, +0.53, +0.52). The nine indicators outside the VIF subset, PV and Age among them, enter unchanged. PV, which kept only 33% of
   its variance in PCA-all, is the third feature here (second in the FA-M4 forest).
8. **Directions are stable.** PC1 (lower risk), PC2 and PC3 (higher risk), PV (lower risk), Age and BMI (higher risk)
   have the same SHAP direction in all 15 folds. The seven-indicator PCA is the same in every fold (variance kept
   0.833–0.847, eigenvalue 3 at 1.28–1.42 against 0.87–0.97 for the fourth; Tucker congruence with the final fit
   ≥ 0.98, no sign flip and no swap: `PCA_vif.ipynb`, section 6), unlike PCA-all.

### FMM-M4 elastic net and random forest readings moved out of the notebooks (verbatim)

#### From `ML_FMM_M4_ElasticNet` (section 10)

| Question | Result |
|---|---|
| Cross-validated AUC (mean ± SD, 15 folds) | 0.775–0.777 (SD 0.029–0.031) for all four models |
| Against raw features (same folds and models) | AUC −0.006 (untuned, SD 0.015; tuned, SD 0.013); worst fold −0.028; FMM-M4 higher in 4 and 6 of 15 folds |
| MCC at the Youden threshold | 0.42–0.45 (raw: 0.45–0.46) |
| 95%-sensitivity operating point | specificity 0.14–0.18 (raw: 0.16–0.18) |
| Tuning | the default never won (0 of 15 folds); the inner CV chose a lasso-like penalty ($C = 1$, `l1_ratio` $= 1$ in 6 folds; `l1_ratio` ≥ 0.9 in 13); tuned − untuned AUC ≈ +0.001 |
| Variable selection | the untuned elastic net keeps 12.2 of 13 features, the tuned one 10.5; the final tuned model ($C = 0.32$, lasso) keeps 11 |
| Against the random forest (same folds and features) | elastic net lower: AUC −0.021 (untuned) and −0.020 (tuned), higher in 5 of 15 folds |
| Test set (118 patients) | AUC 0.757–0.765, e.g. tuned 0.765 [0.669, 0.841]; MCC 0.41–0.44; raw elastic net on the same patients 0.785–0.798; random forest on FMM-M4 0.82 |
| Against the seed-2026 run | CV AUC about 0.01 lower (0.78 vs 0.79), same ordering |

**Reading.** FMM-M4 behaves like FA-M4: a small cross-validated loss against raw features (about −0.006 AUC)
with 13 instead of 16 features, and a larger but uncertain loss on the test set (about −0.03 AUC). The
posterior probability adds nothing visible over the Factor scores for the elastic net (FA-M4 and FMM-M4 within
0.003 AUC in CV).
*Caveat.* All differences above are descriptive. The statistical test and the non-inferiority margin are set
after all models are built. Test-set intervals are wide (118 patients) and overlap for every model.
#### From `ML_FMM_M4_RandomForest` (section 12, item 4)

4. **Against raw features (same seeds, same folds, paired).** CV AUC difference (this − raw): untuned -0.011 ± 0.022 (higher in 5 of 15 folds); tuned -0.009 ± 0.023 (higher in 6 of 15 folds). Test AUC: 0.820 vs raw 0.822 untuned, 0.821 vs raw 0.844 tuned. The CV difference is about 0.01 AUC below raw, smaller than its fold-to-fold SD; whether that is non-inferior depends on the margin, which is still to be set.

### PCA-all and PCA-vif elastic net readings moved out of the notebooks (verbatim)

#### From `ML_PCA_all_ElasticNet` (section 10)

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.688 ± 0.041, tuned 0.675 ± 0.049, untuned ridge 0.688 ± 0.040, unpenalized 0.688 ± 0.040 |
| CV MCC | untuned 0.321 ± 0.091, tuned 0.286 ± 0.113 |
| Tuning | the default never won the inner CV (0 of 15 folds); the chosen $C$ and `l1_ratio` vary widely (11 different settings) and the inner AUCs are flat (chosen − default ≤ 0.016); tuned − untuned AUC −0.013 ± 0.026 (tuned higher in 4 of 15 folds) |
| Against raw features (same folds and models) | AUC −0.094 (untuned, SD 0.047) and −0.107 (tuned, SD 0.045); PCA higher in 1 and 0 of 15 folds |
| FA-M4 − PCA (paired) | AUC +0.091 (untuned) and +0.102 (tuned); FA-M4 higher in **15 of 15** folds for every model |
| FMM-M4 − PCA (paired) | AUC +0.088 (untuned) and +0.102 (tuned); FMM-M4 higher in 14 of 15 folds for every model |
| Against the random forest (same PCA features) | elastic net lower: AUC −0.028 (untuned) and −0.036 (tuned), higher in 3 of 15 folds |
| Test set (118 patients) | AUC 0.676–0.678, e.g. tuned 0.676 [0.571, 0.768]; MCC 0.26–0.28; at 95% sensitivity specificity only 0.09–0.10; raw elastic net 0.785–0.798, FA-M4 0.772–0.779, FMM-M4 0.757–0.765, random forest on PCA 0.750 |

**Reading.** With a linear model, the six components lose about 0.09–0.11 CV AUC against the raw indicators,
roughly ten times what the Factor scores lose (FA-M4 − raw about −0.003 to −0.006, `ML_FA_M4_ElasticNet`), and the
factor-model feature sets beat PCA in 14–15 of 15 folds. The final coefficients show why: the strongest component,
PC1 (−0.70 in the untuned model), mixes the red cells (positive loadings) with tPSA and fPSA (negative loadings), so
one coefficient has to serve both; PSA also loads on PC3 (+0.40) and PC4. A linear model cannot separate the PSA
signal again once PCA has spread it over several components, while PV, the strongest protective raw predictor (coefficient −0.63 in the raw untuned elastic net), keeps
only 33% of its variance in the six components. Tuning cannot help: on six features the inner-CV surface is flat and
the chosen penalty only adds noise. Descriptive: the margin and the statistical test are still to be set.
#### From `ML_PCA_vif_ElasticNet` (section 10)

| Result | Value |
|---|---|
| CV AUC (15 folds) | untuned 0.777 ± 0.029, tuned 0.773 ± 0.034, untuned ridge 0.777 ± 0.029, unpenalized 0.777 ± 0.029 |
| CV MCC | untuned 0.452 ± 0.093, tuned 0.442 ± 0.093 |
| Tuning | the default never won the inner CV (0 of 15 folds); the chosen $C$ and `l1_ratio` vary widely and the inner AUCs are flat (chosen − default ≤ 0.006); tuned − untuned AUC −0.004 ± 0.016 (tuned higher in 6 of 15 folds); 12 of 12 features kept in 13 folds |
| Against raw features (same folds and models) | AUC −0.005 (untuned, SD 0.015), −0.009 (tuned, SD 0.016), −0.003 (ridge), +0.001 (unpenalized); PCA-vif higher in 4–6 of 15 folds |
| FA-M4 − PCA-vif (paired) | AUC +0.002 (untuned, SD 0.004) and +0.004 (tuned, SD 0.014); FA-M4 higher in 10 of 15 folds for both, 9 of 15 for ridge and unpenalized |
| FMM-M4 − PCA-vif (paired) | AUC −0.001 (untuned, SD 0.012) and +0.004 (tuned, SD 0.020); FMM-M4 higher in 7 and 6 of 15 folds |
| PCA-all − PCA-vif (paired) | AUC −0.089 (untuned) and −0.098 (tuned); PCA-all lower in **15 of 15** folds for every model |
| Against the random forest (same PCA-vif features) | elastic net lower: AUC −0.028 (untuned) and −0.033 (tuned), higher in 4 and 3 of 15 folds |
| Test set (118 patients) | AUC 0.773–0.774, e.g. tuned 0.774 [0.680, 0.853]; MCC 0.46–0.50; at 95% sensitivity specificity 0.179, 2 cancers missed; raw elastic net 0.785–0.798, FA-M4 0.772–0.779, FMM-M4 0.757–0.765, PCA-all 0.676–0.678 |

**Reading.** With a linear model, PCA-vif is level with the raw indicators (−0.009 to +0.001 CV AUC) and with the
Factor scores (FA-M4 − PCA-vif +0.002 to +0.004, FMM-M4 −0.001 to +0.004), and about 0.09–0.10 above PCA-all in
every fold. The final coefficients: PC1 −1.01, PV −0.73, PC3 +0.70, PC2 +0.48, Age +0.30 (tuned). PC1 is mainly RBC and HGB (+0.81, +0.80) against tPSA and fPSA (−0.69, −0.65); PC2 is WBC and PMN (+0.90, +0.88); PC3 is fPSA, tPSA and HGB (+0.56, +0.53, +0.52). The nine indicators outside the VIF subset, PV and Age among them, enter unchanged. So one
coefficient still mixes the red cells with PSA (PC1), and PSA appears again in PC3, but PV and Age keep their own
coefficients, which PCA-all could not give them. Tuning cannot help: the inner-CV surface is flat. Descriptive: the
margin and the statistical test are still to be set.

## 8. External validation (exval) rankings (`ExVal_Pred.ipynb`, 2026-12-06)

The 50 main models (5 machine learning models × 5 feature sets × untuned/tuned), saved after development and applied unchanged to the 54 exval patients from HSI Hospital (34 malignant). Every value is pooled over 20 multiply imputed copies (Rubin's rules for the CIs); thresholds are the ones saved from the development data. Values from `results/exval_summary_seeds.csv`, 4 decimals; ties (equal to 4 decimals) share a rank.

**Main metric: AUC.** It does not depend on the threshold or the prevalence and ranks models most consistently across prevalences (Li, 2024, pp. 13, 15); Riley et al. (2024) name it as the discrimination measure for external validation. The non-inferiority tests use the AUC as well. **Balanced accuracy** (8.9, 8.10; added 2026-12-07) is the secondary threshold metric: it is accuracy recalibrated to a 50% prevalence (Guesné et al., 2024, p. 8), so it stays comparable when the exval prevalence (63% malignant) differs from the development prevalence (43%); plain accuracy and MCC do not (Chicco et al., 2021, p. 1; Guesné et al., 2024, p. 6). The accuracy rankings (8.2, 8.6) are kept for reference.

**Sample size: too small for precise estimates.** An external validation set needs "a suitable sample size to ensure precise estimates of predictive performance" (Riley et al., 2024, p. 2). With 54 patients (34 malignant, 20 benign) the AUC CIs are 0.2985–0.4195 wide (median 0.3544) and overlap across all models, so every ranking here is descriptive: neighboring ranks are not different in any tested sense. Accuracy depends on the prevalence (63% malignant here, 43% in development). The Brier score is in the CSV but not used for ranking. Untuned ridge and unpenalized elastic nets are in the CSV, not ranked.

### 8.1 By exval AUC (highest first)

| Rank | Model | Tuning | Feature set | exval AUC [95% CI] |
|---|---|---|---|---|
| 1 | KNN | tuned | PCA all (6 components) | 0.7471 [0.5415, 0.8808] |
| 2 | KNN | tuned | FA M4 | 0.7432 [0.5411, 0.8766] |
| 3 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.7426 [0.5298, 0.8808] |
| 4 | Elastic net | untuned | Raw (16 indicators) | 0.7207 [0.5282, 0.8561] |
| 5 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.7189 [0.5225, 0.8567] |
| 6 | Elastic net | tuned | Raw (16 indicators) | 0.7187 [0.5290, 0.8532] |
| 7 | Elastic net | tuned | FA M4 | 0.7145 [0.5245, 0.8502] |
| 8 | Elastic net | untuned | PCA all (6 components) | 0.7136 [0.5416, 0.8401] |
| 9 | Elastic net | tuned | PCA all (6 components) | 0.7118 [0.5389, 0.8392] |
| 10 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.7098 [0.5105, 0.8515] |
| 11 | GPC | tuned | FA M4 | 0.7044 [0.4938, 0.8534] |
| 12 | Elastic net | untuned | FA M4 | 0.7034 [0.5085, 0.8446] |
| 13 | Random forest | tuned | Raw (16 indicators) | 0.7033 [0.4989, 0.8495] |
| 14 | GPC | tuned | FMM M4 | 0.7030 [0.4914, 0.8529] |
| 15 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.7008 [0.5101, 0.8404] |
| 16 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.6979 [0.5054, 0.8393] |
| 17 | GPC | tuned | Raw (16 indicators) | 0.6969 [0.4797, 0.8515] |
| 18 | Elastic net | tuned | FMM M4 | 0.6944 [0.5005, 0.8374] |
| 19 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.6913 [0.4862, 0.8412] |
| 20 | Random forest | tuned | FMM M4 | 0.6908 [0.4953, 0.8357] |
| 21 | Random forest | untuned | FMM M4 | 0.6901 [0.4968, 0.8339] |
| 22 | XGBoost | tuned | FMM M4 | 0.6892 [0.4905, 0.8363] |
| 23 | XGBoost | tuned | Raw (16 indicators) | 0.6852 [0.4814, 0.8362] |
| 23 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.6852 [0.4494, 0.8530] |
| 25 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.6842 [0.4748, 0.8385] |
| 26 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.6808 [0.4708, 0.8365] |
| 27 | Random forest | untuned | Raw (16 indicators) | 0.6799 [0.4792, 0.8306] |
| 28 | Elastic net | untuned | FMM M4 | 0.6796 [0.4836, 0.8277] |
| 29 | XGBoost | tuned | FA M4 | 0.6689 [0.4691, 0.8220] |
| 30 | GPC | tuned | PCA all (6 components) | 0.6680 [0.4463, 0.8339] |
| 30 | GPC | untuned | PCA all (6 components) | 0.6680 [0.4463, 0.8339] |
| 32 | GPC | untuned | Raw (16 indicators) | 0.6616 [0.4468, 0.8256] |
| 33 | Random forest | untuned | FA M4 | 0.6585 [0.4598, 0.8138] |
| 33 | Random forest | tuned | FA M4 | 0.6585 [0.4598, 0.8138] |
| 35 | XGBoost | untuned | FMM M4 | 0.6507 [0.4461, 0.8117] |
| 36 | Random forest | untuned | PCA all (6 components) | 0.6496 [0.4493, 0.8081] |
| 36 | Random forest | tuned | PCA all (6 components) | 0.6496 [0.4493, 0.8081] |
| 38 | XGBoost | untuned | Raw (16 indicators) | 0.6491 [0.4378, 0.8146] |
| 39 | XGBoost | untuned | FA M4 | 0.6431 [0.4382, 0.8062] |
| 40 | GPC | untuned | FMM M4 | 0.6304 [0.3964, 0.8159] |
| 41 | GPC | untuned | FA M4 | 0.6295 [0.3994, 0.8127] |
| 42 | KNN | tuned | Raw (16 indicators) | 0.6092 [0.4219, 0.7691] |
| 43 | XGBoost | tuned | PCA all (6 components) | 0.5950 [0.3948, 0.7679] |
| 44 | KNN | untuned | Raw (16 indicators) | 0.5893 [0.3970, 0.7577] |
| 45 | KNN | tuned | FMM M4 | 0.5678 [0.3624, 0.7522] |
| 46 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.5671 [0.3479, 0.7628] |
| 47 | XGBoost | untuned | PCA all (6 components) | 0.5663 [0.3683, 0.7453] |
| 48 | KNN | untuned | FA M4 | 0.5561 [0.3732, 0.7250] |
| 49 | KNN | untuned | PCA all (6 components) | 0.5296 [0.3350, 0.7157] |
| 50 | KNN | untuned | FMM M4 | 0.5183 [0.3267, 0.7047] |

### 8.2 By exval accuracy at the Youden threshold (highest first)

| Rank | Model | Tuning | Feature set | Accuracy (Youden threshold) | exval AUC |
|---|---|---|---|---|---|
| 1 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.7389 | 0.6852 |
| 2 | GPC | untuned | Raw (16 indicators) | 0.7102 | 0.6616 |
| 3 | KNN | tuned | FA M4 | 0.7019 | 0.7432 |
| 4 | GPC | untuned | FA M4 | 0.7000 | 0.6295 |
| 5 | GPC | untuned | FMM M4 | 0.6972 | 0.6304 |
| 6 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.6944 | 0.7426 |
| 7 | Random forest | untuned | Raw (16 indicators) | 0.6843 | 0.6799 |
| 8 | Random forest | tuned | FMM M4 | 0.6806 | 0.6908 |
| 9 | KNN | tuned | PCA all (6 components) | 0.6759 | 0.7471 |
| 10 | Elastic net | tuned | Raw (16 indicators) | 0.6667 | 0.7187 |
| 11 | Elastic net | tuned | FA M4 | 0.6602 | 0.7145 |
| 12 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.6593 | 0.6913 |
| 12 | Random forest | untuned | FMM M4 | 0.6593 | 0.6901 |
| 14 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.6574 | 0.7189 |
| 15 | XGBoost | tuned | Raw (16 indicators) | 0.6556 | 0.6852 |
| 16 | Elastic net | tuned | FMM M4 | 0.6519 | 0.6944 |
| 17 | Random forest | untuned | FA M4 | 0.6491 | 0.6585 |
| 17 | Random forest | tuned | FA M4 | 0.6491 | 0.6585 |
| 19 | Random forest | tuned | Raw (16 indicators) | 0.6481 | 0.7033 |
| 19 | XGBoost | tuned | FMM M4 | 0.6481 | 0.6892 |
| 21 | XGBoost | tuned | FA M4 | 0.6463 | 0.6689 |
| 22 | Elastic net | untuned | Raw (16 indicators) | 0.6454 | 0.7207 |
| 23 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.6389 | 0.7008 |
| 24 | Elastic net | untuned | PCA all (6 components) | 0.6370 | 0.7136 |
| 24 | Elastic net | untuned | FA M4 | 0.6370 | 0.7034 |
| 26 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.6361 | 0.6979 |
| 27 | Elastic net | tuned | PCA all (6 components) | 0.6306 | 0.7118 |
| 28 | XGBoost | untuned | FA M4 | 0.6269 | 0.6431 |
| 29 | Random forest | untuned | PCA all (6 components) | 0.6241 | 0.6496 |
| 29 | Random forest | tuned | PCA all (6 components) | 0.6241 | 0.6496 |
| 31 | Elastic net | untuned | FMM M4 | 0.6204 | 0.6796 |
| 32 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.6130 | 0.7098 |
| 33 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.6028 | 0.6808 |
| 34 | GPC | tuned | Raw (16 indicators) | 0.5991 | 0.6969 |
| 34 | XGBoost | untuned | FMM M4 | 0.5991 | 0.6507 |
| 36 | GPC | tuned | PCA all (6 components) | 0.5935 | 0.6680 |
| 36 | GPC | untuned | PCA all (6 components) | 0.5935 | 0.6680 |
| 38 | GPC | tuned | FA M4 | 0.5926 | 0.7044 |
| 39 | XGBoost | tuned | PCA all (6 components) | 0.5917 | 0.5950 |
| 40 | XGBoost | untuned | Raw (16 indicators) | 0.5907 | 0.6491 |
| 41 | GPC | tuned | FMM M4 | 0.5852 | 0.7030 |
| 42 | KNN | untuned | Raw (16 indicators) | 0.5815 | 0.5893 |
| 43 | KNN | tuned | Raw (16 indicators) | 0.5704 | 0.6092 |
| 44 | KNN | tuned | FMM M4 | 0.5639 | 0.5678 |
| 45 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.5611 | 0.6842 |
| 46 | XGBoost | untuned | PCA all (6 components) | 0.5306 | 0.5663 |
| 47 | KNN | untuned | FA M4 | 0.5204 | 0.5561 |
| 48 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.5019 | 0.5671 |
| 49 | KNN | untuned | FMM M4 | 0.4991 | 0.5183 |
| 50 | KNN | untuned | PCA all (6 components) | 0.4796 | 0.5296 |

### 8.3 By exval sensitivity at the Youden threshold (highest first)

| Rank | Model | Tuning | Feature set | Sensitivity (Youden threshold) [95% CI] | exval AUC |
|---|---|---|---|---|---|
| 1 | GPC | untuned | Raw (16 indicators) | 0.8721 [0.6424, 0.9594] | 0.6616 |
| 2 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.8279 [0.6377, 0.9220] | 0.6852 |
| 3 | GPC | untuned | FA M4 | 0.7353 [0.5307, 0.8667] | 0.6295 |
| 4 | GPC | untuned | FMM M4 | 0.7235 [0.5114, 0.8630] | 0.6304 |
| 5 | XGBoost | tuned | Raw (16 indicators) | 0.7176 [0.4845, 0.8706] | 0.6852 |
| 6 | KNN | tuned | FA M4 | 0.7103 [0.4891, 0.8593] | 0.7432 |
| 7 | Random forest | tuned | FMM M4 | 0.7044 [0.4926, 0.8497] | 0.6908 |
| 8 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.6882 [0.4653, 0.8455] | 0.7426 |
| 9 | KNN | untuned | Raw (16 indicators) | 0.6868 [0.4784, 0.8355] | 0.5893 |
| 10 | Random forest | untuned | Raw (16 indicators) | 0.6750 [0.4655, 0.8280] | 0.6799 |
| 11 | KNN | tuned | PCA all (6 components) | 0.6382 [0.4212, 0.8078] | 0.7471 |
| 12 | XGBoost | tuned | FA M4 | 0.6353 [0.4185, 0.8059] | 0.6689 |
| 13 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.6294 [0.4052, 0.8071] | 0.6913 |
| 13 | Random forest | untuned | FMM M4 | 0.6294 [0.4142, 0.8006] | 0.6901 |
| 15 | Elastic net | tuned | Raw (16 indicators) | 0.6235 [0.3980, 0.8046] | 0.7187 |
| 16 | Elastic net | tuned | FA M4 | 0.6221 [0.4015, 0.7999] | 0.7145 |
| 17 | XGBoost | tuned | FMM M4 | 0.6191 [0.3935, 0.8015] | 0.6892 |
| 18 | Elastic net | tuned | FMM M4 | 0.6162 [0.3954, 0.7957] | 0.6944 |
| 19 | Random forest | untuned | PCA all (6 components) | 0.6000 [0.3835, 0.7814] | 0.6496 |
| 19 | Random forest | tuned | PCA all (6 components) | 0.6000 [0.3835, 0.7814] | 0.6496 |
| 21 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.5941 [0.3916, 0.7664] | 0.7189 |
| 22 | Random forest | untuned | FA M4 | 0.5882 [0.3830, 0.7647] | 0.6585 |
| 22 | Random forest | tuned | FA M4 | 0.5882 [0.3830, 0.7647] | 0.6585 |
| 24 | XGBoost | tuned | PCA all (6 components) | 0.5868 [0.3805, 0.7644] | 0.5950 |
| 25 | Random forest | tuned | Raw (16 indicators) | 0.5838 [0.3875, 0.7543] | 0.7033 |
| 26 | Elastic net | untuned | PCA all (6 components) | 0.5809 [0.3649, 0.7682] | 0.7136 |
| 27 | XGBoost | untuned | FA M4 | 0.5750 [0.3610, 0.7629] | 0.6431 |
| 28 | Elastic net | tuned | PCA all (6 components) | 0.5721 [0.3569, 0.7616] | 0.7118 |
| 29 | Elastic net | untuned | Raw (16 indicators) | 0.5662 [0.3635, 0.7474] | 0.7207 |
| 30 | Elastic net | untuned | FA M4 | 0.5647 [0.3528, 0.7545] | 0.7034 |
| 31 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.5515 [0.3355, 0.7494] | 0.7008 |
| 32 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.5456 [0.3359, 0.7397] | 0.6979 |
| 33 | Elastic net | untuned | FMM M4 | 0.5353 [0.3386, 0.7208] | 0.6796 |
| 34 | GPC | tuned | Raw (16 indicators) | 0.5191 [0.3212, 0.7109] | 0.6969 |
| 35 | GPC | tuned | PCA all (6 components) | 0.5176 [0.3206, 0.7091] | 0.6680 |
| 35 | GPC | untuned | PCA all (6 components) | 0.5176 [0.3206, 0.7091] | 0.6680 |
| 37 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.5162 [0.3139, 0.7129] | 0.7098 |
| 38 | KNN | tuned | FMM M4 | 0.5103 [0.3126, 0.7044] | 0.5678 |
| 39 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.5044 [0.3034, 0.7041] | 0.6808 |
| 40 | XGBoost | untuned | Raw (16 indicators) | 0.5029 [0.3078, 0.6971] | 0.6491 |
| 41 | GPC | tuned | FA M4 | 0.4912 [0.2982, 0.6874] | 0.7044 |
| 42 | XGBoost | untuned | FMM M4 | 0.4868 [0.2907, 0.6874] | 0.6507 |
| 42 | XGBoost | untuned | PCA all (6 components) | 0.4868 [0.2817, 0.6970] | 0.5663 |
| 44 | GPC | tuned | FMM M4 | 0.4779 [0.2883, 0.6752] | 0.7030 |
| 45 | KNN | tuned | Raw (16 indicators) | 0.4750 [0.2873, 0.6706] | 0.6092 |
| 46 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.4353 [0.2503, 0.6421] | 0.6842 |
| 47 | KNN | untuned | FA M4 | 0.4176 [0.2277, 0.6367] | 0.5561 |
| 48 | KNN | untuned | FMM M4 | 0.4132 [0.2389, 0.6155] | 0.5183 |
| 49 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.3794 [0.2189, 0.5766] | 0.5671 |
| 50 | KNN | untuned | PCA all (6 components) | 0.3529 [0.1861, 0.5700] | 0.5296 |

### 8.4 By exval specificity at the 95%-sensitivity-optimized threshold (highest first)

The threshold was set on development data to keep sensitivity at 95%; specificity says how many benign patients are spared a biopsy. The exval sensitivity at that threshold is shown alongside (it can fall below 0.95 on new data).

| Rank | Model | Tuning | Feature set | Specificity at the 95%-sensitivity threshold [95% CI] | exval AUC | Sensitivity at that threshold |
|---|---|---|---|---|---|---|
| 1 | Elastic net | tuned | PCA all (6 components) | 0.4600 [0.2434, 0.6949] | 0.7118 | 0.8515 |
| 2 | Elastic net | untuned | PCA all (6 components) | 0.4325 [0.2208, 0.6761] | 0.7136 | 0.8691 |
| 3 | Elastic net | untuned | Raw (16 indicators) | 0.3800 [0.1612, 0.6665] | 0.7207 | 0.8412 |
| 4 | Elastic net | tuned | FA M4 | 0.3700 [0.1595, 0.6508] | 0.7145 | 0.8676 |
| 5 | Elastic net | tuned | Raw (16 indicators) | 0.3675 [0.1551, 0.6536] | 0.7187 | 0.8603 |
| 6 | Elastic net | untuned | FA M4 | 0.3575 [0.1376, 0.6628] | 0.7034 | 0.8588 |
| 7 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.3375 [0.1312, 0.6374] | 0.7008 | 0.8500 |
| 8 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.3300 [0.1276, 0.6300] | 0.6979 | 0.8471 |
| 9 | Elastic net | tuned | FMM M4 | 0.3275 [0.1224, 0.6342] | 0.6944 | 0.8544 |
| 10 | Elastic net | untuned | FMM M4 | 0.3000 [0.1031, 0.6192] | 0.6796 | 0.8544 |
| 11 | KNN | tuned | PCA all (6 components) | 0.2875 [0.1239, 0.5529] | 0.7471 | 0.9574 |
| 12 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.2225 [0.0626, 0.5583] | 0.7426 | 0.9662 |
| 13 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.1900 [0.0504, 0.5231] | 0.6842 | 0.9515 |
| 13 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.1900 [0.0547, 0.5067] | 0.6808 | 0.9118 |
| 15 | KNN | tuned | FA M4 | 0.1700 [0.0480, 0.4812] | 0.7432 | 0.9662 |
| 16 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.1425 [0.0251, 0.5272] | 0.5671 | 0.9485 |
| 17 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.1350 [0.0303, 0.4661] | 0.7189 | 0.9588 |
| 18 | XGBoost | tuned | FA M4 | 0.1200 [0.0226, 0.4759] | 0.6689 | 0.9559 |
| 18 | KNN | tuned | Raw (16 indicators) | 0.1200 [0.0291, 0.4278] | 0.6092 | 0.9103 |
| 20 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.1050 [0.0125, 0.5208] | 0.6913 | 0.9353 |
| 20 | XGBoost | tuned | PCA all (6 components) | 0.1050 [0.0250, 0.4053] | 0.5950 | 0.8779 |
| 22 | GPC | tuned | FA M4 | 0.0950 [0.0141, 0.4718] | 0.7044 | 0.9662 |
| 23 | Random forest | tuned | FMM M4 | 0.0925 [0.0145, 0.4587] | 0.6908 | 0.9809 |
| 23 | XGBoost | tuned | Raw (16 indicators) | 0.0925 [0.0092, 0.5330] | 0.6852 | 0.9735 |
| 25 | GPC | tuned | FMM M4 | 0.0875 [0.0109, 0.4869] | 0.7030 | 0.9662 |
| 26 | XGBoost | untuned | Raw (16 indicators) | 0.0850 [0.0121, 0.4559] | 0.6491 | 0.9647 |
| 27 | XGBoost | tuned | FMM M4 | 0.0800 [0.0106, 0.4615] | 0.6892 | 0.9706 |
| 27 | XGBoost | untuned | FMM M4 | 0.0800 [0.0103, 0.4656] | 0.6507 | 0.9618 |
| 29 | KNN | untuned | FA M4 | 0.0675 [0.0078, 0.4554] | 0.5561 | 0.9603 |
| 30 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.0650 [0.0063, 0.4737] | 0.7098 | 0.9853 |
| 30 | Random forest | tuned | Raw (16 indicators) | 0.0650 [0.0078, 0.4455] | 0.7033 | 0.9897 |
| 30 | GPC | tuned | Raw (16 indicators) | 0.0650 [0.0056, 0.4922] | 0.6969 | 0.9735 |
| 30 | Random forest | untuned | FMM M4 | 0.0650 [0.0066, 0.4706] | 0.6901 | 0.9809 |
| 30 | KNN | untuned | Raw (16 indicators) | 0.0650 [0.0095, 0.4164] | 0.5893 | 0.9485 |
| 35 | Random forest | untuned | FA M4 | 0.0600 [0.0079, 0.4231] | 0.6585 | 0.9779 |
| 35 | Random forest | tuned | FA M4 | 0.0600 [0.0079, 0.4231] | 0.6585 | 0.9779 |
| 37 | XGBoost | untuned | PCA all (6 components) | 0.0550 [0.0064, 0.4305] | 0.5663 | 0.9515 |
| 38 | Random forest | untuned | Raw (16 indicators) | 0.0500 [0.0048, 0.4475] | 0.6799 | 0.9882 |
| 39 | XGBoost | untuned | FA M4 | 0.0425 [0.0047, 0.4144] | 0.6431 | 0.9691 |
| 40 | Random forest | untuned | PCA all (6 components) | 0.0375 [0.0041, 0.4067] | 0.6496 | 0.9853 |
| 40 | Random forest | tuned | PCA all (6 components) | 0.0375 [0.0041, 0.4067] | 0.6496 | 0.9853 |
| 42 | GPC | tuned | PCA all (6 components) | 0.0350 [0.0036, 0.4087] | 0.6680 | 0.9941 |
| 42 | GPC | untuned | PCA all (6 components) | 0.0350 [0.0036, 0.4087] | 0.6680 | 0.9941 |
| 44 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.0200 [0.0026, 0.3611] | 0.6852 | 0.9971 |
| 45 | GPC | untuned | FA M4 | 0.0100 [0.0019, 0.3321] | 0.6295 | 1.0000 |
| 46 | GPC | untuned | Raw (16 indicators) | 0.0075 [0.0018, 0.3222] | 0.6616 | 0.9941 |
| 46 | GPC | untuned | FMM M4 | 0.0075 [0.0018, 0.3222] | 0.6304 | 1.0000 |
| 48 | KNN | tuned | FMM M4 | 0.0000 [0.0015, 0.2874] | 0.5678 | 1.0000 |
| 48 | KNN | untuned | PCA all (6 components) | 0.0000 [0.0015, 0.2874] | 0.5296 | 1.0000 |
| 48 | KNN | untuned | FMM M4 | 0.0000 [0.0015, 0.2874] | 0.5183 | 1.0000 |

### 8.5 By exval AUC within each machine learning model (highest first)

The rows of 8.1, ranked again within each model (10 per model: 5 feature sets × untuned/tuned).

#### Elastic net

| Rank | Tuning | Feature set | exval AUC [95% CI] |
|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.7207 [0.5282, 0.8561] |
| 2 | tuned | Raw (16 indicators) | 0.7187 [0.5290, 0.8532] |
| 3 | tuned | FA M4 | 0.7145 [0.5245, 0.8502] |
| 4 | untuned | PCA all (6 components) | 0.7136 [0.5416, 0.8401] |
| 5 | tuned | PCA all (6 components) | 0.7118 [0.5389, 0.8392] |
| 6 | untuned | FA M4 | 0.7034 [0.5085, 0.8446] |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.7008 [0.5101, 0.8404] |
| 8 | tuned | PCA vif (3 components + 9 raw) | 0.6979 [0.5054, 0.8393] |
| 9 | tuned | FMM M4 | 0.6944 [0.5005, 0.8374] |
| 10 | untuned | FMM M4 | 0.6796 [0.4836, 0.8277] |

#### Random forest

| Rank | Tuning | Feature set | exval AUC [95% CI] |
|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.7189 [0.5225, 0.8567] |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.7098 [0.5105, 0.8515] |
| 3 | tuned | Raw (16 indicators) | 0.7033 [0.4989, 0.8495] |
| 4 | tuned | FMM M4 | 0.6908 [0.4953, 0.8357] |
| 5 | untuned | FMM M4 | 0.6901 [0.4968, 0.8339] |
| 6 | untuned | Raw (16 indicators) | 0.6799 [0.4792, 0.8306] |
| 7 | untuned | FA M4 | 0.6585 [0.4598, 0.8138] |
| 7 | tuned | FA M4 | 0.6585 [0.4598, 0.8138] |
| 9 | untuned | PCA all (6 components) | 0.6496 [0.4493, 0.8081] |
| 9 | tuned | PCA all (6 components) | 0.6496 [0.4493, 0.8081] |

#### XGBoost

| Rank | Tuning | Feature set | exval AUC [95% CI] |
|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.6913 [0.4862, 0.8412] |
| 2 | tuned | FMM M4 | 0.6892 [0.4905, 0.8363] |
| 3 | tuned | Raw (16 indicators) | 0.6852 [0.4814, 0.8362] |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.6808 [0.4708, 0.8365] |
| 5 | tuned | FA M4 | 0.6689 [0.4691, 0.8220] |
| 6 | untuned | FMM M4 | 0.6507 [0.4461, 0.8117] |
| 7 | untuned | Raw (16 indicators) | 0.6491 [0.4378, 0.8146] |
| 8 | untuned | FA M4 | 0.6431 [0.4382, 0.8062] |
| 9 | tuned | PCA all (6 components) | 0.5950 [0.3948, 0.7679] |
| 10 | untuned | PCA all (6 components) | 0.5663 [0.3683, 0.7453] |

#### KNN

| Rank | Tuning | Feature set | exval AUC [95% CI] |
|---|---|---|---|
| 1 | tuned | PCA all (6 components) | 0.7471 [0.5415, 0.8808] |
| 2 | tuned | FA M4 | 0.7432 [0.5411, 0.8766] |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.7426 [0.5298, 0.8808] |
| 4 | tuned | Raw (16 indicators) | 0.6092 [0.4219, 0.7691] |
| 5 | untuned | Raw (16 indicators) | 0.5893 [0.3970, 0.7577] |
| 6 | tuned | FMM M4 | 0.5678 [0.3624, 0.7522] |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.5671 [0.3479, 0.7628] |
| 8 | untuned | FA M4 | 0.5561 [0.3732, 0.7250] |
| 9 | untuned | PCA all (6 components) | 0.5296 [0.3350, 0.7157] |
| 10 | untuned | FMM M4 | 0.5183 [0.3267, 0.7047] |

#### GPC

| Rank | Tuning | Feature set | exval AUC [95% CI] |
|---|---|---|---|
| 1 | tuned | FA M4 | 0.7044 [0.4938, 0.8534] |
| 2 | tuned | FMM M4 | 0.7030 [0.4914, 0.8529] |
| 3 | tuned | Raw (16 indicators) | 0.6969 [0.4797, 0.8515] |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.6852 [0.4494, 0.8530] |
| 5 | tuned | PCA vif (3 components + 9 raw) | 0.6842 [0.4748, 0.8385] |
| 6 | tuned | PCA all (6 components) | 0.6680 [0.4463, 0.8339] |
| 6 | untuned | PCA all (6 components) | 0.6680 [0.4463, 0.8339] |
| 8 | untuned | Raw (16 indicators) | 0.6616 [0.4468, 0.8256] |
| 9 | untuned | FMM M4 | 0.6304 [0.3964, 0.8159] |
| 10 | untuned | FA M4 | 0.6295 [0.3994, 0.8127] |

### 8.6 By exval accuracy at the Youden threshold within each machine learning model (highest first)

The rows of 8.2, ranked again within each model (10 per model: 5 feature sets × untuned/tuned).

#### Elastic net

| Rank | Tuning | Feature set | Accuracy (Youden threshold) | exval AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.6667 | 0.7187 |
| 2 | tuned | FA M4 | 0.6602 | 0.7145 |
| 3 | tuned | FMM M4 | 0.6519 | 0.6944 |
| 4 | untuned | Raw (16 indicators) | 0.6454 | 0.7207 |
| 5 | untuned | PCA vif (3 components + 9 raw) | 0.6389 | 0.7008 |
| 6 | untuned | PCA all (6 components) | 0.6370 | 0.7136 |
| 6 | untuned | FA M4 | 0.6370 | 0.7034 |
| 8 | tuned | PCA vif (3 components + 9 raw) | 0.6361 | 0.6979 |
| 9 | tuned | PCA all (6 components) | 0.6306 | 0.7118 |
| 10 | untuned | FMM M4 | 0.6204 | 0.6796 |

#### Random forest

| Rank | Tuning | Feature set | Accuracy (Youden threshold) | exval AUC |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.6843 | 0.6799 |
| 2 | tuned | FMM M4 | 0.6806 | 0.6908 |
| 3 | untuned | FMM M4 | 0.6593 | 0.6901 |
| 4 | tuned | PCA vif (3 components + 9 raw) | 0.6574 | 0.7189 |
| 5 | untuned | FA M4 | 0.6491 | 0.6585 |
| 5 | tuned | FA M4 | 0.6491 | 0.6585 |
| 7 | tuned | Raw (16 indicators) | 0.6481 | 0.7033 |
| 8 | untuned | PCA all (6 components) | 0.6241 | 0.6496 |
| 8 | tuned | PCA all (6 components) | 0.6241 | 0.6496 |
| 10 | untuned | PCA vif (3 components + 9 raw) | 0.6130 | 0.7098 |

#### XGBoost

| Rank | Tuning | Feature set | Accuracy (Youden threshold) | exval AUC |
|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.6593 | 0.6913 |
| 2 | tuned | Raw (16 indicators) | 0.6556 | 0.6852 |
| 3 | tuned | FMM M4 | 0.6481 | 0.6892 |
| 4 | tuned | FA M4 | 0.6463 | 0.6689 |
| 5 | untuned | FA M4 | 0.6269 | 0.6431 |
| 6 | untuned | PCA vif (3 components + 9 raw) | 0.6028 | 0.6808 |
| 7 | untuned | FMM M4 | 0.5991 | 0.6507 |
| 8 | tuned | PCA all (6 components) | 0.5917 | 0.5950 |
| 9 | untuned | Raw (16 indicators) | 0.5907 | 0.6491 |
| 10 | untuned | PCA all (6 components) | 0.5306 | 0.5663 |

#### KNN

| Rank | Tuning | Feature set | Accuracy (Youden threshold) | exval AUC |
|---|---|---|---|---|
| 1 | tuned | FA M4 | 0.7019 | 0.7432 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.6944 | 0.7426 |
| 3 | tuned | PCA all (6 components) | 0.6759 | 0.7471 |
| 4 | untuned | Raw (16 indicators) | 0.5815 | 0.5893 |
| 5 | tuned | Raw (16 indicators) | 0.5704 | 0.6092 |
| 6 | tuned | FMM M4 | 0.5639 | 0.5678 |
| 7 | untuned | FA M4 | 0.5204 | 0.5561 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.5019 | 0.5671 |
| 9 | untuned | FMM M4 | 0.4991 | 0.5183 |
| 10 | untuned | PCA all (6 components) | 0.4796 | 0.5296 |

#### GPC

| Rank | Tuning | Feature set | Accuracy (Youden threshold) | exval AUC |
|---|---|---|---|---|
| 1 | untuned | PCA vif (3 components + 9 raw) | 0.7389 | 0.6852 |
| 2 | untuned | Raw (16 indicators) | 0.7102 | 0.6616 |
| 3 | untuned | FA M4 | 0.7000 | 0.6295 |
| 4 | untuned | FMM M4 | 0.6972 | 0.6304 |
| 5 | tuned | Raw (16 indicators) | 0.5991 | 0.6969 |
| 6 | tuned | PCA all (6 components) | 0.5935 | 0.6680 |
| 6 | untuned | PCA all (6 components) | 0.5935 | 0.6680 |
| 8 | tuned | FA M4 | 0.5926 | 0.7044 |
| 9 | tuned | FMM M4 | 0.5852 | 0.7030 |
| 10 | tuned | PCA vif (3 components + 9 raw) | 0.5611 | 0.6842 |

### 8.7 By exval sensitivity at the Youden threshold within each machine learning model (highest first)

The rows of 8.3, ranked again within each model (10 per model: 5 feature sets × untuned/tuned).

#### Elastic net

| Rank | Tuning | Feature set | Sensitivity (Youden threshold) [95% CI] | exval AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.6235 [0.3980, 0.8046] | 0.7187 |
| 2 | tuned | FA M4 | 0.6221 [0.4015, 0.7999] | 0.7145 |
| 3 | tuned | FMM M4 | 0.6162 [0.3954, 0.7957] | 0.6944 |
| 4 | untuned | PCA all (6 components) | 0.5809 [0.3649, 0.7682] | 0.7136 |
| 5 | tuned | PCA all (6 components) | 0.5721 [0.3569, 0.7616] | 0.7118 |
| 6 | untuned | Raw (16 indicators) | 0.5662 [0.3635, 0.7474] | 0.7207 |
| 7 | untuned | FA M4 | 0.5647 [0.3528, 0.7545] | 0.7034 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.5515 [0.3355, 0.7494] | 0.7008 |
| 9 | tuned | PCA vif (3 components + 9 raw) | 0.5456 [0.3359, 0.7397] | 0.6979 |
| 10 | untuned | FMM M4 | 0.5353 [0.3386, 0.7208] | 0.6796 |

#### Random forest

| Rank | Tuning | Feature set | Sensitivity (Youden threshold) [95% CI] | exval AUC |
|---|---|---|---|---|
| 1 | tuned | FMM M4 | 0.7044 [0.4926, 0.8497] | 0.6908 |
| 2 | untuned | Raw (16 indicators) | 0.6750 [0.4655, 0.8280] | 0.6799 |
| 3 | untuned | FMM M4 | 0.6294 [0.4142, 0.8006] | 0.6901 |
| 4 | untuned | PCA all (6 components) | 0.6000 [0.3835, 0.7814] | 0.6496 |
| 4 | tuned | PCA all (6 components) | 0.6000 [0.3835, 0.7814] | 0.6496 |
| 6 | tuned | PCA vif (3 components + 9 raw) | 0.5941 [0.3916, 0.7664] | 0.7189 |
| 7 | untuned | FA M4 | 0.5882 [0.3830, 0.7647] | 0.6585 |
| 7 | tuned | FA M4 | 0.5882 [0.3830, 0.7647] | 0.6585 |
| 9 | tuned | Raw (16 indicators) | 0.5838 [0.3875, 0.7543] | 0.7033 |
| 10 | untuned | PCA vif (3 components + 9 raw) | 0.5162 [0.3139, 0.7129] | 0.7098 |

#### XGBoost

| Rank | Tuning | Feature set | Sensitivity (Youden threshold) [95% CI] | exval AUC |
|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.7176 [0.4845, 0.8706] | 0.6852 |
| 2 | tuned | FA M4 | 0.6353 [0.4185, 0.8059] | 0.6689 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.6294 [0.4052, 0.8071] | 0.6913 |
| 4 | tuned | FMM M4 | 0.6191 [0.3935, 0.8015] | 0.6892 |
| 5 | tuned | PCA all (6 components) | 0.5868 [0.3805, 0.7644] | 0.5950 |
| 6 | untuned | FA M4 | 0.5750 [0.3610, 0.7629] | 0.6431 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.5044 [0.3034, 0.7041] | 0.6808 |
| 8 | untuned | Raw (16 indicators) | 0.5029 [0.3078, 0.6971] | 0.6491 |
| 9 | untuned | FMM M4 | 0.4868 [0.2907, 0.6874] | 0.6507 |
| 9 | untuned | PCA all (6 components) | 0.4868 [0.2817, 0.6970] | 0.5663 |

#### KNN

| Rank | Tuning | Feature set | Sensitivity (Youden threshold) [95% CI] | exval AUC |
|---|---|---|---|---|
| 1 | tuned | FA M4 | 0.7103 [0.4891, 0.8593] | 0.7432 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.6882 [0.4653, 0.8455] | 0.7426 |
| 3 | untuned | Raw (16 indicators) | 0.6868 [0.4784, 0.8355] | 0.5893 |
| 4 | tuned | PCA all (6 components) | 0.6382 [0.4212, 0.8078] | 0.7471 |
| 5 | tuned | FMM M4 | 0.5103 [0.3126, 0.7044] | 0.5678 |
| 6 | tuned | Raw (16 indicators) | 0.4750 [0.2873, 0.6706] | 0.6092 |
| 7 | untuned | FA M4 | 0.4176 [0.2277, 0.6367] | 0.5561 |
| 8 | untuned | FMM M4 | 0.4132 [0.2389, 0.6155] | 0.5183 |
| 9 | untuned | PCA vif (3 components + 9 raw) | 0.3794 [0.2189, 0.5766] | 0.5671 |
| 10 | untuned | PCA all (6 components) | 0.3529 [0.1861, 0.5700] | 0.5296 |

#### GPC

| Rank | Tuning | Feature set | Sensitivity (Youden threshold) [95% CI] | exval AUC |
|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.8721 [0.6424, 0.9594] | 0.6616 |
| 2 | untuned | PCA vif (3 components + 9 raw) | 0.8279 [0.6377, 0.9220] | 0.6852 |
| 3 | untuned | FA M4 | 0.7353 [0.5307, 0.8667] | 0.6295 |
| 4 | untuned | FMM M4 | 0.7235 [0.5114, 0.8630] | 0.6304 |
| 5 | tuned | Raw (16 indicators) | 0.5191 [0.3212, 0.7109] | 0.6969 |
| 6 | tuned | PCA all (6 components) | 0.5176 [0.3206, 0.7091] | 0.6680 |
| 6 | untuned | PCA all (6 components) | 0.5176 [0.3206, 0.7091] | 0.6680 |
| 8 | tuned | FA M4 | 0.4912 [0.2982, 0.6874] | 0.7044 |
| 9 | tuned | FMM M4 | 0.4779 [0.2883, 0.6752] | 0.7030 |
| 10 | tuned | PCA vif (3 components + 9 raw) | 0.4353 [0.2503, 0.6421] | 0.6842 |

### 8.8 By exval specificity at the 95%-sensitivity-optimized threshold within each machine learning model (highest first)

The rows of 8.4, ranked again within each model (10 per model: 5 feature sets × untuned/tuned).

#### Elastic net

| Rank | Tuning | Feature set | Specificity at the 95%-sensitivity threshold [95% CI] | exval AUC | Sensitivity at that threshold |
|---|---|---|---|---|---|
| 1 | tuned | PCA all (6 components) | 0.4600 [0.2434, 0.6949] | 0.7118 | 0.8515 |
| 2 | untuned | PCA all (6 components) | 0.4325 [0.2208, 0.6761] | 0.7136 | 0.8691 |
| 3 | untuned | Raw (16 indicators) | 0.3800 [0.1612, 0.6665] | 0.7207 | 0.8412 |
| 4 | tuned | FA M4 | 0.3700 [0.1595, 0.6508] | 0.7145 | 0.8676 |
| 5 | tuned | Raw (16 indicators) | 0.3675 [0.1551, 0.6536] | 0.7187 | 0.8603 |
| 6 | untuned | FA M4 | 0.3575 [0.1376, 0.6628] | 0.7034 | 0.8588 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.3375 [0.1312, 0.6374] | 0.7008 | 0.8500 |
| 8 | tuned | PCA vif (3 components + 9 raw) | 0.3300 [0.1276, 0.6300] | 0.6979 | 0.8471 |
| 9 | tuned | FMM M4 | 0.3275 [0.1224, 0.6342] | 0.6944 | 0.8544 |
| 10 | untuned | FMM M4 | 0.3000 [0.1031, 0.6192] | 0.6796 | 0.8544 |

#### Random forest

| Rank | Tuning | Feature set | Specificity at the 95%-sensitivity threshold [95% CI] | exval AUC | Sensitivity at that threshold |
|---|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.1350 [0.0303, 0.4661] | 0.7189 | 0.9588 |
| 2 | tuned | FMM M4 | 0.0925 [0.0145, 0.4587] | 0.6908 | 0.9809 |
| 3 | untuned | PCA vif (3 components + 9 raw) | 0.0650 [0.0063, 0.4737] | 0.7098 | 0.9853 |
| 3 | tuned | Raw (16 indicators) | 0.0650 [0.0078, 0.4455] | 0.7033 | 0.9897 |
| 3 | untuned | FMM M4 | 0.0650 [0.0066, 0.4706] | 0.6901 | 0.9809 |
| 6 | untuned | FA M4 | 0.0600 [0.0079, 0.4231] | 0.6585 | 0.9779 |
| 6 | tuned | FA M4 | 0.0600 [0.0079, 0.4231] | 0.6585 | 0.9779 |
| 8 | untuned | Raw (16 indicators) | 0.0500 [0.0048, 0.4475] | 0.6799 | 0.9882 |
| 9 | untuned | PCA all (6 components) | 0.0375 [0.0041, 0.4067] | 0.6496 | 0.9853 |
| 9 | tuned | PCA all (6 components) | 0.0375 [0.0041, 0.4067] | 0.6496 | 0.9853 |

#### XGBoost

| Rank | Tuning | Feature set | Specificity at the 95%-sensitivity threshold [95% CI] | exval AUC | Sensitivity at that threshold |
|---|---|---|---|---|---|
| 1 | untuned | PCA vif (3 components + 9 raw) | 0.1900 [0.0547, 0.5067] | 0.6808 | 0.9118 |
| 2 | tuned | FA M4 | 0.1200 [0.0226, 0.4759] | 0.6689 | 0.9559 |
| 3 | tuned | PCA vif (3 components + 9 raw) | 0.1050 [0.0125, 0.5208] | 0.6913 | 0.9353 |
| 3 | tuned | PCA all (6 components) | 0.1050 [0.0250, 0.4053] | 0.5950 | 0.8779 |
| 5 | tuned | Raw (16 indicators) | 0.0925 [0.0092, 0.5330] | 0.6852 | 0.9735 |
| 6 | untuned | Raw (16 indicators) | 0.0850 [0.0121, 0.4559] | 0.6491 | 0.9647 |
| 7 | tuned | FMM M4 | 0.0800 [0.0106, 0.4615] | 0.6892 | 0.9706 |
| 7 | untuned | FMM M4 | 0.0800 [0.0103, 0.4656] | 0.6507 | 0.9618 |
| 9 | untuned | PCA all (6 components) | 0.0550 [0.0064, 0.4305] | 0.5663 | 0.9515 |
| 10 | untuned | FA M4 | 0.0425 [0.0047, 0.4144] | 0.6431 | 0.9691 |

#### KNN

| Rank | Tuning | Feature set | Specificity at the 95%-sensitivity threshold [95% CI] | exval AUC | Sensitivity at that threshold |
|---|---|---|---|---|---|
| 1 | tuned | PCA all (6 components) | 0.2875 [0.1239, 0.5529] | 0.7471 | 0.9574 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.2225 [0.0626, 0.5583] | 0.7426 | 0.9662 |
| 3 | tuned | FA M4 | 0.1700 [0.0480, 0.4812] | 0.7432 | 0.9662 |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.1425 [0.0251, 0.5272] | 0.5671 | 0.9485 |
| 5 | tuned | Raw (16 indicators) | 0.1200 [0.0291, 0.4278] | 0.6092 | 0.9103 |
| 6 | untuned | FA M4 | 0.0675 [0.0078, 0.4554] | 0.5561 | 0.9603 |
| 7 | untuned | Raw (16 indicators) | 0.0650 [0.0095, 0.4164] | 0.5893 | 0.9485 |
| 8 | tuned | FMM M4 | 0.0000 [0.0015, 0.2874] | 0.5678 | 1.0000 |
| 8 | untuned | PCA all (6 components) | 0.0000 [0.0015, 0.2874] | 0.5296 | 1.0000 |
| 8 | untuned | FMM M4 | 0.0000 [0.0015, 0.2874] | 0.5183 | 1.0000 |

#### GPC

| Rank | Tuning | Feature set | Specificity at the 95%-sensitivity threshold [95% CI] | exval AUC | Sensitivity at that threshold |
|---|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.1900 [0.0504, 0.5231] | 0.6842 | 0.9515 |
| 2 | tuned | FA M4 | 0.0950 [0.0141, 0.4718] | 0.7044 | 0.9662 |
| 3 | tuned | FMM M4 | 0.0875 [0.0109, 0.4869] | 0.7030 | 0.9662 |
| 4 | tuned | Raw (16 indicators) | 0.0650 [0.0056, 0.4922] | 0.6969 | 0.9735 |
| 5 | tuned | PCA all (6 components) | 0.0350 [0.0036, 0.4087] | 0.6680 | 0.9941 |
| 5 | untuned | PCA all (6 components) | 0.0350 [0.0036, 0.4087] | 0.6680 | 0.9941 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.0200 [0.0026, 0.3611] | 0.6852 | 0.9971 |
| 8 | untuned | FA M4 | 0.0100 [0.0019, 0.3321] | 0.6295 | 1.0000 |
| 9 | untuned | Raw (16 indicators) | 0.0075 [0.0018, 0.3222] | 0.6616 | 0.9941 |
| 9 | untuned | FMM M4 | 0.0075 [0.0018, 0.3222] | 0.6304 | 1.0000 |

### 8.9 By exval balanced accuracy at the Youden threshold (highest first)

Balanced accuracy = (sensitivity + specificity) / 2, the prevalence-independent counterpart of accuracy (added 2026-12-07; see the note at the top of section 8). The balanced accuracy at the 95%-sensitivity-optimized threshold is shown alongside, not ranked.

| Rank | Model | Tuning | Feature set | Balanced accuracy (Youden threshold) | Sensitivity | Specificity | Balanced accuracy (95%-sensitivity threshold) | exval AUC |
|---|---|---|---|---|---|---|---|---|
| 1 | GPC | untuned | PCA vif (3 components + 9 raw) | 0.7077 | 0.8279 | 0.5875 | 0.5085 | 0.6852 |
| 2 | KNN | tuned | FA M4 | 0.6989 | 0.7103 | 0.6875 | 0.5681 | 0.7432 |
| 3 | KNN | tuned | PCA vif (3 components + 9 raw) | 0.6966 | 0.6882 | 0.7050 | 0.5943 | 0.7426 |
| 4 | KNN | tuned | PCA all (6 components) | 0.6891 | 0.6382 | 0.7400 | 0.6224 | 0.7471 |
| 5 | GPC | untuned | FMM M4 | 0.6880 | 0.7235 | 0.6525 | 0.5037 | 0.6304 |
| 6 | GPC | untuned | FA M4 | 0.6876 | 0.7353 | 0.6400 | 0.5050 | 0.6295 |
| 7 | Random forest | untuned | Raw (16 indicators) | 0.6875 | 0.6750 | 0.7000 | 0.5191 | 0.6799 |
| 8 | Elastic net | tuned | Raw (16 indicators) | 0.6818 | 0.6235 | 0.7400 | 0.6139 | 0.7187 |
| 9 | Random forest | tuned | PCA vif (3 components + 9 raw) | 0.6796 | 0.5941 | 0.7650 | 0.5469 | 0.7189 |
| 10 | Elastic net | tuned | FA M4 | 0.6735 | 0.6221 | 0.7250 | 0.6188 | 0.7145 |
| 11 | Elastic net | untuned | Raw (16 indicators) | 0.6731 | 0.5662 | 0.7800 | 0.6106 | 0.7207 |
| 12 | Random forest | tuned | FMM M4 | 0.6722 | 0.7044 | 0.6400 | 0.5367 | 0.6908 |
| 13 | Random forest | tuned | Raw (16 indicators) | 0.6707 | 0.5838 | 0.7575 | 0.5274 | 0.7033 |
| 14 | Random forest | untuned | FA M4 | 0.6704 | 0.5882 | 0.7525 | 0.5190 | 0.6585 |
| 14 | Random forest | tuned | FA M4 | 0.6704 | 0.5882 | 0.7525 | 0.5190 | 0.6585 |
| 16 | XGBoost | tuned | PCA vif (3 components + 9 raw) | 0.6697 | 0.6294 | 0.7100 | 0.5201 | 0.6913 |
| 16 | Random forest | untuned | FMM M4 | 0.6697 | 0.6294 | 0.7100 | 0.5229 | 0.6901 |
| 18 | Elastic net | untuned | PCA vif (3 components + 9 raw) | 0.6695 | 0.5515 | 0.7875 | 0.5938 | 0.7008 |
| 19 | Elastic net | tuned | PCA vif (3 components + 9 raw) | 0.6678 | 0.5456 | 0.7900 | 0.5885 | 0.6979 |
| 20 | Elastic net | tuned | FMM M4 | 0.6643 | 0.6162 | 0.7125 | 0.5910 | 0.6944 |
| 21 | Elastic net | untuned | FA M4 | 0.6624 | 0.5647 | 0.7600 | 0.6082 | 0.7034 |
| 22 | XGBoost | tuned | FMM M4 | 0.6583 | 0.6191 | 0.6975 | 0.5253 | 0.6892 |
| 23 | Elastic net | untuned | PCA all (6 components) | 0.6567 | 0.5809 | 0.7325 | 0.6508 | 0.7136 |
| 24 | GPC | untuned | Raw (16 indicators) | 0.6535 | 0.8721 | 0.4350 | 0.5008 | 0.6616 |
| 25 | Elastic net | tuned | PCA all (6 components) | 0.6510 | 0.5721 | 0.7300 | 0.6557 | 0.7118 |
| 26 | Elastic net | untuned | FMM M4 | 0.6501 | 0.5353 | 0.7650 | 0.5772 | 0.6796 |
| 26 | XGBoost | tuned | FA M4 | 0.6501 | 0.6353 | 0.6650 | 0.5379 | 0.6689 |
| 28 | Random forest | untuned | PCA vif (3 components + 9 raw) | 0.6468 | 0.5162 | 0.7775 | 0.5251 | 0.7098 |
| 29 | XGBoost | untuned | FA M4 | 0.6450 | 0.5750 | 0.7150 | 0.5058 | 0.6431 |
| 30 | XGBoost | untuned | FMM M4 | 0.6384 | 0.4868 | 0.7900 | 0.5209 | 0.6507 |
| 31 | XGBoost | untuned | PCA vif (3 components + 9 raw) | 0.6372 | 0.5044 | 0.7700 | 0.5509 | 0.6808 |
| 32 | XGBoost | tuned | Raw (16 indicators) | 0.6338 | 0.7176 | 0.5500 | 0.5330 | 0.6852 |
| 33 | Random forest | untuned | PCA all (6 components) | 0.6325 | 0.6000 | 0.6650 | 0.5114 | 0.6496 |
| 33 | Random forest | tuned | PCA all (6 components) | 0.6325 | 0.6000 | 0.6650 | 0.5114 | 0.6496 |
| 35 | GPC | tuned | FA M4 | 0.6281 | 0.4912 | 0.7650 | 0.5306 | 0.7044 |
| 36 | GPC | tuned | Raw (16 indicators) | 0.6271 | 0.5191 | 0.7350 | 0.5193 | 0.6969 |
| 37 | GPC | tuned | FMM M4 | 0.6227 | 0.4779 | 0.7675 | 0.5268 | 0.7030 |
| 38 | XGBoost | untuned | Raw (16 indicators) | 0.6215 | 0.5029 | 0.7400 | 0.5249 | 0.6491 |
| 39 | GPC | tuned | PCA all (6 components) | 0.6201 | 0.5176 | 0.7225 | 0.5146 | 0.6680 |
| 39 | GPC | untuned | PCA all (6 components) | 0.6201 | 0.5176 | 0.7225 | 0.5146 | 0.6680 |
| 41 | GPC | tuned | PCA vif (3 components + 9 raw) | 0.6051 | 0.4353 | 0.7750 | 0.5707 | 0.6842 |
| 42 | KNN | tuned | Raw (16 indicators) | 0.6038 | 0.4750 | 0.7325 | 0.5151 | 0.6092 |
| 43 | XGBoost | tuned | PCA all (6 components) | 0.5934 | 0.5868 | 0.6000 | 0.4915 | 0.5950 |
| 44 | KNN | tuned | FMM M4 | 0.5826 | 0.5103 | 0.6550 | 0.5000 | 0.5678 |
| 45 | KNN | untuned | FA M4 | 0.5563 | 0.4176 | 0.6950 | 0.5139 | 0.5561 |
| 46 | XGBoost | untuned | PCA all (6 components) | 0.5459 | 0.4868 | 0.6050 | 0.5032 | 0.5663 |
| 47 | KNN | untuned | PCA vif (3 components + 9 raw) | 0.5447 | 0.3794 | 0.7100 | 0.5455 | 0.5671 |
| 48 | KNN | untuned | Raw (16 indicators) | 0.5446 | 0.6868 | 0.4025 | 0.5068 | 0.5893 |
| 49 | KNN | untuned | FMM M4 | 0.5291 | 0.4132 | 0.6450 | 0.5000 | 0.5183 |
| 50 | KNN | untuned | PCA all (6 components) | 0.5240 | 0.3529 | 0.6950 | 0.5000 | 0.5296 |

### 8.10 By exval balanced accuracy at the Youden threshold within each machine learning model (highest first)

The rows of 8.9, ranked again within each model (10 per model: 5 feature sets × untuned/tuned).

#### Elastic net

| Rank | Tuning | Feature set | Balanced accuracy (Youden threshold) | Balanced accuracy (95%-sensitivity threshold) | exval AUC |
|---|---|---|---|---|---|
| 1 | tuned | Raw (16 indicators) | 0.6818 | 0.6139 | 0.7187 |
| 2 | tuned | FA M4 | 0.6735 | 0.6188 | 0.7145 |
| 3 | untuned | Raw (16 indicators) | 0.6731 | 0.6106 | 0.7207 |
| 4 | untuned | PCA vif (3 components + 9 raw) | 0.6695 | 0.5938 | 0.7008 |
| 5 | tuned | PCA vif (3 components + 9 raw) | 0.6678 | 0.5885 | 0.6979 |
| 6 | tuned | FMM M4 | 0.6643 | 0.5910 | 0.6944 |
| 7 | untuned | FA M4 | 0.6624 | 0.6082 | 0.7034 |
| 8 | untuned | PCA all (6 components) | 0.6567 | 0.6508 | 0.7136 |
| 9 | tuned | PCA all (6 components) | 0.6510 | 0.6557 | 0.7118 |
| 10 | untuned | FMM M4 | 0.6501 | 0.5772 | 0.6796 |

#### Random forest

| Rank | Tuning | Feature set | Balanced accuracy (Youden threshold) | Balanced accuracy (95%-sensitivity threshold) | exval AUC |
|---|---|---|---|---|---|
| 1 | untuned | Raw (16 indicators) | 0.6875 | 0.5191 | 0.6799 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.6796 | 0.5469 | 0.7189 |
| 3 | tuned | FMM M4 | 0.6722 | 0.5367 | 0.6908 |
| 4 | tuned | Raw (16 indicators) | 0.6707 | 0.5274 | 0.7033 |
| 5 | untuned | FA M4 | 0.6704 | 0.5190 | 0.6585 |
| 5 | tuned | FA M4 | 0.6704 | 0.5190 | 0.6585 |
| 7 | untuned | FMM M4 | 0.6697 | 0.5229 | 0.6901 |
| 8 | untuned | PCA vif (3 components + 9 raw) | 0.6468 | 0.5251 | 0.7098 |
| 9 | untuned | PCA all (6 components) | 0.6325 | 0.5114 | 0.6496 |
| 9 | tuned | PCA all (6 components) | 0.6325 | 0.5114 | 0.6496 |

#### XGBoost

| Rank | Tuning | Feature set | Balanced accuracy (Youden threshold) | Balanced accuracy (95%-sensitivity threshold) | exval AUC |
|---|---|---|---|---|---|
| 1 | tuned | PCA vif (3 components + 9 raw) | 0.6697 | 0.5201 | 0.6913 |
| 2 | tuned | FMM M4 | 0.6583 | 0.5253 | 0.6892 |
| 3 | tuned | FA M4 | 0.6501 | 0.5379 | 0.6689 |
| 4 | untuned | FA M4 | 0.6450 | 0.5058 | 0.6431 |
| 5 | untuned | FMM M4 | 0.6384 | 0.5209 | 0.6507 |
| 6 | untuned | PCA vif (3 components + 9 raw) | 0.6372 | 0.5509 | 0.6808 |
| 7 | tuned | Raw (16 indicators) | 0.6338 | 0.5330 | 0.6852 |
| 8 | untuned | Raw (16 indicators) | 0.6215 | 0.5249 | 0.6491 |
| 9 | tuned | PCA all (6 components) | 0.5934 | 0.4915 | 0.5950 |
| 10 | untuned | PCA all (6 components) | 0.5459 | 0.5032 | 0.5663 |

#### KNN

| Rank | Tuning | Feature set | Balanced accuracy (Youden threshold) | Balanced accuracy (95%-sensitivity threshold) | exval AUC |
|---|---|---|---|---|---|
| 1 | tuned | FA M4 | 0.6989 | 0.5681 | 0.7432 |
| 2 | tuned | PCA vif (3 components + 9 raw) | 0.6966 | 0.5943 | 0.7426 |
| 3 | tuned | PCA all (6 components) | 0.6891 | 0.6224 | 0.7471 |
| 4 | tuned | Raw (16 indicators) | 0.6038 | 0.5151 | 0.6092 |
| 5 | tuned | FMM M4 | 0.5826 | 0.5000 | 0.5678 |
| 6 | untuned | FA M4 | 0.5563 | 0.5139 | 0.5561 |
| 7 | untuned | PCA vif (3 components + 9 raw) | 0.5447 | 0.5455 | 0.5671 |
| 8 | untuned | Raw (16 indicators) | 0.5446 | 0.5068 | 0.5893 |
| 9 | untuned | FMM M4 | 0.5291 | 0.5000 | 0.5183 |
| 10 | untuned | PCA all (6 components) | 0.5240 | 0.5000 | 0.5296 |

#### GPC

| Rank | Tuning | Feature set | Balanced accuracy (Youden threshold) | Balanced accuracy (95%-sensitivity threshold) | exval AUC |
|---|---|---|---|---|---|
| 1 | untuned | PCA vif (3 components + 9 raw) | 0.7077 | 0.5085 | 0.6852 |
| 2 | untuned | FMM M4 | 0.6880 | 0.5037 | 0.6304 |
| 3 | untuned | FA M4 | 0.6876 | 0.5050 | 0.6295 |
| 4 | untuned | Raw (16 indicators) | 0.6535 | 0.5008 | 0.6616 |
| 5 | tuned | FA M4 | 0.6281 | 0.5306 | 0.7044 |
| 6 | tuned | Raw (16 indicators) | 0.6271 | 0.5193 | 0.6969 |
| 7 | tuned | FMM M4 | 0.6227 | 0.5268 | 0.7030 |
| 8 | tuned | PCA all (6 components) | 0.6201 | 0.5146 | 0.6680 |
| 8 | untuned | PCA all (6 components) | 0.6201 | 0.5146 | 0.6680 |
| 10 | tuned | PCA vif (3 components + 9 raw) | 0.6051 | 0.5707 | 0.6842 |

## 9. Non-inferiority tests on the exval set (`NonInferiority_Test_ExVal.ipynb`, 2026-12-07)

The step-2 tests of section 6 (`NonInferiority_Tests.ipynb`) repeated on the exval set: same comparisons, same tuning version per model (taken from development, not rechosen), same margin $\delta = 0.05$ with $0.03$ and $0.02$ as sensitivity, same Holm families and verdict labels. **Metric: AUC** (Li, 2024, pp. 13, 15; Riley et al., 2024); the margin is defined on the AUC scale (Kovacs et al., 2026, p. 3). The exval set has no folds, so the SE of each AUC difference comes from the paired DeLong method on the 54 shared patients, pooled over the 20 imputed copies with Rubin's rules. The balanced accuracy difference is reported descriptively only (CSV). Values from `results/noninferiority_exval_seeds.csv` and `results/noninferiority_cv_delta_sensitivity.csv`, 4 decimals.

**Sample size: too small for precise estimates** (Riley et al., 2024, p. 2). The SE of an exval AUC difference is 0.0075–0.1039 (median 0.0562), larger than $\delta$, so 26 of the 30 step-2a CIs reach below $-0.05$. The development CV AUC test stays the primary evidence; the exval test is supporting.

### 9.1 Step 2a verdicts at $\delta = 0.05$: development (CV AUC) / exval (exval $\Delta$ AUC)

| Model (version) | FA-M4 vs raw | FMM-M4 vs raw | FA-M4 vs PCA-vif | FMM-M4 vs PCA-vif | FA-M4 vs PCA-all | FMM-M4 vs PCA-all |
|---|---|---|---|---|---|---|
| Elastic net (untuned) | Non-inferior / Inconclusive (-0.0172) | Non-inferior / Inconclusive (-0.0410) | Non-inferior / Non-inferior (+0.0025) | Non-inferior / Inconclusive (-0.0212) | Superior / Inconclusive (-0.0113) | Superior / Inconclusive (-0.0351) |
| Random forest (untuned) | Non-inferior / Inconclusive (-0.0214) | Non-inferior / Inconclusive (+0.0103) | Non-inferior / Inconclusive (-0.0510) | Non-inferior / Inconclusive (-0.0193) | Non-inferior / Inconclusive (+0.0090) | Non-inferior / Inconclusive (+0.0407) |
| XGBoost (untuned) | Non-inferior / Inconclusive (-0.0056) | Non-inferior / Inconclusive (+0.0021) | Inconclusive / Inconclusive (-0.0371) | Inconclusive / Inconclusive (-0.0293) | Superior / Inconclusive (+0.0757) | Superior / Inconclusive (+0.0835) |
| KNN (tuned) | Inconclusive / Inconclusive (+0.1323) | Inconclusive / Inconclusive (-0.0416) | Inconclusive / Inconclusive (+0.0009) | Inconclusive / Inconclusive (-0.1730) | Non-inferior / Inconclusive (-0.0043) | Non-inferior / Inconclusive (-0.1782) |
| GPC (tuned) | Non-inferior / Inconclusive (+0.0082) | Non-inferior / Inconclusive (+0.0067) | Non-inferior / Inconclusive (+0.0199) | Non-inferior / Inconclusive (+0.0185) | Superior / Inconclusive (+0.0366) | Superior / Inconclusive (+0.0351) |

- **Development:** 24 of 30 cells non-inferior (6 of them Superior, all against PCA-all), 6 Inconclusive.
- **Exval:** 1 Non-inferior (elastic net FA-M4 vs PCA-vif, CI [−0.0337, +0.0387], Holm p 0.0141), 29 Inconclusive; no difference significant after Holm (0 of 35).
- **No contradiction:** no cell is Inferior in either data set. The exval set is too small to confirm the development verdicts; it does not reject them.
- **Against PCA-all** the development advantage (Δ +0.0514 to +0.1095) does not show on the exval set (Δ −0.1782 to +0.0835; no difference significant). The signs of Δ agree between development and exval in 18 of 30 cells.
- **Sensitivity:** at $\delta = 0.03$ and $0.02$ all 30 exval cells are Inconclusive. The `he10` imputation file gives the same verdicts; `noALTASTfPSA` turns the one Non-inferior cell Inconclusive.

### 9.2 Step 2b: FA-M4 vs FMM-M4

| Model (version) | Development: equivalent at δ = 0.05 / 0.03 / 0.02 | Exval: equivalent at δ = 0.05 / 0.03 / 0.02 | Exval Δ AUC [95% CI] |
|---|---|---|---|
| Elastic net (untuned) | yes / yes / yes | no / no / no | +0.0237 [-0.0120, +0.0595] |
| Random forest (untuned) | yes / yes / no | no / no / no | -0.0317 [-0.1086, +0.0452] |
| XGBoost (untuned) | yes / no / no | no / no / no | -0.0077 [-0.0951, +0.0796] |
| KNN (tuned) | no / no / no | no / no / no | +0.1739 [-0.0091, +0.3569] |
| GPC (tuned) | yes / yes / yes | yes / yes / yes | +0.0015 [-0.0132, +0.0162] |

Equivalence holds on the exval set only for GPC, at every margin. No FA-M4 vs FMM-M4 difference is significant in either data set.
