# Graduate Admission Prediction with K-Nearest Neighbours

Predict a student's **chance of admission** (0 to 1) from GRE, TOEFL, university rating, SOP, LOR, CGPA and research experience using a **K-Nearest Neighbours (KNN) regressor** (scikit-learn): the prediction is the average outcome of the 9 most similar past applicants.

## Results

Held-out test set: 100 students (20% split, `random_state=0`).

| Model | Test RMSE | Test MSE | R² |
|---|---|---|---|
| KNN, k = 9, unscaled (notebook) | **0.0688** | 0.00473 | 0.73 |
| KNN, k = 9, scaled features* | 0.0679 | 0.00461 | 0.74 |
| KNN, tuned (k = 20, distance-weighted, scaled)* | 0.0673 | | 0.74 |
| Linear Regression (for reference)* | 0.0639 | 0.00408 | 0.77 |

\*Extra checks I computed by re-running the notebook's split; the notebook reports only the first row (MSE and RMSE).

**What this says:** An RMSE of 0.069 means predictions are typically about 7 percentage points off, against a target with a standard deviation of 0.141. KNN works reasonably well, but even after scaling and tuning it stays behind plain Linear Regression, because the relationship between scores and admission chance is close to linear and the dataset is small (400 training rows).

**Scaling matters for KNN.** KNN uses distances, and the features have very different spreads (GRE standard deviation 11.3, TOEFL 6.1, CGPA 0.6). Unscaled, GRE and TOEFL dominate the distance and CGPA, the most predictive feature, counts for little. In 5-fold cross-validation on all data, scaling lowers RMSE from 0.0738 to 0.0677 (Linear Regression: 0.0595).

**Choosing k.** The notebook uses k = 9 without testing others. Cross-validation on the training data shows k = 9 is a good choice for unscaled data (RMSE 0.0743, close to the best 0.0740 at k = 16); with scaled features the error keeps falling slowly up to about k = 20.

## Dataset

`graduate_admission.csv`: 500 applicants, no missing values.

| Column | Range |
|---|---|
| GRE Score | 290 to 340 |
| TOEFL Score | 92 to 120 |
| University Rating | 1 to 5 |
| SOP, LOR (strength) | 1 to 5 |
| CGPA | 6.80 to 9.92 |
| Research | 0 or 1 |
| Chance of Admit (target) | 0.34 to 0.97 |

`Unnamed: 0` and `Serial No.` are dropped. Two column names have trailing spaces in the file (`LOR `, `Chance of Admit `).

## Approach

1. Load the CSV and drop the two index columns.
2. Split 80/20: 400 training and 100 test rows.
3. Fit `KNeighborsRegressor(n_neighbors=9)`.
4. Predict on the test set and compute MSE and RMSE.

## Getting started

```bash
git clone https://github.com/<your-username>/graduate-admission-knn.git
cd graduate-admission-knn
pip install -r requirements.txt
jupyter notebook "Manchine_learning8(K_nearest_Neighbour).ipynb"
python tune_knn.py     # optional: scale features and tune k
```

Change `/content/graduate_admission.csv` in the notebook to `graduate_admission.csv` if you are not on Colab.

## Project structure

```
.
├── Manchine_learning8(K_nearest_Neighbour).ipynb
├── graduate_admission.csv
├── tune_knn.py
├── Project_Report.pdf
├── assets/
│   ├── k_vs_rmse.png
│   └── model_comparison.png
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Known issues in the original notebook

- No feature scaling, which KNN needs.
- k = 9 is chosen without comparing other values.
- Only one split and one metric (MSE and RMSE); no R², MAE or cross-validation.
- Unused breast-cancer and logistic-regression imports at the top of the notebook.
- File name typo: `Manchine` (kept as is so existing links keep working; rename if you prefer).

## Limitations

- 500 rows and one split, so scores depend on the split.
- KNN is slow on large data and sensitive to irrelevant features.
- Predictions outside the training ranges are unreliable, and the data omits factors such as essay quality.

## Tech stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
