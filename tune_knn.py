"""Scale features and tune K-Nearest Neighbours on the graduate admission data.

Tuning uses 5-fold cross-validation on the training set only, so the test set stays untouched.
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("graduate_admission.csv").drop(columns=["Unnamed: 0", "Serial No."])
df.columns = df.columns.str.strip()          # 'LOR ' and 'Chance of Admit ' have trailing spaces
X, y = df.drop(columns="Chance of Admit"), df["Chance of Admit"]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

grid = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsRegressor()),
    {"kneighborsregressor__n_neighbors": list(range(1, 41)),
     "kneighborsregressor__weights": ["uniform", "distance"]},
    cv=5, scoring="neg_root_mean_squared_error",
).fit(x_train, y_train)

pred = grid.best_estimator_.predict(x_test)
print("Best parameters:", grid.best_params_)
print(f"Test RMSE: {mean_squared_error(y_test, pred) ** 0.5:.4f}")
print(f"Test R2:   {r2_score(y_test, pred):.4f}")
