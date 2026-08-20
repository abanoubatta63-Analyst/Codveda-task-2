"""
Codveda Data Analytics Internship
Level 2 - Task 1: Regression Analysis
Dataset: Boston Housing Dataset
Goal: Predict MEDV (median house value in $1000s) using RM (average
      number of rooms per dwelling) as the primary predictor.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# -----------------------------------------------------------
# 1. Load the dataset
#    The raw file has no header row, so we assign the standard
#    Boston Housing column names ourselves.
# -----------------------------------------------------------
cols = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
        'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

df = pd.read_csv("4__house_Prediction_Data_Set.csv", sep=r"\s+",
                  header=None, names=cols)

print("Shape:", df.shape)
print(df.head())

# -----------------------------------------------------------
# 2. Choose feature(s) and target
#    We predict one variable (MEDV = house price) based on
#    another (RM = number of rooms), as required by the task.
# -----------------------------------------------------------
X = df[["RM"]]      # feature (2D)
y = df["MEDV"]       # target

# -----------------------------------------------------------
# 3. Split the dataset into training and testing sets
# -----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# -----------------------------------------------------------
# 4. Fit a linear regression model
# -----------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------------------------------------
# 5. Interpret coefficients
# -----------------------------------------------------------
print(f"\nIntercept: {model.intercept_:.3f}")
print(f"Coefficient (RM): {model.coef_[0]:.3f}")
print(f"\nInterpretation: Each additional room is associated with an "
      f"increase of about ${model.coef_[0]*1000:.0f} in median house value.")

# -----------------------------------------------------------
# 6. Evaluate the model
# -----------------------------------------------------------
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"\nR-squared: {r2:.3f}")
print(f"Mean Squared Error: {mse:.3f}")
print(f"Root Mean Squared Error: {rmse:.3f}")

# -----------------------------------------------------------
# 7. Visualize the regression line
# -----------------------------------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(X_test, y_test, alpha=0.6, label="Actual")
plt.plot(X_test, y_pred, color="red", linewidth=2, label="Predicted (regression line)")
plt.xlabel("Average number of rooms (RM)")
plt.ylabel("Median house value ($1000s)")
plt.title("Linear Regression: Rooms vs House Price")
plt.legend()
plt.tight_layout()
plt.savefig("regression_plot.png", dpi=150)
plt.close()

print("\nRegression plot saved as 'regression_plot.png'")
