# Salary Prediction Using Machine Learning
# This example uses a small sample dataset for demonstration.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 1. Load the dataset
data = pd.read_csv("Salary_Data.csv")
X = data[["YearsExperience"]]
y = data["Salary"]

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate the model
predictions = model.predict(X_test)
print("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 3))

# 5. Predict salary for a new experience value
years = float(input("Enter years of experience: "))
predicted_salary = model.predict(pd.DataFrame({"YearsExperience": [years]}))[0]
print(f"Predicted salary: {predicted_salary:,.2f}")

# 6. Plot the data and regression line
plt.scatter(X, y, label="Actual data")
plt.plot(X, model.predict(X), label="Regression line")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction using Linear Regression")
plt.legend()
plt.tight_layout()
plt.savefig("salary_prediction_graph.png")
plt.show()
