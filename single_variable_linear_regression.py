# Imports
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# Reading Data
data = pd.read_csv('data_nonlinear.csv')
x = data['X']
y = data['Y']
plt.scatter(x, y)
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()

# Initial Coefficients
a = b = c = d = 0.0
learning_rate = 1e-6
epochs = int(1e4)
n = len(x)

for epoch in range(epochs):
    y_pred = a*x**3 + b*x**2 + c*x + d
    error = y_pred - y

    # Gradients
    da = (2/n) * np.sum(error * x**3)
    db = (2/n) * np.sum(error * x**2)
    dc = (2/n) * np.sum(error * x)
    dd = (2/n) * np.sum(error)

    # Update Coefficients
    a -= learning_rate * da
    b -= learning_rate * db
    c -= learning_rate * dc
    d -= learning_rate * dd
    print(f"Epoch: {epoch}/{epochs}")

print("Final coefficients:")
print(f"a = {a}, b = {b}, c = {c}, d = {d}")

# Prediction Results
y_pred = a*x**3 + b*x**2 + c*x + d
plt.scatter(x, y, label = 'Original Data')
plt.scatter(x, y_pred, label = 'Predicted Data', color='red')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Original vs Predicted')
plt.legend()
plt.show()