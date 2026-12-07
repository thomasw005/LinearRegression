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

# Scaling X to the range [-1, 1] so x**3, x**2 and x are all a similar size
x_max = x.abs().max()
x_scaled = x / x_max

# Initial Coefficients
a = b = c = d = 0.0
learning_rate = 0.1
epochs = int(1e4)
n = len(x)

for epoch in range(epochs):
    y_pred = a*x_scaled**3 + b*x_scaled**2 + c*x_scaled + d
    error = y_pred - y

    # Gradients
    da = (2/n) * np.sum(error * x_scaled**3)
    db = (2/n) * np.sum(error * x_scaled**2)
    dc = (2/n) * np.sum(error * x_scaled)
    dd = (2/n) * np.sum(error)

    # Update Coefficients
    a -= learning_rate * da
    b -= learning_rate * db
    c -= learning_rate * dc
    d -= learning_rate * dd

    if epoch % 1000 == 0:
        print(epoch, np.mean(error**2))

print("Final coefficients:")
print(f"a = {a}, b = {b}, c = {c}, d = {d}")

# Prediction Results (inputs must be scaled the same way as in training)
y_pred = a*x_scaled**3 + b*x_scaled**2 + c*x_scaled + d
plt.scatter(x, y, label = 'Original Data')
plt.scatter(x, y_pred, label = 'Predicted Data', color='red')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Original vs Predicted')
plt.legend()
plt.show()

mse  = np.mean((y_pred - y)**2)
rmse = np.sqrt(mse)
mae  = np.mean(np.abs(y_pred - y))
r2 = 1 - np.sum((y - y_pred)**2) / np.sum((y - y.mean())**2)

print(f"MSE: {mse:.2f}  RMSE: {rmse:.2f}  MAE: {mae:.2f}  R²: {r2:.4f}")