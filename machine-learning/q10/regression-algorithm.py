import numpy as np
import matplotlib.pyplot as plt
import os

def kernel(x, x_i, tau):
    return np.exp(-np.sum((x - x_i)**2) / (2 * tau**2))

def locally_weighted_regression(X, y, tau):
    m = X.shape[0]
    y_pred = np.zeros(m)

    for i in range(m):
        weights = np.array([kernel(X[i], X[j], tau) for j in range(m)])
        W = np.diag(weights)
        XTX = X.T @ W @ X
        XTX_inv = np.linalg.pinv(XTX)
        theta = XTX_inv @ X.T @ W @ y
        y_pred[i] = X[i] @ theta
    return y_pred

# Generate synthetic dataset
np.random.seed(0)
X = np.linspace(0, 10, 100)
y = np.sin(X) + np.random.normal(scale=0.1, size=X.shape)

# Add a column of ones to include the intercept term
X_bias = np.c_[np.ones(X.shape[0]), X]

# Perform Locally Weighted Regression
tau = 0.5
y_pred = locally_weighted_regression(X_bias, y, tau)

# Plot the results
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='blue', label='Data Points')
plt.plot(X, y_pred, color='red', label='LWR Fit')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Locally Weighted Regression')
plt.legend()

# -------- Save figure to directory --------
output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)

save_path = os.path.join(output_dir, "lwr_plot.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Figure saved to: {save_path}")

# Optionally show the plot (remove if not needed)
# plt.show()
