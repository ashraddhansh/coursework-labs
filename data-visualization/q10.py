import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 10, 50)
y = np.linspace(0, 10, 50)
X, Y = np.meshgrid(x, y)

Z = (
    100 * np.exp(-((X-3)**2 + (Y-3)**2)/5) +
    80 * np.exp(-((X-7)**2 + (Y-6)**2)/6) +
    20 * np.sin(X) * np.cos(Y)
)

# Plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, Y, Z)

# Labels
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_zlabel("Elevation (m)")

plt.savefig("plots/plot_q10.png", dpi=300)
