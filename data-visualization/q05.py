import numpy as np
import matplotlib.pyplot as plt

# Data
subjects = ['Math', 'Science', 'English', 'History', 'Computer']
student_A = [80, 70, 90, 60, 75]
student_B = [60, 85, 75, 80, 70]

# Number of variables
N = len(subjects)

# Angles for radar chart
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()

# Close the loop
student_A += student_A[:1]
student_B += student_B[:1]
angles += angles[:1]

# Plot
fig, ax = plt.subplots(subplot_kw=dict(polar=True))

# Plot each student
ax.plot(angles, student_A, label='Student A')
ax.fill(angles, student_A, alpha=0.1)

ax.plot(angles, student_B, label='Student B')
ax.fill(angles, student_B, alpha=0.1)

# Labels
ax.set_xticks(angles[:-1])
ax.set_xticklabels(subjects)

# Title and legend
plt.legend(loc='upper left', bbox_to_anchor=(1.1, 1))
plt.savefig("plots/plot_q05.png", dpi=300)
