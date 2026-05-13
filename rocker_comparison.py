"""
Compare rocker profiles for different parameter choices, and produce a
printable template at 1:1 scale (or scaled to fit a page).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
import csv

def compute_rocker(m_total, h_cm, M_peak, max_heel_deg, n=300):
    """Compute the rocker profile for given parameters."""
    g = 9.81
    theta_grid = np.linspace(0, np.deg2rad(max_heel_deg), n)
    tau_target = M_peak * np.sin(2 * theta_grid)
    x_contact = tau_target / (m_total * g)
    h_above = h_cm + np.concatenate([[0],
        cumulative_trapezoid(x_contact, theta_grid)])
    X_body =  x_contact * np.cos(theta_grid) + h_above * np.sin(theta_grid)
    Y_body = -x_contact * np.sin(theta_grid) + h_above * np.cos(theta_grid)
    # Mirror
    X = np.concatenate([-X_body[::-1], X_body]) * 100   # cm
    Y_floor = (h_cm * 100) - np.concatenate([Y_body[::-1], Y_body]) * 100
    return X, Y_floor, theta_grid, x_contact, h_above

# ---------------------------------------------------------------------------
# Compare three feel levels: beginner, intermediate, "realistic"
# ---------------------------------------------------------------------------
configs = [
    dict(name="Beginner (50% real)",   M_peak=100, color='green'),
    dict(name="Intermediate (75%)",    M_peak=150, color='blue'),
    dict(name="Realistic (100%)",      M_peak=200, color='red'),
]

# Constant parameters
m_total = 110.0
h_cm    = 0.50
max_heel = 50.0

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: torque curves
ax = axes[0]
for c in configs:
    X, Y, theta_grid, x_contact, h_above = compute_rocker(
        m_total, h_cm, c['M_peak'], max_heel)
    tau = c['M_peak'] * np.sin(2 * theta_grid)
    ax.plot(np.rad2deg(theta_grid), tau, lw=2.5,
            color=c['color'], label=c['name'])
ax.set_xlabel('heel angle (deg)')
ax.set_ylabel('restoring torque (N$\\cdot$m)')
ax.set_title('Torque curves for three difficulty levels')
ax.legend()
ax.grid(alpha=0.3)
ax.axhline(0, color='gray', lw=0.5)

# Right: rocker profiles
ax = axes[1]
for c in configs:
    X, Y, _, _, _ = compute_rocker(m_total, h_cm, c['M_peak'], max_heel)
    ax.plot(X, Y, lw=2.5, color=c['color'], label=c['name'])
ax.axhline(0, color='gray', lw=1, ls='--')
ax.set_xlabel('x (cm)')
ax.set_ylabel('height above floor (cm)')
ax.set_title('Rocker shapes for the same heel range')
ax.legend()
ax.grid(alpha=0.3)
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('C:/Users/hyouj/OneDrive/바탕 화면/dsgn 308/rocker_comparison.png', dpi=120, bbox_inches='tight')
print("Comparison plot saved.")

# ---------------------------------------------------------------------------
# Generate a true 1:1 scale template across multiple pages (paneled)
# ---------------------------------------------------------------------------
# Single-page version showing the full half-profile in 1:1 cm marks
X, Y, _, _, _ = compute_rocker(m_total, h_cm, 100, max_heel)

# Just the right half (mirror at home)
mid = len(X) // 2
X_right = X[mid:]
Y_right = Y[mid:]

# Plot at true size: 1 cm in data = 1 cm on paper (if printed at 100% scale)
fig_w_cm = X_right.max() + 5    # leave 5 cm margin
fig_h_cm = Y_right.max() + 5

fig = plt.figure(figsize=(fig_w_cm / 2.54, fig_h_cm / 2.54))
ax = fig.add_subplot(111)
ax.plot(X_right, Y_right, 'k-', lw=2)
ax.fill_between(X_right, Y_right, 0, alpha=0.1, color='brown')
ax.axhline(0, color='gray', lw=0.5)
ax.set_xlim(0, fig_w_cm)
ax.set_ylim(0, fig_h_cm)
ax.set_aspect('equal')
ax.set_xlabel('x (cm)')
ax.set_ylabel('height above floor (cm)')
ax.set_title("Rocker template - right half (mirror at x=0 for full profile)\n"
             "PRINT AT 100% SCALE - verify cm marks are accurate")
ax.grid(True, which='both', alpha=0.4)
ax.minorticks_on()

# Mark every 5 cm
for x in np.arange(0, fig_w_cm + 1, 5):
    ax.axvline(x, color='gray', lw=0.3, alpha=0.4)
for y in np.arange(0, fig_h_cm + 1, 5):
    ax.axhline(y, color='gray', lw=0.3, alpha=0.4)

plt.tight_layout()
plt.savefig('C:/Users/hyouj/OneDrive/바탕 화면/dsgn 308/rocker_template_1to1.pdf', bbox_inches='tight')
print("1:1 template PDF saved.")

# ---------------------------------------------------------------------------
# Also produce a table of (x, y) at convenient round intervals
# for hand-marking on plywood
# ---------------------------------------------------------------------------
X_table = X_right
Y_table = Y_right

# Resample at 2 cm intervals along X
x_marks = np.arange(0, X_table.max(), 2.0)
y_marks = np.interp(x_marks, X_table, Y_table)

print("\n=== Hand-marking table (every 2 cm along X) ===")
print(" X (cm) | Y (cm above floor)")
print("--------|--------------------")
for x, y in zip(x_marks, y_marks):
    print(f"  {x:5.1f} |  {y:5.2f}")

# Save as a clean CSV
with open('C:/Users/hyouj/OneDrive/바탕 화면/dsgn 308/rocker_marking_table.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['# Hand-marking template for rocker profile'])
    w.writerow(['# Mirror across X=0 for the full profile'])
    w.writerow(['# Profile is for: 110 kg total, CoM at 50 cm, 100 N.m peak'])
    w.writerow(['X_cm', 'Y_above_floor_cm'])
    for x, y in zip(x_marks, y_marks):
        w.writerow([f'{x:.1f}', f'{y:.2f}'])
print(f"\nMarking table saved.")
