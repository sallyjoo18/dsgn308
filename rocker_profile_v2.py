"""
Roll-tack rocker profile generator - v2 with correct physics.

KEY INSIGHT: What we want is for the rocker to provide the same RESTORING
TORQUE vs HEEL ANGLE curve that water provides to a real sailboat hull.
The IMU data from Morris (2020) tells us what heel angles real tacks reach,
but the rocker design problem is really about matching the boat's righting
moment curve, GZ(theta).

For a Laser-class dinghy, the righting moment curve is well-characterized:
  - Zero righting moment at theta=0 (upright, neutral)
  - Rises roughly linearly for small angles (initial stability)
  - Peaks around 60-80 deg (max righting moment)
  - Falls past peak (angle of vanishing stability is ~120-130 for a Laser
    with sailor weight; ~90 deg without sailor)

The dinghy + sailor combined center of mass shifts as the sailor moves on
the boat. Morris shows sailors reach ~50 deg in a roll tack, which is
within the rising portion of the righting moment curve - they're not even
close to capsizing.

So: we want the rocker's gravitational restoring torque to mimic the
hydrostatic righting moment of a Laser + sailor system in the 0-50 deg range.

For a typical small dinghy of mass m_boat ~ 60 kg with a sailor of m_sailor
~ 75 kg, the combined GZ curve in this range is approximately:
  Righting moment ~ K_GZ * sin(theta) up to ~30 deg
                  ~ tapering above that as sailor approaches max leverage
where K_GZ depends on the metacentric height GM and the sailor's hiking lever.

For a Laser, published values give a peak righting moment of ~300-400 N.m
at ~70 deg heel with the sailor fully hiked. At 30 deg heel during a roll
tack, the sailor sitting on the rail provides most of the moment.

We will TARGET the following restoring torque curve for our rocker:
  tau(theta) = M_peak * sin(2*theta * deg_to_rad)   for theta in [0, 50 deg]
  
This puts peak torque at theta = 45 deg, matching the peak heel during a
real roll tack, and provides smooth build-up from zero.

We can scale M_peak to whatever fraction of the real boat we want (50% for
beginner training, so they get the right MOTION pattern without needing
full muscular commitment).
"""

import numpy as np
import matplotlib.pyplot as plt
import csv

# ---------------------------------------------------------------------------
# SYSTEM PARAMETERS - tune these
# ---------------------------------------------------------------------------
m_total = 110.0         # kg, total mass (sailor + boat hull + frame)
g       = 9.81          # m/s^2
h_cm    = 0.50          # m, height of CoM above floor when upright

# Target peak torque - based on real Laser righting moment data, scaled for
# trainer use. A real Laser + 70 kg sailor produces ~200 N.m at 30 deg heel.
# For beginner training, target ~50% of that.
M_peak_target = 100.0   # N.m, target torque at 45 deg heel
max_heel_deg  = 50.0    # how far we want the rocker to go each side

# ---------------------------------------------------------------------------
# 1. Define target torque vs angle curve
# ---------------------------------------------------------------------------
# Use M_peak * sin(2*theta) form: smooth rise from 0, peaks at 45 deg,
# starts to taper above that (mimics the boat losing leverage near vanishing
# stability).

theta_grid = np.linspace(0, np.deg2rad(max_heel_deg), 300)
tau_target = M_peak_target * np.sin(2 * theta_grid)

# ---------------------------------------------------------------------------
# 2. Required contact-point offset at each angle
# ---------------------------------------------------------------------------
# Gravity torque about contact point = m * g * (horizontal distance from
# contact to CoM projection on ground).
#
# For the rocker to provide tau_target(theta) as restoring torque:
#   x_contact(theta) = tau_target(theta) / (m * g)

x_contact = tau_target / (m_total * g)   # meters, lateral offset

# ---------------------------------------------------------------------------
# 3. Compute height of CoM above contact point at each angle
# ---------------------------------------------------------------------------
# As the rocker rolls, the CoM rises (gaining potential energy that is the
# stored work done against gravity - this IS the restoring potential).
#
# By conservation of energy (or by direct integration of the rolling
# constraint), the CoM height as a function of theta is:
#   h(theta) = h_cm - (work done by gravity torque) / (m*g)
#           = h_cm + integral_0^theta of x_contact(theta') d_theta'
# 
# Wait - need to be careful with signs. As theta increases, x_contact
# increases (contact moves to the side), and CoM should RISE (you're
# climbing up the side of the rocker). Let me derive carefully.
#
# Energy: PE(theta) = m * g * h(theta)
# Torque/work relation: dPE/d(theta) = tau_target(theta)
# So: dh/d(theta) = tau_target / (m*g) = x_contact(theta)
# 
# Integrating: h(theta) = h_cm + integral_0^theta of x_contact d_theta

# Cumulative integral of x_contact:
from scipy.integrate import cumulative_trapezoid
h_above_contact = h_cm + np.concatenate([[0],
    cumulative_trapezoid(x_contact, theta_grid)])

# ---------------------------------------------------------------------------
# 4. Convert to rocker body-frame coordinates
# ---------------------------------------------------------------------------
# Same geometry as before. When the rocker is rotated by theta, the point
# in contact with the ground is at world position (x_contact, h_above_contact
# below the CoM). In body-frame (un-rotated rocker coords with CoM at origin):
#
#   X_body = x_contact * cos(theta) + h_above_contact * sin(theta)
#   Y_body = -x_contact * sin(theta) + h_above_contact * cos(theta)
#
# Y_body here is measured downward from CoM along the rocker's body axis.

phi = theta_grid
X_body =  x_contact * np.cos(phi) + h_above_contact * np.sin(phi)
Y_body = -x_contact * np.sin(phi) + h_above_contact * np.cos(phi)

# Mirror to get left side
X_left = -X_body[::-1]
Y_left =  Y_body[::-1]

# Stitch together
X_profile = np.concatenate([X_left, X_body])
Y_profile = np.concatenate([Y_left, Y_body])

X_cm = X_profile * 100   # convert to cm
Y_cm = Y_profile * 100

# Floor-relative Y (subtract h_cm so floor is at Y=0)
# Y_body is distance below CoM in body frame; in world frame when rocker
# is upright, floor is at Y = h_cm below CoM. So floor-relative height of
# any point is (h_cm - Y_body). But Y_body for the bottom of the rocker
# (theta=0) is exactly h_cm, so floor-relative = 0. Good.
Y_floor_cm = (h_cm * 100) - Y_cm

# ---------------------------------------------------------------------------
# 5. Plot everything
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 10))

# Target torque curve
ax = fig.add_subplot(2, 2, 1)
ax.plot(np.rad2deg(theta_grid), tau_target, 'r-', lw=2.5)
ax.axhline(0, color='gray', lw=0.5)
ax.set_xlabel('heel angle (deg)')
ax.set_ylabel('restoring torque (N$\\cdot$m)')
ax.set_title("Target restoring torque vs heel angle\n(mimics water on hull)")
ax.grid(alpha=0.3)
ax.axvline(45, color='gray', ls=':', alpha=0.5)
ax.text(45, M_peak_target*0.5, '  peak at 45°', fontsize=10)

# Contact offset vs angle
ax = fig.add_subplot(2, 2, 2)
ax.plot(np.rad2deg(theta_grid), x_contact * 100, 'b-', lw=2.5)
ax.set_xlabel('heel angle (deg)')
ax.set_ylabel('contact offset from CoM projection (cm)')
ax.set_title("Step 5: Required contact-point offset\n(where rocker touches ground at each angle)")
ax.grid(alpha=0.3)

# CoM height as it rolls
ax = fig.add_subplot(2, 2, 3)
ax.plot(np.rad2deg(theta_grid), h_above_contact * 100, 'g-', lw=2.5)
ax.set_xlabel('heel angle (deg)')
ax.set_ylabel('CoM height above contact point (cm)')
ax.set_title("CoM rises as it rolls\n(this is the stored potential energy)")
ax.grid(alpha=0.3)

# The actual rocker profile
ax = fig.add_subplot(2, 2, 4)
ax.fill_between(X_cm, Y_floor_cm, 0, alpha=0.15, color='brown')
ax.plot(X_cm, Y_floor_cm, 'k-', lw=2.5)
# Floor line
ax.axhline(0, color='gray', lw=1, ls='--', label='floor')
# CoM
ax.plot(0, h_cm * 100, 'r*', ms=18, label='CoM (upright)')
# Mark contact points at key heel angles
for phi_deg in [0, 15, 30, 45]:
    idx = np.argmin(np.abs(np.rad2deg(theta_grid) - phi_deg))
    xc = X_body[idx] * 100
    yc = Y_floor_cm[len(X_left) + idx]
    ax.plot(xc, yc, 'bo', ms=7)
    ax.annotate(f'{phi_deg}°', (xc, yc),
                textcoords='offset points', xytext=(7, 3), fontsize=10)
    if phi_deg > 0:
        ax.plot(-xc, yc, 'bo', ms=7)
        ax.annotate(f'-{phi_deg}°', (-xc, yc),
                    textcoords='offset points', xytext=(-25, 3), fontsize=10)

ax.set_xlabel('x (cm) - horizontal')
ax.set_ylabel('height above floor (cm)')
ax.set_title("THE ROCKER PROFILE (the shape to cut)")
ax.set_aspect('equal')
ax.grid(alpha=0.3)
ax.legend(loc='upper right')

plt.tight_layout()
plt.savefig('C:/Users/hyouj/OneDrive/바탕 화면/dsgn 308/rocker_v2.png', dpi=120, bbox_inches='tight')
print("Plot saved.")

# ---------------------------------------------------------------------------
# 6. Export CSV
# ---------------------------------------------------------------------------
with open('C:/Users/hyouj/OneDrive/바탕 화면/dsgn 308/rocker_profile.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['# Rocker profile coordinates (v2 - target torque curve)'])
    w.writerow([f'# m_total = {m_total} kg, h_cm = {h_cm*100:.0f} cm, M_peak = {M_peak_target} N.m'])
    w.writerow(['# X (cm): horizontal, 0 = directly below CoM when upright'])
    w.writerow(['# Y_floor (cm): height above the floor'])
    w.writerow(['X_cm', 'Y_above_floor_cm'])
    for x, y in zip(X_cm, Y_floor_cm):
        w.writerow([f'{x:.3f}', f'{y:.3f}'])

# ---------------------------------------------------------------------------
# 7. Summary numbers
# ---------------------------------------------------------------------------
print()
print("=== Rocker profile summary (v2) ===")
print(f"Total system mass:           {m_total:.0f} kg ({m_total*2.20462:.0f} lb)")
print(f"CoM height (upright):        {h_cm*100:.0f} cm ({h_cm*39.37:.1f} in)")
print(f"Peak restoring torque:       {M_peak_target:.0f} N.m at 45 deg heel")
print(f"Max heel reached:            {max_heel_deg:.0f} deg")
print(f"Max contact offset:          {np.max(x_contact)*100:.1f} cm ({np.max(x_contact)*39.37:.1f} in)")
print(f"CoM rise from upright to {max_heel_deg:.0f}° heel: "
      f"{(h_above_contact[-1] - h_cm)*100:.1f} cm")
print()
print(f"Rocker full width:           {(X_cm.max() - X_cm.min()):.1f} cm "
      f"({(X_cm.max() - X_cm.min())/2.54:.1f} in)")
print(f"Rocker height (lowest pt to highest): "
      f"{(Y_floor_cm.max() - Y_floor_cm.min()):.1f} cm "
      f"({(Y_floor_cm.max() - Y_floor_cm.min())/2.54:.1f} in)")
print()
# Stored energy at peak heel
E_peak = m_total * g * (h_above_contact[-1] - h_cm)
print(f"Energy stored at peak heel:  {E_peak:.1f} J")
print(f"(this is how much work the sailor does to reach peak heel)")
print()
print(f"Profile saved to: rocker_profile.csv ({len(X_cm)} points)")
