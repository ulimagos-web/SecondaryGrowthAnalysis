import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from vmdpy import VMD
from PyEMD import EMD
from scipy.fft import fft, fftfreq

dataExcel2 = pd.read_csv('data/DATA3_23_26/DATA_21140561.csv')
Mediciones2 = dataExcel2['DR1_Ecomatik']
Time2 = pd.to_datetime(dataExcel2['Time'])
ts2 = pd.Series(Mediciones2.values, index=Time2)

total_puntos = len(ts2)
medio = total_puntos // 2
inicio = medio - 1500
fin = medio + 1500
ts2_central = ts2.iloc[inicio:fin]

t = Time2                    #ts2_central.index 
signal = ts2 -min(ts2)              #ts2_central.values


# VMD: The Conductor's Settings
K = 3          # Three instruments in our ensemble
alpha = 500   # Low bandwidth constraint for better separation
tau = 0        # Crystal clear, no noise tolerance
DC = 1         # No constant drone notes
init = 1       # Fair start for all instruments
tol = 1e-7     # Studio-grade precision

# VMD performs its magic
u, u_hat, omega = VMD(signal, alpha, tau, K, DC, init, tol)

# EMD takes its improvisational approach
emd = EMD()
imfs = emd.emd(signal, t, max_imf=3)
# Create the main comparison plot
fig = plt.figure(figsize=(12, 8), constrained_layout=False)
gs = fig.add_gridspec(4, 2, height_ratios=[0.8, 1, 1, 1], hspace=0.4, wspace=0.3)

# Plot original signal at the top
ax_signal = fig.add_subplot(gs[0, :])
ax_signal.plot(t, signal, 'k', lw=1.5, alpha=0.7)
ax_signal.set_title('Test Signal: 3 Sinusoids (25, 45, 90 Hz) + Noise', fontsize=14, weight='bold', pad=15)
ax_signal.set_ylabel('Amplitude', fontsize=11)
ax_signal.grid(True, alpha=0.3)
  # Show first 200ms for clarity

# Add component annotations
ax_signal.text(0.05, 0.85, '25 Hz', transform=ax_signal.transAxes, 
               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
ax_signal.text(0.15, 0.85, '45 Hz', transform=ax_signal.transAxes,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
ax_signal.text(0.25, 0.85, '90 Hz', transform=ax_signal.transAxes,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))

# Create subplots for modes
axes = []
for i in range(1, 4):
    axes.append([fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])])

mode_titles = ["Mode 1", "Mode 2", "Mode 3"]
colors_emd = ['#1f77b4', '#2ca02c', '#d62728']
colors_vmd = ['#ff7f0e', '#ff9896', '#ffbb78']

# VMD typically orders modes from low to high frequency
# EMD orders from high to low frequency
vmd_order = [0, 1, 2]  # VMD: low to high

# Plot decomposed modes
for idx, vmd_idx in enumerate(vmd_order):
    # Calculate consistent y-limits
    y_min = min(imfs[idx].min(), u[vmd_idx].min())
    y_max = max(imfs[idx].max(), u[vmd_idx].max())
    y_range = y_max - y_min
    y_margin = y_range * 0.1
    
    # EMD
    axes[idx][0].plot(t[:200], imfs[idx][:200], lw=1.5, color=colors_emd[idx])
    axes[idx][0].set_ylabel(mode_titles[idx], fontsize=12, rotation=0, labelpad=40, weight='bold')
    axes[idx][0].set_ylim(y_min - y_margin, y_max + y_margin)
    axes[idx][0].grid(True, alpha=0.3)
    
    # VMD
    axes[idx][1].plot(t[:200], u[vmd_idx][:200], lw=1.5, color=colors_vmd[idx])
    axes[idx][1].set_ylim(y_min - y_margin, y_max + y_margin)
    axes[idx][1].grid(True, alpha=0.3)

# Set titles
axes[0][0].set_title('EMD\n(Empirical Mode Decomposition)', fontsize=13, weight='bold', color='#1f77b4')
axes[0][1].set_title('VMD\n(Variational Mode Decomposition)', fontsize=13, weight='bold', color='#ff7f0e')

# Set x-labels
axes[-1][0].set_xlabel('Time (s)', fontsize=11)
axes[-1][1].set_xlabel('Time (s)', fontsize=11)

# Add key takeaway box
plt.savefig('emd_vmd_comparison.png', dpi=300, bbox_inches='tight')
plt.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.15, hspace=0.4)
plt.show()



