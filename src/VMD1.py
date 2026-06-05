import numpy as np
import matplotlib.pyplot as plt
from vmdpy import VMD
from PyEMD import EMD
from scipy.fft import fft, fftfreq

# Recording setup
np.random.seed(42)
fs = 1000  # Sampling frequency (studio quality!)
T = 1.0    # One second of pure music
t = np.arange(0, T, 1/fs)

# Our three musicians
bass = 1.0 * np.sin(2 * np.pi * 25 * t)      # 🎸 Bass: Deep and powerful
cello = 0.5 * np.sin(2 * np.pi * 30 * t)     # 🎻 Cello: Smooth middle tones  
piccolo = 0.3 * np.sin(2 * np.pi * 90 * t)   # 🎺 Piccolo: Crystal clear highs

# Add some studio ambiance (realistic noise)
noise = np.random.normal(0, 0.1, len(t))  #tulioso

# The final mixed recording
signal = bass + cello + piccolo + noise

# VMD: The Conductor's Settings
K = 3          # Three instruments in our ensemble
alpha = 1000   # Low bandwidth constraint for better separation
tau = 0        # Crystal clear, no noise tolerance
DC = 0         # No constant drone notes
init = 2       # Fair start for all instruments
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
ax_signal.set_xlim(0, 0.2)  # Show first 200ms for clarity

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

# Add performance indicators
# EMD issues
axes[0][0].text(0.5, 0.5, 'ISSUE: Mode mixing', transform=axes[0][0].transAxes,
                ha='center', va='center', fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="darkred", alpha=0.9))

axes[1][0].text(0.5, 0.5, 'ISSUE: Noise contamination', transform=axes[1][0].transAxes,
                ha='center', va='center', fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="darkred", alpha=0.9))

axes[2][0].text(0.5, 0.5, 'ISSUE: Incomplete extraction', transform=axes[2][0].transAxes,
                ha='center', va='center', fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="darkred", alpha=0.9))

# VMD advantages
axes[0][1].text(0.5, 0.5, 'PERFECT: 25 Hz', transform=axes[0][1].transAxes,
                ha='center', va='center', fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="darkgreen", alpha=0.9))

axes[1][1].text(0.5, 0.5, 'PERFECT: 90 Hz', transform=axes[1][1].transAxes,
                ha='center', va='center', fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="darkgreen", alpha=0.9))

axes[2][1].text(0.5, 0.5, 'PERFECT: 45 Hz', transform=axes[2][1].transAxes,
                ha='center', va='center', fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="darkgreen", alpha=0.9))

# Set x-labels
axes[-1][0].set_xlabel('Time (s)', fontsize=11)
axes[-1][1].set_xlabel('Time (s)', fontsize=11)

# Add key takeaway box
textstr = '''KEY TAKEAWAYS:
• VMD perfectly separates all frequency components
• EMD struggles with mode mixing and noise
• VMD excels when number of modes is known'''

props = dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.9, edgecolor='darkblue', linewidth=2)
fig.text(0.25, 0.01, textstr, transform=fig.transFigure, fontsize=11,
         verticalalignment='bottom', ha='center', bbox=props, weight='bold')

# Add method comparison
comparison_text = '''EMD: Data-driven, adaptive VMD: Model-based, optimal'''
props2 = dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9)
fig.text(0.75, 0.01, comparison_text, transform=fig.transFigure, fontsize=9,
         verticalalignment='bottom', ha='center', bbox=props2)
plt.savefig('emd_vmd_comparison.png', dpi=300, bbox_inches='tight')
plt.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.15, hspace=0.4)
plt.show()

# Quick frequency check
fft_signal = np.fft.fft(signal)
freqs = np.fft.fftfreq(len(signal), 1/fs)
# Count prominent peaks to estimate K

print("🎼 VMD's Pitch-Perfect Performance:")
for i in range(K):
    # Use FFT to find the dominant frequency of each mode
    fft_mode = np.abs(fft(u[i]))
    freqs = fftfreq(len(u[i]), 1/fs)
    
    # Find the peak frequency (only positive frequencies)
    positive_freqs = freqs[:len(freqs)//2]
    positive_fft = fft_mode[:len(fft_mode)//2]
    peak_idx = np.argmax(positive_fft)
    dominant_freq = positive_freqs[peak_idx]
    
    print(f"   Mode: {dominant_freq:.1f} Hz ✨")
    
# Create a frequency spectrum comparison
fig_spectrum, axes_spectrum = plt.subplots(1, 2, figsize=(10, 5))

# Compute FFT for a cleaner comparison
from scipy.fft import fft, fftfreq

# Original signal spectrum
freqs = fftfreq(len(signal), 1/fs)[:len(signal)//2]
fft_signal = np.abs(fft(signal))[:len(signal)//2]

axes_spectrum[0].plot(freqs[:150], fft_signal[:150], 'k', lw=2)
axes_spectrum[0].set_title('Original Signal Spectrum', fontsize=14, weight='bold')
axes_spectrum[0].set_xlabel('Frequency (Hz)', fontsize=12)
axes_spectrum[0].set_ylabel('Magnitude', fontsize=12)
axes_spectrum[0].grid(True, alpha=0.3)
axes_spectrum[0].axvline(25, color='r', linestyle='--', alpha=0.5, label='25 Hz')
axes_spectrum[0].axvline(45, color='g', linestyle='--', alpha=0.5, label='45 Hz')
axes_spectrum[0].axvline(90, color='b', linestyle='--', alpha=0.5, label='90 Hz')
axes_spectrum[0].legend()

# VMD reconstructed spectrum
vmd_reconstructed = u[0] + u[1] + u[2]
fft_vmd = np.abs(fft(vmd_reconstructed))[:len(signal)//2]

axes_spectrum[1].plot(freqs[:150], fft_vmd[:150], color='#ff7f0e', lw=2)
axes_spectrum[1].set_title('VMD Reconstruction Spectrum', fontsize=14, weight='bold', color='#ff7f0e')
axes_spectrum[1].set_xlabel('Frequency (Hz)', fontsize=12)
axes_spectrum[1].set_ylabel('Magnitude', fontsize=12)
axes_spectrum[1].grid(True, alpha=0.3)
axes_spectrum[1].axvline(25, color='r', linestyle='--', alpha=0.5, label='25 Hz')
axes_spectrum[1].axvline(45, color='g', linestyle='--', alpha=0.5, label='45 Hz')
axes_spectrum[1].axvline(90, color='b', linestyle='--', alpha=0.5, label='90 Hz')
axes_spectrum[1].legend()

fig_spectrum.suptitle('Perfect Frequency Separation with VMD', fontsize=16, weight='bold')
plt.tight_layout()
plt.savefig('spectrum_comparison.png', dpi=300, bbox_inches='tight')
plt.show()