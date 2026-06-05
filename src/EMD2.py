import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, chirp
duration, fs = 1, 400  # 1 s signal with sampling frequency of 400 Hz
t = np.arange(int(fs*duration)) / fs  # timestamps of samples
signal = chirp(t, 20, 1, 20)
signal2= chirp(t, 40, 1, 40)
signal =  np.concatenate((signal,signal2))
t = np.arange(int(fs*duration*2)) / fs

analytic_signal = hilbert(signal)
amplitude_envelope = np.abs(analytic_signal)
instantaneous_phase = np.unwrap(np.angle(analytic_signal))
instantaneous_frequency = np.diff(instantaneous_phase) / (2.0*np.pi) * fs
fig, (ax0, ax1) = plt.subplots(nrows=2, sharex='all', tight_layout=True)
ax0.set_title("Frequency-Switched Signal")
ax0.set_ylabel("Amplitude")
ax0.plot(t, signal, label='Signal')

ax0.legend()
ax1.set(xlabel="Time in seconds", ylabel="Frequency in Hz", ylim=(0, 120))
ax1.plot(t[1:], instantaneous_frequency, 'C2-', label='Instantaneous Frequency')
ax1.legend()
ax1.grid()
plt.show()