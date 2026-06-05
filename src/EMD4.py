import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyEMD import EMD
from scipy.signal import hilbert

# 1. FUNCIÓN DE APOYO: Hilbert con Espejo
def obtener_hht_limpio(señal, t_numerico, pad=200):
    inicio = señal[:pad][::-1]
    fin = señal[-pad:][::-1]
    señal_ext = np.concatenate([inicio, señal, fin])
    z = hilbert(señal_ext)
    z = z[pad:-pad] 
    amplitud = np.abs(z)
    fase = np.unwrap(np.angle(z))
    dt = np.diff(t_numerico)
    dt[dt == 0] = 1e-9 
    frec_inst = np.diff(fase) / (2.0 * np.pi * dt)
    return frec_inst, amplitud[1:]

# 2. CARGA Y PREPARACIÓN DE DATOS
dataExcel2 = pd.read_excel('data/DATA3_23_26/21821959_1.xlsx')
dataExcel2 = dataExcel2.dropna(subset=['DR1_Ecomatik', 'Time'])

y = dataExcel2['DR1_Ecomatik'].values
Time2 = pd.to_datetime(dataExcel2['Time'])
# Tiempo en minutos para el cálculo matemático
t_minutos = (Time2 - Time2.iloc[0]).dt.total_seconds() / 60

# 3. EJECUTAR EMD
emd = EMD()
IMFs = emd(y)
n_imfs = IMFs.shape[0]

# --- GRÁFICA 1: DESCOMPOSICIÓN EN IMFs ---
fig1, axes = plt.subplots(n_imfs + 1, 1, figsize=(12, 2 * n_imfs), sharex=True)

# Señal Original
axes[0].plot(Time2, y, color='black', lw=1)
axes[0].set_title("Señal Original (Dendrometría)")
axes[0].set_ylabel("µm")

# Graficar cada IMF
for i in range(n_imfs):
    axes[i+1].plot(Time2, IMFs[i], color='teal', lw=1)
    axes[i+1].set_ylabel(f"IMF {i+1}")
    if i == n_imfs - 1:
        axes[i+1].set_title("Residuo (Tendencia de Crecimiento)")

plt.xlabel("Tiempo")
plt.tight_layout()

# --- GRÁFICA 2: ESPECTRO DE HILBERT (Colores Rojo a Azul) ---
plt.figure(figsize=(12, 7))

# Graficamos los IMFs más relevantes (omitimos el primero si es puro ruido)

f, a = obtener_hht_limpio(IMFs[4], t_minutos.values)
    # cmap='RdBu_r' para ir de Rojo (Alta energía) a Azul (Baja)
plt.scatter(Time2[1:], 1/f, c=a, s=1.5, cmap='RdBu_r', alpha=0.5)

plt.title("Espectrograma de Hilbert: Frecuencias de Crecimiento", fontsize=14)
plt.ylabel("Frecuencia ")

plt.colorbar(label='Amplitud (Energía)')
plt.grid(True, alpha=0.2)
plt.show()