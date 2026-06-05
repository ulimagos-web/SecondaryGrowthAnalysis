import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyEMD import EMD
from scipy.signal import hilbert


def obtener_hht_limpio(señal, t_minutos, pad=200):
    """Aplica la Transformada de Hilbert evitando el efecto de borde."""
    # Extensión por espejo
    inicio = señal[:pad][::-1]
    fin = señal[-pad:][::-1]
    señal_ext = np.concatenate([inicio, señal, fin])
    
    # Señal Analítica
    z = hilbert(señal_ext)
    z = z[pad:-pad] 
    
    amplitud = np.abs(z)
    fase = np.unwrap(np.angle(z))
    
    # Cálculo de Frecuencia Instantánea (Ciclos/Minuto)
    dt = np.diff(t_minutos)
    dt[dt == 0] = 1e-9 # Evitar división por cero
    frec_inst = np.diff(fase) / (2.0 * np.pi * dt)
    
    return frec_inst, amplitud[1:]

# --- 2. CARGA Y PREPARACIÓN DE DATOS ---
path_excel = 'data/DATA3_23_26/21821959_1.xlsx'
data = pd.read_excel(path_excel).dropna(subset=['DR1_Ecomatik', 'Time'])

y = data['DR1_Ecomatik'].values
Time2 = pd.to_datetime(data['Time'])

# Tiempo numérico en minutos para los cálculos de frecuencia
t_minutos = (Time2 - Time2.iloc[0]).dt.total_seconds() / 60

# --- 3. EJECUCIÓN DEL EMD (Descomposición) ---
emd = EMD()
IMFs = emd(y)
n_imfs = IMFs.shape[0]

# --- 4. VISUALIZACIÓN 1: DESCOMPOSICIÓN EN IMFs ---
fig1, axes = plt.subplots(n_imfs + 1, 1, figsize=(12, 2 * n_imfs), sharex=True)

# Señal Original
axes[0].plot(Time2, y, color='black', lw=1)
axes[0].set_title("Señal Original (Dendrometría)")
axes[0].set_ylabel("µm")

# Capas IMFs
for i in range(n_imfs):
    axes[i+1].plot(Time2, IMFs[i], color='teal', lw=1)
    axes[i+1].set_ylabel(f"IMF {i+1}")
    if i == n_imfs - 1:
        axes[i+1].set_title("Residuo (Tendencia de Crecimiento)")

plt.xlabel("Línea de Tiempo")
plt.tight_layout()

# --- 5. VISUALIZACIÓN 2: ESPECTRO DE HILBERT (ESCALA DE HORAS) ---
plt.figure(figsize=(12, 8))

# Iteramos sobre los IMFs más relevantes (omitimos el residuo final)
for i in range(min(5, n_imfs - 1)):
    f, a = obtener_hht_limpio(IMFs[i], t_minutos.values)
    
    # Filtro para evitar periodos infinitos o frecuencias negativas
    mask = f > 0.00001 
    f_valida = f[mask]
    t_valido = Time2[1:][mask]
    a_valida = a[mask]
    
    # CONVERSIÓN: Periodo (Horas) = (1 / f_minutos) / 60
    periodo_horas = (1 / f_valida) / 60
    
    # Graficamos con scatter (Rojo = Alta Energía, Azul = Baja Energía)
    plt.scatter(t_valido, periodo_horas, c=a_valida, s=2, cmap='RdBu_r', alpha=0.6)

# --- CONFIGURACIÓN ESTÉTICA DEL ESPECTRO ---

# Línea de referencia en 24 horas (Ciclo Circadiano)
plt.axhline(y=24, color='darkgreen', linestyle='--', lw=2, label='Ciclo de 24 horas')

# Escala Logarítmica para ver desde minutos hasta días simultáneamente
plt.yscale('log')

# Etiquetas personalizadas para el eje Y (Periodos comunes)
etiquetas_y = [0.5, 1, 2, 4, 12, 24, 48, 168]
nombres_y = ['30m', '1h', '2h', '4h', '12h', '24h', '48h', '1 semana']
plt.yticks(etiquetas_y, nombres_y)

plt.title("Espectro de Hilbert: Periodos de Actividad del Árbol", fontsize=14)
plt.ylabel("Longitud de Onda / Periodo (Horas)", fontsize=12)
plt.xlabel("Fecha de Medición", fontsize=12)
plt.ylim(0.2, 200) # Zoom desde 12 minutos hasta ~8 días

plt.colorbar(label='Amplitud (Intensidad de la señal)')
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()