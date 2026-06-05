import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

# 1. Carga y preparación de datos
data_path = 'data/DATA3_23_26/DATA_21140561.csv'
data = pd.read_csv(data_path)

# Convertir tiempo y crear serie (con tendencia original)
data['Time'] = pd.to_datetime(data['Time'], format='mixed')
ts = pd.Series(data['DR1_Ecomatik'].values, index=data['Time'])

stl = STL(ts, period=144, seasonal=13, robust=True)
result = stl.fit()


# --- VENTANA 1: Autocorrelación (ACF) ---3
plt.figure(figsize=(12, 6))
ax1 = plt.gca() # Obtener el eje actual de esta figura

# Lags para ver la tendencia a largo plazo
plot_acf(result.seasonal, lags=8000, ax=ax1, alpha=0.05, color='royalblue', 
         vlines_kwargs={"colors": 'royalblue', "alpha": 0.1})

ax1.set_title("Ventana 1: Función de Autocorrelación (ACF)", fontsize=14, weight='bold')
ax1.set_xlabel("Lags (Retrasos)", fontsize=11)
ax1.set_ylabel("Correlación", fontsize=11)
ax1.grid(True, alpha=0.3)

# --- VENTANA 2: Autocorrelación Parcial (PACF) ---
plt.figure(figsize=(12, 6))
ax2 = plt.gca() # Obtener el eje actual de esta nueva figura

# Lags para ver relaciones directas
plot_pacf(result.seasonal, lags=2000, ax=ax2, method='ywm', color='forestgreen', 
          vlines_kwargs={"colors": 'forestgreen', "alpha": 0.1})

ax2.set_title("Ventana 2: Función de Autocorrelación Parcial (PACF)", fontsize=14, weight='bold')
ax2.set_xlabel("Lags (Retrasos)", fontsize=11)
ax2.set_ylabel("Correlación", fontsize=11)
ax2.grid(True, alpha=0.3)

# Mostrar ambas ventanas
plt.show()