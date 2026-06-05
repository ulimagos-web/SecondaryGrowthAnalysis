import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from scipy import signal

dataExcel2 = pd.read_csv('data/DATA3_23_26/DATA_21140561.csv')
Mediciones2 = dataExcel2['DR1_Ecomatik']
Time2 = pd.to_datetime(dataExcel2['Time'])
ts2 = pd.Series(Mediciones2.values, index=Time2)

signal_detrended = ts2

# 3. Graficar la Función de Autocorrelación (ACF)
fig, ax = plt.subplots(figsize=(12, 6))

lags_a_mostrar = 28000

plot_acf(signal_detrended, lags=lags_a_mostrar, ax=ax, alpha=0.05)

# Personalización del gráfico
ax.set_title("Grado de Autocorrelación: Ciclos de Crecimiento/Hidratación", fontsize=15)
ax.set_xlabel("Lags (Retrasos temporales)", fontsize=12)
ax.set_ylabel("Coeficiente de Correlación", fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()