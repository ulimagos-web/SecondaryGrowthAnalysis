import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.seasonal import MSTL , DecomposeResult
from pandas.plotting import register_matplotlib_converters


dataExcel2 = pd.read_csv('data/DATA3_23_26/DATA_21790860.csv')
Mediciones2 = dataExcel2['DR1_Ecomatik']
for x in range(4176):
    Mediciones2[x]=Mediciones2[x]-4674.12
Time2 = pd.to_datetime(dataExcel2['Time'])

ts2 = pd.Series(Mediciones2.values,index=Time2)
Mstl_2= MSTL(ts2, periods=[6*24, 6*24*7])
res2 = Mstl_2.fit() 
fig = res2.plot()
fig.set_size_inches(12,10)
axes = fig.get_axes()
nombres = ["Medición original", "Tendencia de crecimiento", "Ciclos diarios", "Ciclo semanal", "Residuo"]
plt.figure(1)
for i, ax in enumerate(axes):
    ax.set_title(nombres[i])
    ax.grid(True, which="major", alpha=0.8)
    ax.minorticks_on()
    ax.grid(True, which="minor", alpha= 0.4)

fig.suptitle("Descomposición MSTL Datalogger 21790860")
plt.tight_layout()

SerieDiaria = res2.seasonal['seasonal_144']
n=len(SerieDiaria)
print(n)
d=10
transformadaFourier = np.fft.fft(SerieDiaria)
frecuencias = n*10/ np.fft.fftfreq(n,1/(n))
plt.figure(2)
plt.vlines(frecuencias,0,np.abs(transformadaFourier),)
plt.title("Transformada de fourier")
plt.xlabel("Minutos (Hz)")
plt.ylabel("Magnitud")
plt.grid()
plt.xlim(0, 3000)
plt.tight_layout()

plt.figure(3)
plt.plot(SerieDiaria, "r", label="Series de ciclos diarios" )
plt.legend()  
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
plt.show()