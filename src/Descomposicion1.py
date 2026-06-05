import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.seasonal import MSTL , DecomposeResult
from pandas.plotting import register_matplotlib_converters
dataExcel1 = pd.read_excel('data/DATA3_23_26/21821959_1.xlsx')


Mediciones1 = dataExcel1['DR1_Ecomatik']
Time1 = pd.to_datetime(dataExcel1['Time']) 

 
ts1 = pd.Series(Mediciones1.values,index=Time1)
plt.figure(1)
plt.subplot(4,1,1)
plt.plot(ts1, label="Serie original")
plt.title("Datalogger 21821959_1 ")
Descomposicion1 =seasonal_decompose(ts1, model='additive', period = 6*24)

plt.plot(Descomposicion1.trend, "r", label=" Tendendica aditiva" )
plt.legend()  
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
#plt.show()

plt.subplot(4,1,2)
#plt.figure(figsize=(12,3))
plt.plot(Descomposicion1.seasonal,"g", label="Adición temporal")
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
plt.legend()
#plt.show()

sma_window1 = 6
sma1= ts1.rolling(window=sma_window1).mean()
ema_window1 = 6*24
ema1 = ts1.ewm(span=ema_window1, adjust=False).mean()

plt.subplot(4,1,3)
plt.plot(ts1, label='Original Time Series')
plt.plot(sma1, label=f'{sma_window1}-Hora SMA')
plt.plot(ema1, label=f'{ema_window1}-Dia EMA')
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)

plt.legend()
plt.tight_layout()




MedicionesSinTendencia1 = Mediciones1.values - Descomposicion1.trend

print(len(Mediciones1))
print(len(MedicionesSinTendencia1))

plt.subplot(4,1,4)
plt.plot(Time1, MedicionesSinTendencia1, label="Serie sin tendencia")
plt.title("Datalogger 21821933 ")
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
plt.show()

transformadaFourier = np.fft.fft(Descomposicion1.seasonal)
frecuencias = np.fft.fftfreq(len(Time1),1/(len(Time1)*10)) 

plt.vlines(frecuencias,0,np.abs(transformadaFourier),)
plt.title("Transformada de Fourier")
plt.xlabel("Frecuencia(min)")
plt.ylabel("Magnitude")
#plt.xlim(-1000, len(Time1)*6)
plt.tight_layout()
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
plt.show()

Mstl_1= MSTL(ts1, periods=[6*24, 6*24*7])
res = Mstl_1.fit()
 
ax = res.plot()
ax.set_size_inches(12,10)
plt.tight_layout()
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
plt.title("Descomposición multitemporal usando LOESS")
plt.show()

#------------Datalogger21821933------------------
"""
ts2 = pd.Series(Mediciones2.values,index=Time2)
plt.figure(1)
plt.subplot(3,1,1)
plt.plot(ts2, label="Serie original")
plt.title("Datalogger 21821933 ")
Descomposicion2 =seasonal_decompose(ts2, model='additive', period = 60*24)

plt.plot(Descomposicion2.trend, "r", label=" Tendendica aditiva" )
plt.legend()  
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)

plt.subplot(3,1,2)
plt.plot(Descomposicion2.seasonal,"g", label="Adición temporal")
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)
plt.legend()

sma_window2 = 60
sma2= ts2.rolling(window=sma_window1).mean()
ema_window2 = 60*24
ema2 = ts2.ewm(span=ema_window1, adjust=False).mean()

plt.subplot(3,1,3)
plt.plot(ts2, label='Original Time Series')
plt.plot(sma2, label=f'{sma_window1}-Hora SMA')
plt.plot(ema2, label=f'{ema_window1}-Dia EMA')
plt.minorticks_on()
plt.grid(which='major', linewidth=0.8, color='gray', alpha=0.8)
plt.grid(which='minor', linewidth=0.5, color='lightgray', alpha=0.5)

plt.legend()
plt.tight_layout()
plt.show()
 """

