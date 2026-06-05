import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.seasonal import MSTL , DecomposeResult
from pandas.plotting import register_matplotlib_converters

dataExcel1 = pd.read_excel('data/DATA3_23_26/21821959_1.xlsx')
dataExcel2 = pd.read_excel('data/DATA3_23_26/21821933.xlsx')
Mediciones1 = dataExcel1['DR1_Ecomatik']
Time1 = pd.to_datetime(dataExcel1['Time']) 

Mediciones2 = dataExcel2['DR1_Ecomatik']
Time2 = pd.to_datetime(dataExcel2['Time'])

ts1 = pd.Series(Mediciones1.values,index=Time1)
Mstl_1= MSTL(ts1, periods=[6*24, 6*26])
res = Mstl_1.fit()

#ts2 = pd.Series(Mediciones2.values,index=Time2)
#Mstl_2= MSTL(ts2, periods=[6*24, 6*24*7])
#res2 = Mstl_2.fit()
 
fig = res.plot()
fig.set_size_inches(12,10)
axes = fig.get_axes()

nombres = ["Medición original", "Tendencia de crecimiento", "Ciclos diarios", "Ciclo semanal", "Residuo"]

for i, ax in enumerate(axes):
    ax.set_title(nombres[i])
    ax.grid(True, which="major", alpha=0.8)
    ax.minorticks_on()
    ax.grid(True, which="minor", alpha= 0.4)

fig.suptitle("Descomposición MSTL Datalogger 2182159")
plt.tight_layout()
plt.show()
""" 
fig = res2.plot()
fig.set_size_inches(12,10)
axes = fig.get_axes()

nombres = ["Medición original", "Tendencia de crecimiento", "Ciclos diarios", "Ciclo semanal", "Residuo"]

for i, ax in enumerate(axes):
    ax.set_title(nombres[i])
    ax.grid(True, which="major", alpha=0.8)
    ax.minorticks_on()
    ax.grid(True, which="minor", alpha= 0.4)

fig.suptitle("Descomposición MSTL Datalogger 21821933")
plt.tight_layout()
plt.show()
"""