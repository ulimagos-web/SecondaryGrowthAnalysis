import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
import statsmodels.api as sm

# 1. CARGA DE DATOS
data_path1 = 'data/DATA3_23_26/DATA_21207559.csv'
data_path2 = 'data/DATA3_23_26/21821957.xlsx'
data_path3 = 'data/DATA3_23_26/DATA_21140561.csv'
data_path4 = 'data/DATA3_23_26/DATA_21168871.csv'
data_path5 = 'data/DATA3_23_26/DATA_21790860.csv'

# Carga de archivos (CSV y Excel)
data1 = pd.read_csv(data_path1)
data2 = pd.read_excel(data_path2)
data3 = pd.read_csv(data_path3)
data4 = pd.read_csv(data_path4)
data5 = pd.read_csv(data_path5)

# 2. PREPARACIÓN Y RECORTE
# Convertir columnas de tiempo
for d in [data1, data2, data3, data4, data5]:
    d['Time'] = pd.to_datetime(d['Time'], format='mixed')

# Índices proporcionados
inicio1, fin1, inicio2, fin2, inicio3, fin3, inicio4, fin4, inicio5, fin5 = \
    2292+72, 24323+72, 2233, 24264+72, 2292+72, 24323+72, 2291+72, 24322+72, 6474+72, 28506+72 

# Aplicar recortes y resetear índices para alineación por posición
s1_raw = data1['DR1_Ecomatik'].iloc[inicio1:fin1].reset_index(drop=True)
s2_raw = data2['DR1_Ecomatik'].iloc[inicio2:fin2].reset_index(drop=True)
s3_raw = data3['DR1_Ecomatik'].iloc[inicio3:fin3].reset_index(drop=True)
s4_raw = data4['DR1_Ecomatik'].iloc[inicio4:fin4].reset_index(drop=True)
s5_raw = data5['DR1_Ecomatik'].iloc[inicio5:fin5].reset_index(drop=True)

# Lista de sensores a comparar contra S1
sensores_comparar = [
    (s2_raw, "21821957"), 
    (s3_raw, "21140561"), 
    (s4_raw, "21168871"), 
    (s5_raw, "21790860")
]

# 3. BUCLE DE PROCESAMIENTO Y GRÁFICAS
for s_target, nombre_target in sensores_comparar:
    print(f"\nAnalizando Sincronía: Sensor 1 vs {nombre_target}...")
    
    # Alineación y limpieza de NaNs (Vital para STL)
    df_pair = pd.concat([s1_raw, s_target], axis=1).dropna()
    df_pair.columns = ['Ref', 'Target']
    
    # Obtención de componentes estacionales (STL)
    res_ref = STL(df_pair['Ref'], period=144, seasonal=13, robust=True).fit()
    res_target = STL(df_pair['Target'], period=144, seasonal=13, robust=True).fit()
    
    s_ref_seasonal = res_ref.seasonal
    s_target_seasonal = res_target.seasonal

    # Cálculo de Correlación por Lags (0 a 300)
    lags = np.arange(0, 301)
    r2_values = []

    for lag in lags:
        target_shifted = s_target_seasonal.shift(lag)
        df_temp = pd.concat([s_ref_seasonal, target_shifted], axis=1).dropna()
        
        X = sm.add_constant(df_temp.iloc[:, 1])
        y = df_temp.iloc[:, 0]
        model = sm.OLS(y, X).fit()
        r2_values.append(model.rsquared)

    # Identificación del Lag Óptimo
    max_r2 = max(r2_values)
    best_lag = lags[np.argmax(r2_values)]

    # 4. GRÁFICAS POR PAR
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle(f"Análisis de Sincronía: Sensor 21207559 vs {nombre_target}", fontsize=16)

    # Gráfica de Ciclos Diarios (Primeros 1000 puntos para detalle)
    ax1.plot(s_ref_seasonal[:1000], label='Ref (21207559)', color='seagreen', lw=1.5)
    ax1.plot(s_target_seasonal[:1000], label=f'Target ({nombre_target})', color='darkorange', alpha=0.7)
    ax1.set_title("Comparación de Ciclos Diarios (Zoom)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Gráfica de R² por Lag
    ax2.plot(lags, r2_values, color='darkblue', lw=2)
    ax2.axvline(best_lag, color='red', linestyle='--', label=f'Lag Óptimo: {best_lag} ({best_lag*10} min)')
    ax2.set_title(f"Sincronía Máxima: $R^2 = {max_r2:.4f}$")
    ax2.set_xlabel("Lag (periodos de 10 min)")
    ax2.set_ylabel("$R^2$")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()