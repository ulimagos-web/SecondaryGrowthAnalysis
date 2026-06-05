import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
import statsmodels.api as sm
import warnings

# Ignorar advertencias matemáticas inofensivas de división por cero
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 1. CONFIGURACIÓN DE SENSORES
sensores_config = {
    "S1": {'path': 'data/DATA3_23_26/DATA_21207559.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': False},
    "S2": {'path': 'data/DATA3_23_26/21821957.xlsx', 'tipo': 'excel', 'ini': 2233, 'fin': 24264, 'plus_7000': False},
    "S3": {'path': 'data/DATA3_23_26/DATA_21140561.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': False},
    "S4": {'path': 'data/DATA3_23_26/DATA_21168871.csv', 'tipo': 'csv', 'ini': 2291 + 72, 'fin': 24322 + 72, 'plus_7000': False}
}

# Paleta de colores taxonómica
colores_sensores = {
    "S1": "goldenrod",   # Abedul
    "S2": "forestgreen", # Haya S2
    "S3": "limegreen",   # Haya S3
    "S4": "saddlebrown"  # Pino
}

path_clima = 'data/DATA3_23_26/Clima_raw.csv'
data_clima_master = pd.read_csv(path_clima)

# 2. FUNCIÓN ASHRAE
def calcular_VPD_completo(T, RH):
    Tk = T + 273.15
    phi = RH / 100
    A_low = [-5.6745359E03, 6.3925247E00, -9.6778430E-03, 6.2215701E-07, 2.0747825E-09, -9.4840240E-13, 4.1635019E00]
    A_high = [-5.8002206E03, 1.3914993E0, -4.8640239E-02, 4.1764768E-05, -1.4452093E-08, 0.0, 6.5459673E0]
    A = [np.where(T < 0, l, h) for l, h in zip(A_low, A_high)]
    log_pvs = (A[0]/Tk) + A[1] + (A[2]*Tk) + (A[3]*(Tk**2)) + (A[4]*(Tk**3)) + (A[5]*(Tk**4)) + (A[6]*np.log(Tk))
    return (np.exp(log_pvs) * (1 - phi)) / 1000


# =============================================================================
# INICIALIZACIÓN DE VENTANAS MAESTRAS (Antes del bucle)
# =============================================================================

# Lienzo 1: Oscilaciones Diarias de los 4 sensores en una sola gráfica
fig_osc, ax_osc = plt.subplots(figsize=(14, 6))
fig_osc.suptitle('Oscilaciones Diarias del Crecimiento Secundario (Comparativa)', fontsize=14, fontweight='bold')
ax_osc.set_xlabel('Tiempo (Días)')
ax_osc.set_ylabel('Crecimiento estacional ($\mu m$)')
ax_osc.grid(True, alpha=0.4)

# Lienzo 2: R^2 de los 4 sensores divididos por variable climática
fig_r2, axs_r2 = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
fig_r2.suptitle('Análisis de Latencia Fisiológica ($R^2$) y Sincronía Interespecífica', fontsize=14, fontweight='bold')

titulos_clima = ['VPD (kPa)', 'Temperatura (°C)', 'Humedad Relativa (%)']
for i in range(3):
    axs_r2[i].set_title(f'Lag vs {titulos_clima[i]}')
    axs_r2[i].set_xlabel('Lag (Intervalos de 10 min)')
    axs_r2[i].grid(True, alpha=0.3)
axs_r2[0].set_ylabel('Coeficiente de Determinación ($R^2$)')


# 3. BUCLE DE ANÁLISIS
for s_id, cfg in sensores_config.items():
    print(f"--- Extrayendo y procesando {s_id} ---")
    color_sensor = colores_sensores[s_id]
    
    offset_7k = 7000 if cfg['plus_7000'] else 0
    c_ini, c_fin = 271044 + offset_7k, 293075
    s_ini, s_fin = cfg['ini'] + offset_7k, cfg['fin']
    
    df_c = data_clima_master.iloc[c_ini:c_fin].reset_index(drop=True)
    df_s = pd.read_csv(cfg['path']) if cfg['tipo'] == 'csv' else pd.read_excel(cfg['path'])
    s_raw = df_s['DR1_Ecomatik'].iloc[s_ini:s_fin].reset_index(drop=True)
    
    df_c['VPD'] = calcular_VPD_completo(df_c['TT_10'], df_c['RF_10'])
    df_pair = pd.concat([df_c[['VPD', 'TT_10', 'RF_10']], s_raw], axis=1).dropna().reset_index(drop=True)
    df_pair.columns = ['VPD', 'Temp', 'Hum', 'Growth']
    
    # Descomposición STL
    s_growth = STL(df_pair['Growth'], period=144, seasonal=13).fit().seasonal
    s_vpd = STL(df_pair['VPD'], period=144, seasonal=13).fit().seasonal
    s_temp = STL(df_pair['Temp'], period=144, seasonal=13).fit().seasonal
    s_hum = STL(df_pair['Hum'], period=144, seasonal=13).fit().seasonal

    # --- DIBUJAR OSCILACIONES EN EL LIENZO 1 ---
    tiempo_dias = np.arange(len(s_growth)) / 144.0 
    ax_osc.plot(tiempo_dias, s_growth.values, label=f'{s_id}', color=color_sensor, alpha=0.8, linewidth=1.5)

    # --- CALCULAR Y DIBUJAR LAGS R^2 EN EL LIENZO 2 ---
    clima_vars = [s_vpd, s_temp, s_hum]
    lags = np.arange(0, 140)
    
    for i, s_clima in enumerate(clima_vars):
        r2_vals = []
        for lag in lags:
            clima_shifted = s_clima.shift(lag)
            temp_df = pd.concat([s_growth, clima_shifted], axis=1).dropna()
            
            # Cálculo de R2 (OLS)
            model = sm.OLS(temp_df.iloc[:,0], sm.add_constant(temp_df.iloc[:,1])).fit()
            r2_vals.append(model.rsquared)
            
        # Trazar la curva del sensor actual en el panel de clima correspondiente
        axs_r2[i].plot(lags, r2_vals, label=f'{s_id}', color=color_sensor, linewidth=2)
        
        # Marcar visualmente el pico máximo con un punto
        best_lag = lags[np.argmax(r2_vals)]
        max_r2 = max(r2_vals)
        axs_r2[i].plot(best_lag, max_r2, marker='o', color=color_sensor, markersize=6)

# =============================================================================
# FINALIZACIÓN Y DESPLIEGUE
# =============================================================================

# Agregar las leyendas a las figuras unificadas
ax_osc.legend(title="Sensores (Especies)", loc='upper right')
fig_osc.tight_layout()

for ax in axs_r2:
    ax.legend(loc='lower right')
fig_r2.tight_layout()

print("--- Procesamiento finalizado. Generando gráficas unificadas ---")
plt.show()
