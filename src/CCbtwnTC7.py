import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
import statsmodels.api as sm

# 1. CONFIGURACIÓN DE SENSORES
sensores_config = {
    "S1": {'path': 'data/DATA3_23_26/DATA_21207559.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': False},
    "S2": {'path': 'data/DATA3_23_26/21821957.xlsx', 'tipo': 'excel', 'ini': 2233, 'fin': 24264, 'plus_7000': False},
    "S3": {'path': 'data/DATA3_23_26/DATA_21140561.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': False},
    "S4": {'path': 'data/DATA3_23_26/DATA_21168871.csv', 'tipo': 'csv', 'ini': 2291 + 72, 'fin': 24322 + 72, 'plus_7000': False}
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

# 3. BUCLE DE ANÁLISIS
for s_id, cfg in sensores_config.items():
    print(f"--- Procesando {s_id} ---")
    
    offset_7k = 7000 if cfg['plus_7000'] else 0
    c_ini, c_fin = 271044 + offset_7k, 293075
    s_ini, s_fin = cfg['ini'] + offset_7k, cfg['fin']
    
    df_c = data_clima_master.iloc[c_ini:c_fin].reset_index(drop=True)
    df_s = pd.read_csv(cfg['path']) if cfg['tipo'] == 'csv' else pd.read_excel(cfg['path'])
    s_raw = df_s['DR1_Ecomatik'].iloc[s_ini:s_fin].reset_index(drop=True)
    
    df_c['VPD'] = calcular_VPD_completo(df_c['TT_10'], df_c['RF_10'])
    df_pair = pd.concat([df_c[['VPD', 'TT_10', 'RF_10']], s_raw], axis=1).dropna().reset_index(drop=True)
    df_pair.columns = ['VPD', 'Temp', 'Hum', 'Growth']
    
    s_growth = STL(df_pair['Growth'], period=144, seasonal=13).fit().seasonal
    s_vpd = STL(df_pair['VPD'], period=144, seasonal=13).fit().seasonal
    s_temp = STL(df_pair['Temp'], period=144, seasonal=13).fit().seasonal
    s_hum = STL(df_pair['Hum'], period=144, seasonal=13).fit().seasonal

    clima_vars = [
        (s_vpd, 'VPD (kPa)', 'firebrick'), 
        (s_temp, 'Temperatura (°C)', 'darkorange'), 
        (s_hum, 'Humedad (%)', 'royalblue')
    ]
    
    # --- VENTANA 1: SCATTER PLOTS ---
    fig1, axs1 = plt.subplots(1, 3, figsize=(15, 5))
    fig1.suptitle(f'V1: Dispersión {s_id}', fontsize=12, fontweight='bold')
    for i, (s_clima, nombre, color) in enumerate(clima_vars):
        axs1[i].scatter(s_clima, s_growth, alpha=0.1, color=color, s=2)
        axs1[i].set_title(f'r = {np.corrcoef(s_clima, s_growth)[0,1]:.3f}')
        axs1[i].set_xlabel(nombre)
        axs1[i].set_ylabel('Growth ($\mu m$)')
        axs1[i].grid(True, alpha=0.3)

    # --- VENTANA 2: LAGS R² (Fuerza) ---
    fig2, axs2 = plt.subplots(1, 3, figsize=(15, 5))
    fig2.suptitle(f'V2:  ($R^2$) - {s_id}', fontsize=12, fontweight='bold')

    # --- VENTANA 3: LAGS Pearson r (Dirección) ---
    fig3, axs3 = plt.subplots(1, 3, figsize=(15, 5))
    fig3.suptitle(f'V3:  (Pearson $r$) - {s_id}', fontsize=12, fontweight='bold')

    lags = np.arange(0, 140)
    for i, (s_clima, nombre, color) in enumerate(clima_vars):
        r2_vals = []
        r_pearson_vals = []
        
        for lag in lags:
            clima_shifted = s_clima.shift(lag)
            temp_df = pd.concat([s_growth, clima_shifted], axis=1).dropna()
            
            # Cálculo de R2 (OLS)
            model = sm.OLS(temp_df.iloc[:,0], sm.add_constant(temp_df.iloc[:,1])).fit()
            r2_vals.append(model.rsquared)
            
            # Cálculo de Pearson r directo
            r_val = np.corrcoef(temp_df.iloc[:,0], temp_df.iloc[:,1])[0,1]
            r_pearson_vals.append(r_val)
        
        # Graficar R2
        best_lag_r2 = lags[np.argmax(r2_vals)]
        axs2[i].plot(lags, r2_vals, color=color, lw=2)
        axs2[i].axvline(best_lag_r2, color='black', ls='--')
        axs2[i].set_title(f'Max $R^2$ en Lag {best_lag_r2}')
        axs2[i].set_ylabel('$R^2$')
        axs2[i].set_xlabel('Lag (10 min)')
        axs2[i].grid(True, alpha=0.2)

        # Graficar Pearson r
        # Buscamos el lag donde r es más extremo (máximo absoluto)
        best_lag_r = lags[np.argmax(np.abs(r_pearson_vals))]
        axs3[i].plot(lags, r_pearson_vals, color=color, lw=2)
        axs3[i].axhline(0, color='gray', lw=1) # Línea en cero para separar pos/neg
        axs3[i].axvline(best_lag_r, color='black', ls='--')
        axs3[i].set_title(f'Pearson $r$: {r_pearson_vals[np.argmax(np.abs(r_pearson_vals))]:.3f} en {best_lag_r}')
        axs3[i].set_ylabel('Coef. Correlación $r$')
        axs3[i].set_xlabel('Lag (10 min)')
        axs3[i].set_ylim(-1.1, 1.1) # Rango fijo para Pearson
        axs3[i].grid(True, alpha=0.2)

    plt.show()