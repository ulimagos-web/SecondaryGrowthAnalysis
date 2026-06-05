import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
import statsmodels.api as sm
import warnings

# Ignorar advertencias matemáticas inofensivas de división por cero en la FFT
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 1. CONFIGURACIÓN DE SENSORES
sensores_config = {
    "S1": {'path': 'data/DATA3_23_26/DATA_21207559.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': True},
    "S2": {'path': 'data/DATA3_23_26/21821957.xlsx', 'tipo': 'excel', 'ini': 2233, 'fin': 24264, 'plus_7000': True},
    "S3": {'path': 'data/DATA3_23_26/DATA_21140561.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': True},
    "S4": {'path': 'data/DATA3_23_26/DATA_21168871.csv', 'tipo': 'csv', 'ini': 2291 + 72, 'fin': 24322 + 72, 'plus_7000': True}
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

# --- INICIALIZACIÓN DE LA VENTANA MAESTRA DE DISPERSIÓN ---
# EL SECRETO ESTÁ AQUÍ: sharex='col' (escala X por columna) y sharey='all' (escala Y universal)
fig_scatter, axs_scatter = plt.subplots(4, 3, figsize=(16, 18), sharex='col', sharey='all')
fig_scatter.suptitle('Análisis de Dispersión: Crecimiento vs Variables Climáticas', fontsize=16, fontweight='bold', y=0.98)

# 3. BUCLE DE ANÁLISIS
for row_idx, (s_id, cfg) in enumerate(sensores_config.items()):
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
    
    # STL Decomposition
    s_growth = STL(df_pair['Growth'], period=144, seasonal=13).fit().seasonal
    s_vpd = STL(df_pair['VPD'], period=144, seasonal=13).fit().seasonal
    s_temp = STL(df_pair['Temp'], period=144, seasonal=13).fit().seasonal
    s_hum = STL(df_pair['Hum'], period=144, seasonal=13).fit().seasonal

    clima_vars = [
        (s_vpd, 'Oscilación VPD (kPa)', 'firebrick'), 
        (s_temp, 'Oscilación Temp (°C)', 'darkorange'), 
        (s_hum, 'Oscilación HR (%)', 'royalblue')
    ]
    
    # --- LLENADO DE LA VENTANA MAESTRA DE SCATTER PLOTS ---
    for col_idx, (s_clima, nombre, color) in enumerate(clima_vars):
        ax = axs_scatter[row_idx, col_idx]
        ax.scatter(s_clima, s_growth, alpha=0.1, color=color, s=2)
        
        # Título interno para cada sub-gráfica indicando la correlación
        ax.set_title(f'{s_id} | r = {np.corrcoef(s_clima, s_growth)[0,1]:.3f}', fontsize=10)
        
        # Etiquetar ejes solo en los bordes para mantener la matriz limpia
        # Matplotlib ocultará automáticamente los números intermedios gracias a "share"
        if row_idx == 3:
            ax.set_xlabel(nombre)
        if col_idx == 0:
            ax.set_ylabel(f'Crecimiento {s_id} ($\mu m$)')
            
        ax.grid(True, alpha=0.3)

    # --- VENTANA 2: LAGS R² (Fuerza) ---
    fig2, axs2 = plt.subplots(1, 3, figsize=(15, 4))
    fig2.suptitle(f'V2: Porcentaje de variabilidad ($R^2$) - {s_id}', fontsize=12, fontweight='bold')

    # --- VENTANA 3: LAGS Pearson r (Dirección) ---
    fig3, axs3 = plt.subplots(1, 3, figsize=(15, 4))
    fig3.suptitle(f'V3: Fuerza y dirección de relación (Pearson $r$) - {s_id}', fontsize=12, fontweight='bold')

    lags = np.arange(0, 140)
    for i, (s_clima, nombre, color) in enumerate(clima_vars):
        r2_vals = []
        r_pearson_vals = []
        
        for lag in lags:
            clima_shifted = s_clima.shift(lag)
            temp_df = pd.concat([s_growth, clima_shifted], axis=1).dropna()
            
            model = sm.OLS(temp_df.iloc[:,0], sm.add_constant(temp_df.iloc[:,1])).fit()
            r2_vals.append(model.rsquared)
            
            r_val = np.corrcoef(temp_df.iloc[:,0], temp_df.iloc[:,1])[0,1]
            r_pearson_vals.append(r_val)
        
        best_lag_r2 = lags[np.argmax(r2_vals)]
        axs2[i].plot(lags, r2_vals, color=color)
        axs2[i].axvline(best_lag_r2, color='black', ls='--')
        axs2[i].set_title(f'Max $R^2$ en Lag {best_lag_r2} ')
        axs2[i].set_ylabel('$R^2$')
        axs2[i].set_xlabel(f'Lag vs\n{nombre}')
        axs2[i].grid(True, alpha=0.2)

        best_lag_r = lags[np.argmax(np.abs(r_pearson_vals))]
        axs3[i].plot(lags, r_pearson_vals, color=color)
        axs3[i].axhline(0, color='gray', lw=1) 
        axs3[i].axvline(best_lag_r, color='black', ls='--')
        axs3[i].set_title(f'Pearson $r$: {r_pearson_vals[np.argmax(np.abs(r_pearson_vals))]:.3f} en {best_lag_r}')
        axs3[i].set_ylabel('Coef. Correlación $r$')
        axs3[i].set_xlabel(f'\n{nombre}')
        axs3[i].set_ylim(-1.1, 1.1) 
        axs3[i].grid(True, alpha=0.2)
        
    plt.close(fig2)
    plt.close(fig3)

    # --- VENTANA 4: ANÁLISIS DE FRECUENCIA (FFT en PERIODO DE HORAS) ---
    fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(10, 8))
    fig4.suptitle(f'V4: Análisis de Frecuencias y Ciclo Biológico - {s_id}', fontsize=14, fontweight='bold')

    tiempo_dias = np.arange(len(s_growth)) / 144.0 
    ax4a.plot(tiempo_dias, s_growth.values, color='forestgreen')
    ax4a.set_title("Señal estacional diaria")
    ax4a.set_xlabel("Tiempo (Días)")
    ax4a.set_ylabel("Crecimiento ($\mu m$)")
    ax4a.grid(True, alpha=0.3)

    dt_horas = 10.0 / 60.0 
    Transformada_fourier = np.fft.rfft(s_growth.values)
    frecuencias = np.fft.rfftfreq(len(s_growth.values), dt_horas)
    
    frec_validas = frecuencias[1:]
    mag_validas = np.abs(Transformada_fourier)[1:]
    periodos_horas = 1.0 / frec_validas

    ax4b.vlines(periodos_horas, 0, mag_validas, colors="red", linewidth=1.5)
    ax4b.set_title("Espectro de Periodos: Dinámica Oscilatoria (0 a 26 horas)")
    ax4b.set_xlabel("Periodo de Oscilación (Horas)")
    ax4b.set_ylabel("Magnitud")
    ax4b.set_xlim(0, 26) 
    ax4b.set_xticks(np.arange(0, 28, 2))
    ax4b.grid(True, alpha=0.4)
    ax4b.axvline(24, color='black', linestyle='--', alpha=0.5, label='Ciclo Circadiano (24 h)')
    ax4b.legend()
    
    plt.close(fig4)

fig_scatter.tight_layout()
fig_scatter.subplots_adjust(top=0.92)
plt.show()