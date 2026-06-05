import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
import statsmodels.api as sm

# 1. CONFIGURACIÓN DE SENSORES (Estructura unificada con lógica plus_7000)
sensores_config = {
    "S1": {'path': 'DATA3_23_26/DATA_21207559.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': True},
    "S2": {'path': 'DATA3_23_26/21821957.xlsx', 'tipo': 'excel', 'ini': 2233, 'fin': 24264, 'plus_7000': True},
    "S3": {'path': 'DATA3_23_26/DATA_21140561.csv', 'tipo': 'csv', 'ini': 2292 + 72, 'fin': 24323 + 72, 'plus_7000': True},
    "S4": {'path': 'DATA3_23_26/DATA_21168871.csv', 'tipo': 'csv', 'ini': 2291 + 72, 'fin': 24322 + 72, 'plus_7000': True}
}

# Diccionario para almacenar las series recortadas
series_list = {}

for s_id, cfg in sensores_config.items():
    if cfg['tipo'] == 'csv':
        df = pd.read_csv(cfg['path'])
    else:
        df = pd.read_excel(cfg['path'])
    
    # Aplicamos la lógica de índices y desfase (Corregido a 7000 y aplicado al límite final)
    offset_7k = 7000 if cfg['plus_7000'] else 0
    s_ini = cfg['ini'] + offset_7k
    s_fin = cfg['fin'] + offset_7k
    
    # Extraemos y reseteamos índice para alineación por posición
    series_list[s_id] = df['DR1_Ecomatik'].iloc[s_ini:s_fin].reset_index(drop=True)

# 2. BUCLE ANIDADO PARA TODAS LAS COMBINACIONES
nombres_sensores = list(series_list.keys())

for i in range(len(nombres_sensores)):
    for j in range(i + 1, len(nombres_sensores)):
        base_name = nombres_sensores[i]
        target_name = nombres_sensores[j]
        
        print(f"\n>>> Procesando: Base {base_name} vs Target {target_name}...")
        
        # Alineación y limpieza (recorta a la longitud del más corto gracias al dropna)
        df_pair = pd.concat([series_list[base_name], series_list[target_name]], axis=1).dropna()
        df_pair.columns = ['Base', 'Target']
        
        # 3. DESCOMPOSICIÓN STL
        res_base = STL(df_pair['Base'], period=144, seasonal=13, robust=True).fit()
        res_target = STL(df_pair['Target'], period=144, seasonal=13, robust=True).fit()
        
        s_base_seasonal = res_base.seasonal
        s_target_seasonal = res_target.seasonal

        # 4. ANÁLISIS DE LAGS
        lags = np.arange(0, 360)
        r2_values = []

        for lag in lags:
            target_shifted = s_target_seasonal.shift(lag)
            df_temp = pd.concat([s_base_seasonal, target_shifted], axis=1).dropna()
            
            X = sm.add_constant(df_temp.iloc[:, 1])
            y = df_temp.iloc[:, 0]
            model = sm.OLS(y, X).fit()
            r2_values.append(model.rsquared)

        max_r2 = max(r2_values)
        best_lag = lags[np.argmax(r2_values)]

        # 5. GRÁFICAS DE RESULTADOS
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle(f"Matriz de Sincronía: {base_name} vs {target_name}", fontsize=14, fontweight='bold')

        # Visualización de ciclos estacionales
        ax1.plot(s_base_seasonal, label=f'Base ({base_name})', color='royalblue', lw=1.5)
        ax1.plot(s_target_seasonal, label=f'Target ({target_name})', color='orange', alpha=0.8)
        ax1.set_title("Comparación de Ciclos Estacionales")
        ax1.set_xlabel("Tiempo (intervalos de 10 min)") # <-- Título Eje X
        ax1.set_ylabel(r"Variación del Radio ($\mu\mathrm{m}$)") # <-- Título Eje Y
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        # Curva de R²
        ax2.plot(lags, r2_values, color='darkgreen', lw=2)
        ax2.axvline(best_lag, color='red', linestyle='--', label=f'Lag Óptimo: {best_lag}')
        ax2.set_title(f"Resultado: Max $R^2 = {max_r2:.4f}$ en Lag {best_lag}")
        ax2.set_xlabel("Lag (intervalos de 10 min)") # <-- Título Eje X
        ax2.set_ylabel(r"Coeficiente de Determinación ($R^2$)") # <-- Título Eje Y expandido
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()