import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# PARTE 1: ILUSTRACIÓN DE CONCEPTOS (SINTÉTICOS)
# ==========================================

np.random.seed(42)
x = np.linspace(0, 10, 100)

y_lineal = 2 * x + np.random.normal(0, 1, 100)
y_exp = np.exp(x / 3) + np.random.normal(0, 1, 100)
y_para = -(x - 5)**2 + np.random.normal(0, 2, 100)

df_corr = pd.DataFrame({'X': x, 'Lineal': y_lineal, 'Exponencial': y_exp, 'Parabolica': y_para})

# Graficar los tres escenarios conceptuales
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.scatterplot(x='X', y='Lineal', data=df_corr, ax=axes[0]).set_title('Lineal')
sns.scatterplot(x='X', y='Exponencial', data=df_corr, ax=axes[1]).set_title('Exponencial (Monotónica)')
sns.scatterplot(x='X', y='Parabolica', data=df_corr, ax=axes[2]).set_title('Parabólica (No Monotónica)')
plt.tight_layout()

# Mostramos y cerramos automáticamente para que no se cuelgue tu VS Code
plt.show(block=False)
plt.pause(3)
plt.close()

# CORRECCIÓN: Usamos print() en lugar de display() para la terminal de VS Code
print("--- Correlación de PEARSON (Relación Lineal) ---")
print(df_corr.corr(method='pearson')[['X']].T)

print("\n--- Correlación de SPEARMAN (Relación Monotónica - Basada en rangos) ---")
print(df_corr.corr(method='spearman')[['X']].T)


# ==========================================
# PARTE 2: CARGA DE DATOS REALES Y HEATMAP
# ==========================================

def load_dataset():
    """
    Carga el archivo CSV manejando rutas absolutas automáticas 
    para evitar errores de "FileNotFoundError" en la terminal.
    """
    # Intentar la ruta absoluta directa en tu sistema
    ruta_absoluta = r"c:/Users/ACER/Desktop/PRACTICAS PYTHON/EJERCICIOS PYTHON/datos.csv"
    
    if os.path.exists(ruta_absoluta):
        return pd.read_csv(ruta_absoluta)
    
    # Si la absoluta falla, intenta la ruta relativa que pusiste
    return pd.read_csv("PRACTICAS PYTHON/EJERCICIOS PYTHON/datos.csv")


try:
    df_ccs = load_dataset()
    
    # CORRECCIÓN: Filtrar solo columnas numéricas (evita caídas si hay texto en datos.csv)
    df_ccs_numerico = df_ccs.select_dtypes(include=[np.number])

    if df_ccs_numerico.empty:
        print("\n[ADVERTENCIA] El archivo 'datos.csv' no contiene columnas numéricas.")
    else:
        # Calculamos Pearson
        corr_matrix = df_ccs_numerico.corr(method='pearson')

        plt.figure(figsize=(10, 8))
        sns.set_theme(style="white")
        
        # Máscara para ocultar la mitad superior espejo
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Mapa de calor estético
        sns.heatmap(
            corr_matrix, 
            annot=True, 
            mask=mask, 
            cmap='coolwarm', 
            vmin=-1, 
            vmax=1, 
            fmt=".2f",
            square=True,
            linewidths=.5,
            cbar_kws={"shrink": .75}
        )
        
        plt.title("Matriz de Correlación de Pearson - Datos", fontsize=14, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Mostramos la matriz, esperamos 5 segundos y cerramos limpiamente
        plt.show(block=False)
        plt.pause(1)
        plt.close()
        print("\n[ÉXITO] Ejecución completada correctamente.")

except FileNotFoundError:
    print("\n[ERROR] No se pudo encontrar el archivo 'datos.csv'.")
    print("Verifica que el archivo esté guardado exactamente en:")
    print("c:/Users/ACER/Desktop/PRACTICAS PYTHON/EJERCICIOS PYTHON/datos.csv")
    
    
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression

# --- Solución a posibles problemas de datos ---
# Asegúrate de que no haya valores nulos en tus características o variable objetivo
df_ccs = df_ccs.dropna()

X_ccs = df_ccs.drop("csMPa", axis=1)
y_ccs = df_ccs["csMPa"]

# Calculamos MI para todas las características
mi_scores = mutual_info_regression(X_ccs, y_ccs, random_state=42)

df_mi = pd.DataFrame(
    {"Feature": X_ccs.columns, "Mutual Information": mi_scores}
).sort_values(by="Mutual Information", ascending=False)

# --- CORRECCIÓN PRINCIPAL ---
plt.figure(figsize=(8, 5))
# Se añade 'hue' asignado a 'Feature' y 'legend=False' para evitar el Warning/Error de Seaborn v0.13+
# Además, se fuerza una paleta válida si 'viridis' da problemas con variables categóricas mapeadas
sns.barplot(
    x="Mutual Information",
    y="Feature",
    data=df_mi,
    hue="Feature",
    palette="viridis",
    legend=False,
)

plt.title("Importancia de Variables (Información Mutua) - Hormigón")
plt.tight_layout()  # Evita que los nombres de las variables se corten en los bordes
plt.show()