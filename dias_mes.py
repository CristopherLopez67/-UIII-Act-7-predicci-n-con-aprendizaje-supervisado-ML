# =====================================================
# EJEMPLO 2: Predicción de CONSUMO DE DATOS (GB) a partir del DÍA DEL MES
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print("cristopher lopez Nc 1374")
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (30 días del mes)
np.random.seed(7)
dias = np.arange(1, 31)  # días del mes: 1 al 30

# Consumo acumulado simulado: empieza en 2 GB y sube ~1.5 GB por día + ruido
consumo_gb = 2 + 1.5 * dias + np.random.normal(0, 1.8, 30)

datos = pd.DataFrame({
    'Dia_del_mes': dias,
    'Consumo_GB': consumo_gb
})

print("📊 Primeros 5 días registrados:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Dia_del_mes']]
y = datos['Consumo_GB']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Consumo_GB = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Dia_del_mes")

# 7️⃣ PREDECIR DÍAS FUTUROS (31 al 40)
dias_futuros = pd.DataFrame({'Dia_del_mes': np.arange(31, 41)})
consumo_futuro = modelo.predict(dias_futuros)

print("\n🔮 Predicción de consumo acumulado para los próximos 10 días:")
for d, c in zip(dias_futuros['Dia_del_mes'], consumo_futuro):
    print(f"   Día {d:2d} → {c:.2f} GB")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Dia_del_mes'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Dia_del_mes'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = pd.DataFrame({'Dia_del_mes': np.arange(1, 31)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea['Dia_del_mes'], y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura (zona punteada)
plt.plot(dias_futuros['Dia_del_mes'], consumo_futuro, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción futura')

plt.title('📶 Predicción de Consumo de Datos a partir del Día del Mes', fontsize=14, fontweight='bold')
plt.xlabel('Día del mes')
plt.ylabel('Consumo acumulado (GB)')
plt.legend()
plt.tight_layout()
plt.show()
print("cristopher lopez Nc 1374")