# =====================================================
# EJEMPLO 1: Predicción de INFLACIÓN (%) a partir del PRECIO DEL DÓLAR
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

# 2️⃣ CREAR LOS DATOS (simulamos 20 escenarios económicos)
# Precio del dólar entre $18.00 y $22.00
np.random.seed(42)  # Para que los resultados sean siempre iguales
precio_dolar = np.random.uniform(18.0, 22.0, 20)

# Inflación anual simulada (%) con una fórmula + ruido realista
# Fórmula base: inflacion ≈ 3.5 + 0.8*(precio_dolar - 18.0)
inflacion = 3.5 + 0.8 * (precio_dolar - 18.0) + np.random.normal(0, 0.3, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Precio_Dolar': precio_dolar,
    'Inflacion_Pct': inflacion
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (precio del dólar), y = salida (inflación)
X = datos[['Precio_Dolar']]   # debe ser matriz (con doble corchete)
y = datos['Inflacion_Pct']    # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.4f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Inflación = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Precio_Dolar")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevo_dolar = pd.DataFrame({'Precio_Dolar': [20.50]})  # dólar a $20.50
inflacion_predicha = modelo.predict(nuevo_dolar)
print(f"\n💵 Con un dólar a $20.50, la inflación estimada es: {inflacion_predicha[0]:.2f}%")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Precio_Dolar'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Precio_Dolar'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = pd.DataFrame({'Precio_Dolar': np.linspace(18.0, 22.0, 100)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea['Precio_Dolar'], y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(20.50, inflacion_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción ($20.50)')

plt.title('💵 Predicción de Inflación a partir del Precio del Dólar', fontsize=14, fontweight='bold')
plt.xlabel('Precio del dólar ($)')
plt.ylabel('Inflación estimada (%)')
plt.legend()
plt.tight_layout()
plt.show()
print("cristopher lopez Nc 1374")