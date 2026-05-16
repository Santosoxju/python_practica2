import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def preparar_datos_forecasting(df):
    """
    Agrupa las ventas históricas por mes para crear una serie temporal
    y prepararla con el formato que requiere Scikit-Learn.
    """
    print("\n--- Preparando Series Temporales para Pronóstico ---")
    
    # Agrupamos por la columna 'Mes' que creamos en el procesamiento y sumamos el Total
    ventas_mensuales = df.groupby("Mes")["Total"].sum().reset_index()
    
    # X (Variables independientes): El número de mes. Debe estar en formato 2D (matriz)
    X = ventas_mensuales[["Mes"]].values
    
    # y (Variable dependiente): El monto total vendido en dinero
    y = ventas_mensuales["Total"].values
    
    return X, y, ventas_mensuales

def predecir_ventas_futuras(df, mes_a_predecir):
    """
    Entrena el modelo de Regresión Lineal utilizando la ecuación y = mx + b
    y predice el total de ventas para un mes específico en el futuro.
    """
    print(f"\n--- Ejecutando Regresión Lineal para el Mes {mes_a_predecir} ---")
    
    # 1. Obtenemos las matrices de datos agrupados
    X, y, _ = preparar_datos_forecasting(df)
    
    # Validación por si la base de datos es muy pequeña
    if len(X) < 2:
        print("Error: Se necesitan al menos 2 meses de datos históricos para trazar una línea de tendencia.")
        return None
        
    # 2. Instanciar y entrenar el modelo de Regresión Lineal
    modelo_lineal = LinearRegression()
    modelo_lineal.fit(X, y)
    
    # 3. Extraer los coeficientes matemáticos calculados por la IA para tu reporte
    m = modelo_lineal.coef_[0]      # Pendiente de la recta (m) -> Tendencia de crecimiento
    b = modelo_lineal.intercept_   # Intersección con el eje Y (b) -> Punto de partida
    
    print(f"Fórmula matemática generada: y = ({m:.2f})x + ({b:.2f})")
    
    # 4. Realizar la predicción para el mes solicitado (ej. Mes 12)
    mes_matriz = np.array([[mes_a_predecir]])
    prediccion = modelo_lineal.predict(mes_matriz)[0]
    
    print(f"Resultado del Pronóstico: Ventas estimadas de ${prediccion:,.2f}")
    
    return prediccion, m, b