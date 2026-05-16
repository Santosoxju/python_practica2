import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression

def entrenar_modelo_knn(df):
    """
    [TU CÓDIGO BASE] Mantiene la lógica original de KNN 
    para el sistema de recomendaciones por similitud de clientes.
    """
    print("\n--- Entrenando Modelo KNN (Similitud de Clientes) ---")
    le = LabelEncoder()
    df["Producto_ID"] = le.fit_transform(df["Producto"])
    
    matriz = df.pivot_table(
        index="Cliente",
        columns="Producto_ID",
        values="Cantidad",
        fill_value=0
    )

    modelo = NearestNeighbors(metric="cosine")
    modelo.fit(matriz)
    print("Modelo KNN entrenado con éxito.")
    return modelo, matriz, le

def entrenar_decision_tree(X_train, y_train):
    """
    Nueva función para clasificación de patrones usando Árboles de Decisión.
    """
    print("\n--- Entrenando Modelo Decision Tree ---")
    modelo = DecisionTreeClassifier(random_state=42)
    modelo.fit(X_train, y_train)
    print("Modelo Decision Tree entrenado.")
    return modelo

def entrenar_random_forest(X_train, y_train):
    """
    Nueva función para predicción robusta usando Bosques Aleatorios.
    """
    print("\n--- Entrenando Modelo Random Forest ---")
    modelo = RandomForestClassifier(random_state=42, n_estimators=100)
    modelo.fit(X_train, y_train)
    print("Modelo Random Forest entrenado.")
    return modelo

def entrenar_logistic_regression(X_train, y_train):
    """
    Nueva función para clasificación binaria (ej. ¿El cliente comprará o no?).
    """
    print("\n--- Entrenando Modelo Logistic Regression ---")
    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X_train, y_train)
    print("Modelo Logistic Regression entrenado.")
    return modelo

def entrenar_regresion_lineal(X_train, y_train):
    """
    Nueva función para pronósticos cuantitativos (ej. Cuánto dinero se ganará).
    """
    print("\n--- Entrenando Modelo de Regresión Lineal ---")
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    print("Modelo de Regresión Lineal entrenado.")
    return modelo
