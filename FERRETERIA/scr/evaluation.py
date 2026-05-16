import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error

def evaluar_modelo_clasificacion(y_test, predicciones):
    """
    Evalúa matemáticamente los modelos de clasificación (Decision Tree, Random Forest, etc.)
    Calcula: Accuracy, Precision, Recall y F1-Score.
    """
    print("\n--- Evaluación Matemática del Modelo (Clasificación) ---")
    
    # 1. Accuracy: Predicciones Correctas / Total de predicciones
    acc = accuracy_score(y_test, predicciones)
    
    # 2. Precision: Exactitud del modelo en sus predicciones positivas
    prec = precision_score(y_test, predicciones, average='weighted', zero_division=0)
    
    # 3. Recall: Capacidad del modelo para la detección correcta de casos
    rec = recall_score(y_test, predicciones, average='weighted', zero_division=0)
    
    # 4. F1 Score: Balance armónico del modelo -> 2 * (Precision * Recall) / (Precision + Recall)
    f1 = f1_score(y_test, predicciones, average='weighted', zero_division=0)
    
    # Imprimir los resultados con formato profesional
    print(f"Accuracy  (Precisión General) : {acc * 100:.2f}%")
    print(f"Precision (Exactitud)         : {prec * 100:.2f}%")
    print(f"Recall    (Detección Correcta): {rec * 100:.2f}%")
    print(f"F1 Score  (Balance del Modelo): {f1 * 100:.2f}%")
    
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1}


def evaluar_modelo_regresion(y_test, predicciones):
    """
    Evalúa los modelos de pronóstico cuantitativo (Regresión Lineal / Forecasting).
    Calcula: RMSE (Error de regresión).
    """
    print("\n--- Evaluación de Error del Modelo (Regresión) ---")
    
    # RMSE: Raíz del Error Cuadrático Medio
    mse = mean_squared_error(y_test, predicciones)
    rmse = np.sqrt(mse)
    
    print(f"RMSE (Error de Regresión): ${rmse:,.2f}")
    
    return rmse