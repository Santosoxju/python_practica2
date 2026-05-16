import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def limpiar_datos(df):
    print("\n--- Iniciando Procesamiento Avanzado (Evolución) ---")
    
    # 1. Normalización de texto (Tu código base corregido)
    df['Producto'] = df['Producto'].str.strip().str.capitalize()
    df['Categoria'] = df['Categoria'].str.strip().str.capitalize()
    df['Cliente'] = df['Cliente'].str.strip()

    # 2. Asegurar tipos de datos y crear VARIABLES INTELIGENTES
    df['Fecha'] = pd.to_datetime(df['Fecha'])
    # Extraemos el mes y el nombre del día para encontrar patrones temporales
    df['Mes'] = df['Fecha'].dt.month 
    df['Dia_Semana'] = df['Fecha'].dt.day_name()
    
    # 3. Eliminar duplicados y validar consistencia numérica
    df = df.drop_duplicates()
    df['Total'] = df['Cantidad'] * df['Precio_Unitario']
    
    # 4. Filtrar valores inconsistentes (Cantidades o precios > 0)
    df = df[(df['Cantidad'] > 0) & (df['Precio_Unitario'] > 0)]

    # 5. ESCALAMIENTO: Normalizar la cantidad 
    # Transformamos la 'Cantidad' a un rango entre 0 y 1 para que la IA no se sesgue 
    scaler = MinMaxScaler()
    df["Cantidad"] = scaler.fit_transform(df[["Cantidad"]])

    # 6. CODIFICACIÓN: Convertir categorías de texto a números 
    # Esto es necesario para que el modelo procese el "Método de Pago" 
    if 'Metodo_Pago' in df.columns:
        df = pd.get_dummies(df, columns=["Metodo_Pago"])

    print("Procesamiento completado con éxito: Limpieza + Ingeniería de Datos.")
    return df

