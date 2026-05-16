import pandas as pd

def cargar_datos():
    """
    Carga el archivo Excel de ventas.
    """
    df = pd.read_excel("data/ventas.xlsx")
    return df

def validar_datos(df):
    """
    Nueva función conceptual para auditoría de datos.
    """
    print("\n--- Verificando Calidad de los Datos ---")
    

    print("\nTipos de columnas:")
    print(df.dtypes) [cite: 100]
    
    # 2. Ver si faltan datos (Valores nulos)
    print("\nValores nulos encontrados:")
    print(df.isnull().sum()) [cite: 101]
    
    # 3. Ver si hay filas repetidas
    print("\nFilas duplicadas:")
    print(df.duplicated().sum()) [cite: 102]


