import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def realizar_analisis_profundo(df):
    print("\n--- Iniciando Análisis Evolucionado de Negocio ---")
    
    # 1. Ventas por Mes 
    # Agrupamos por el número de mes y sumamos el total
    ventas_mes = df.groupby("Mes")["Total"].sum()
    print("\nResumen de Ventas por Mes:")
    print(ventas_mes)

    # 2. Clientes con mayor gasto (Top para estrategias) 
    clientes_top = df.groupby("Cliente")["Total"].sum().sort_values(ascending=False).head(10)
    
    # 3. Productos más rentables 
    # Nota: Asegúrate de tener la columna 'Ganancia' en tu Excel o calculada
    if 'Ganancia' in df.columns:
        productos_rentables = df.groupby("Producto")["Ganancia"].sum().sort_values(ascending=False)
    else:
        # Si no hay ganancia, usamos el Total de ventas
        productos_rentables = df.groupby("Producto")["Total"].sum().sort_values(ascending=False)

    # --- NUEVAS VISUALIZACIONES AVANZADAS ---

    # A. Heatmap (Mapa de Calor de Correlación)
    # Sirve para ver qué variables están relacionadas entre sí
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.title("Mapa de Calor: Correlación entre Variables")
    plt.show()

    # B. Distribución de Ventas (Histograma) 
    # Ayuda a detectar puntos anómalos o comportamientos comunes 
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Total"], kde=True, color="blue")
    plt.title("Distribución de los Montos de Venta")
    plt.xlabel("Monto Total ($)")
    plt.show()

    # C. Gráfico de Ventas Mensuales
    plt.figure(figsize=(10, 5))
    ventas_mes.plot(kind='line', marker='o', color='green')
    plt.title("Tendencia de Ventas por Mes")
    plt.grid(True)
    plt.show()

def ventas_por_producto(df):
    resumen = df.groupby("Producto")["Total"].sum().sort_values(ascending= False)
    
    print(resumen)

    resumen.plot(kind="bar")
    plt.title("ventas por producto")
    plt.xticks(rotation = 45)
    plt.tight_layout
    plt.show()


def mejores_clientes(df):
    clientes = df.groupby("Cliente")["Total"].sum().sort_values(ascending= False)

    print("\n mis mejores clientes")
    clientes.plot(kind="bar")
    print(clientes.head(10))

def analizar_categorias(df):
    print("\n--- Análisis de Importancia por Categoría ---")
    
    reporte = df.groupby('Categoria')['Total'].sum().sort_values(ascending=False)
    
    # Calculamos el porcentaje para dar contexto de "importancia"
    total_general = reporte.sum()
    porcentajes = (reporte / total_general) * 100
    
    for cat, venta in reporte.items():
        print(f"Categoría: {cat} | Ventas: ${venta:,.2f} ({porcentajes[cat]:.1f}%)")
        
    return reporte


def obtener_top_3_clientes(df):
    print("\n--- Top 3 mejores Clientes  ---")
    
    #  Agrupamos por cliente y sumamos sus ventas totales
    #  Ordenamos de mayor a menor
    top_3 = df.groupby('Cliente')['Total'].sum().sort_values(ascending=False).head(3)
    
    for i, (nombre, monto) in enumerate(top_3.items(), 1):
        print(f"{i}. {nombre} - Total Gastado: ${monto:,.2f}")
    
    return top_3.index.tolist() 

def obtener_top_3_productos(df):
    print("\n--- Top 3 Productos Más Vendidos (Ingresos) ---")
    top_3_prod = df.groupby('Producto')['Total'].sum().sort_values(ascending=False).head(3)
    
    for i, (nombre, monto) in enumerate(top_3_prod.items(), 1):
        print(f"{i}. {nombre} - Ganancia Generada: ${monto:,.2f}")


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def realizar_analisis_profundo(df):
    """
    Ejecuta el nuevo análisis avanzado requerido por la evolución del proyecto.
    Genera reportes mensuales, de rentabilidad y gráficos estadísticos avanzados.
    """
    print("\n--- Iniciando Análisis Evolucionado de Negocio ---")
    
    # 1. Ventas por Mes (Nueva Variable Inteligente)
    ventas_mes = df.groupby("Mes")["Total"].sum() [cite: 128, 131, 132]
    print("\nResumen de Ventas por Mes:")
    print(ventas_mes)

    # 2. Clientes con mayor gasto [cite: 133, 134]
    clientes_top = df.groupby("Cliente")["Total"].sum().sort_values(ascending=False).head(10) [cite: 136]
    print("\nTop 10 Clientes con Mayor Gasto:")
    print(clientes_top)
    
    # 3. Productos más rentables [cite: 137, 138]
    if 'Ganancia' in df.columns:
        productos_rentables = df.groupby("Producto")["Ganancia"].sum().sort_values(ascending=False) [cite: 139, 141]
    else:
        productos_rentables = df.groupby("Producto")["Total"].sum().sort_values(ascending=False)
    print("\nProductos Más Rentables / Vendidos:")
    print(productos_rentables.head(10))

    # --- NUEVAS VISUALIZACIONES AVANZADAS ---

    # A. Heatmap (Mapa de Calor de Correlación)
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm') [cite: 143, 144]
    plt.title("Mapa de Calor: Correlación entre Variables")
    plt.tight_layout()
    plt.show()

    # B. Distribución de Ventas (Histograma)
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Total"], kde=True, color="blue") [cite: 145, 146]
    plt.title("Distribución de los Montos de Venta")
    plt.xlabel("Monto Total ($)")
    plt.tight_layout()
    plt.show()

    # C. Gráfico de Tendencia de Ventas Mensuales
    plt.figure(figsize=(10, 5))
    ventas_mes.plot(kind='line', marker='o', color='green')
    plt.title("Tendencia de Ventas por Mes")
    plt.ylabel("Ventas Totales ($)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def ventas_por_producto(df):
    """Muestra el resumen general de ventas por cada producto."""
    print("\n--- Ventas Totales por Producto ---")
    resumen = df.groupby("Producto")["Total"].sum().sort_values(ascending=False)
    print(resumen)

    resumen.plot(kind="bar", figsize=(10, 5))
    plt.title("Ventas por Producto")
    plt.xticks(rotation=45)
    plt.tight_layout() 
    plt.show()


def mejores_clientes(df):
    """Genera la gráfica del Top 10 de mejores clientes."""
    print("\n--- Top 10 mejores clientes ---")
    clientes = df.groupby("Cliente")["Total"].sum().sort_values(ascending=False).head(10)
    print(clientes)
    
    clientes.plot(kind="bar", figsize=(10, 5), color="orange")
    plt.title("Top 10 Mejores Clientes")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def analizar_categorias(df):
    """Calcula la importancia porcentual de cada categoría en el negocio."""
    print("\n--- Análisis de Importancia por Categoría ---")
    reporte = df.groupby('Categoria')['Total'].sum().sort_values(ascending=False)
    
    total_general = reporte.sum()
    porcentajes = (reporte / total_general) * 100
    
    for cat, venta in reporte.items():
        print(f"Categoría: {cat} | Ventas: ${venta:,.2f} ({porcentajes[cat]:.1f}%)")
        
    return reporte


def obtener_top_3_clientes(df):
    """Retorna los 3 clientes con más gastos para el sistema de IA."""
    print("\n--- Top 3 mejores Clientes ---")
    top_3 = df.groupby('Cliente')['Total'].sum().sort_values(ascending=False).head(3)
    
    for i, (nombre, monto) in enumerate(top_3.items(), 1):
        print(f"{i}. {nombre} - Total Gastado: ${monto:,.2f}")
    
    return top_3.index.tolist() 


def obtener_top_3_productos(df):
    """Muestra los 3 productos que más ingresos han generado."""
    print("\n--- Top 3 Productos Más Vendidos (Ingresos) ---")
    top_3_prod = df.groupby('Producto')['Total'].sum().sort_values(ascending=False).head(3)
    
    for i, (nombre, monto) in enumerate(top_3_prod.items(), 1):
        print(f"{i}. {nombre} - Ganancia Generada: ${monto:,.2f}")