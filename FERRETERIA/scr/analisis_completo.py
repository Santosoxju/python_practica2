import matplotlib.pyplot as plt
import pandas as pd
from load_data import cargar_datos
from procesamiento import limpiar_datos

# --- FUNCIONES EXISTENTES mejoradas ---

def ventas_por_producto(df):
    resumen = df.groupby("Producto")["Total"].sum().sort_values(ascending=False)
    print("\nVENTAS POR PRODUCTO")
    print(resumen)
    resumen.plot(kind="bar")
    plt.title("Ventas por producto")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def mejores_clientes(df):
    clientes = df.groupby("Cliente")["Total"].sum().sort_values(ascending=False)
    print("\nMIS MEJORES CLIENTES")
    print(clientes.head(10))
    return clientes.head(3).index.tolist() # Devolvemos los 3 mejores para las recomendaciones

# --- LAS NUEVAS FUNCIONES QUE se pidio---

def analisis_por_categorias(df):
    print("\n--- ANÁLISIS POR CATEGORÍA (Líderes) ---")
    # Cliente que más compra por categoría
    top_cliente_cat = df.groupby(['Categoria', 'Cliente'])['Total'].sum().reset_index()
    top_cliente_cat = top_cliente_cat.sort_values('Total', ascending=False).drop_duplicates('Categoria')

    # Producto más vendido por categoría
    top_prod_cat = df.groupby(['Categoria', 'Producto'])['Total'].sum().reset_index()
    top_prod_cat = top_prod_cat.sort_values('Total', ascending=False).drop_duplicates('Categoria')

    # Unimos para mostrar en una sola tabla
    resumen = pd.merge(
        top_cliente_cat.rename(columns={'Cliente': 'Mejor_Cliente', 'Total': 'Gasto_Cliente'}),
        top_prod_cat.rename(columns={'Producto': 'Producto_Top', 'Total': 'Venta_Producto'}),
        on='Categoria'
    )
    print(resumen)

def recomendaciones_personalizadas(df, mejores_clientes_list):
    print("\n--- RECOMENDACIONES PARA CLIENTES POTENCIALES ---")
    ranking_productos = df.groupby(['Categoria', 'Producto'])['Total'].sum().reset_index()
    
    for cliente in mejores_clientes_list:
        # Categoría favorita del cliente
        fav_cat = df[df['Cliente'] == cliente].groupby('Categoria')['Total'].sum().idxmax()
        
        # Producto más vendido de esa categoría
        opciones = ranking_productos[ranking_productos['Categoria'] == fav_cat].sort_values('Total', ascending=False)
        recomendacion = opciones.iloc[0]['Producto']
        
        print(f"Cliente Potencial: {cliente}")
        print(f" > Categoría sugerida: {fav_cat}")
        print(f" > Producto recomendado: {recomendacion}\n")

# --- FLUJO DE EJECUCIÓN (Aquí es donde se activa todo) ---

# 1. Cargar y Limpiar
df_crudo = cargar_datos()
datos_limpio = limpiar_datos(df_crudo)

# 2. Ejecutar lo que ya se pidio
ventas_por_producto(datos_limpio)
top_3_nombres = mejores_clientes(datos_limpio)

# 3. Ejecutar lo NUEVO
analisis_por_categorias(datos_limpio)
recomendaciones_personalizadas(datos_limpio, top_3_nombres)