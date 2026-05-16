from scr.load_data import cargar_datos
from scr.procesamiento import limpiar_datos
from scr.model_ML import entrenar_modelo
from scr.analisis import ventas_por_producto, mejores_clientes, analizar_categorias, obtener_top_3_clientes,obtener_top_3_productos
from scr.recomendacion import recomendar

def ejecutar_sistema():
    # 1. Carga y Limpieza Profunda
    df_raw = cargar_datos()
    df = limpiar_datos(df_raw)

    # 2. Análisis de Negocio (Tus Tareas)   
    print("\n" + "="*40)
    print("      REPORTE ESTRATÉGICO DE VENTAS")
    print("="*40)
    
    # Categoría más importante
    analizar_categorias(df)
    
    # Top 3 Productos (puedes llamar a la función que creamos)
    #ventas_por_producto(df) 
    
    # Top 3 Clientes Potenciales
    nombres_top_clientes = obtener_top_3_clientes(df)

    # top 3 proudctos 
    top3productos = obtener_top_3_productos(df)

    # 3. Inteligencia Artificial (Machine Learning)
    print("\n" + "="*40)
    print("   SISTEMA DE RECOMENDACIÓN IA")
    print("="*40)
    
    modelo, matriz, le = entrenar_modelo(df)

    # Generar recomendaciones para el Top 3 de clientes automáticamente
    for cliente in nombres_top_clientes:
        sugerencias = recomendar(cliente, modelo, matriz, le)
        print(f"\n> Recomendación para {cliente}:")
        print(f"  Le sugerimos ofrecer: {list(sugerencias)}")



if __name__ == "__main__":
    ejecutar_sistema()