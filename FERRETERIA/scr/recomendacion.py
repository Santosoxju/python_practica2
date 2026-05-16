import pandas as pd

# Diccionario oficial alineado con el PDF y tu inventario real
PRODUCTOS_RELACIONADOS = {
    "Taladro": ["Brocas", "Extensiones", "Tornillos"],
    "Martillo": ["Clavos", "Organizadores", "Cinta métrica"],
    "Pintura": ["Brocha", "Rodillo", "Cinta masking"]
}

def recomendar(cliente, modelo, matriz, le, top_n=3):
    """
    Genera recomendaciones híbridas combinando KNN y reglas de asociación
    basadas en los productos reales de ventas.xlsx
    """
    if cliente not in matriz.index:
        return ["Cliente no existe"]
    
    # 1. Lógica Base (KNN - Similitud de clientes)
    vector = matriz.loc[cliente].values.reshape(1, -1)
    distancia, indices = modelo.kneighbors(vector, n_neighbors=top_n+1)
    
    vect = matriz.index[indices.flatten()[1:]]
    recomendaciones_base = matriz.loc[vect].mean().sort_values(ascending=False)
    productos_knn = list(le.inverse_transform(recomendaciones_base.index.astype(int)))
    
    # 2. Evolución (Recomendación Inteligente y Contextual)
    lista_final_recomendaciones = []
    
    # Detectamos qué productos ha comprado el cliente en la realidad
    productos_comprados_por_cliente = matriz.columns[matriz.loc[cliente] > 0]
    nombres_comprados = le.inverse_transform(productos_comprados_por_cliente.astype(int))
    
    # Si en su historial real compró un Taladro o un Martillo, detonamos los complementarios
    for prod_comprado in nombres_comprados:
        if prod_comprado in PRODUCTOS_RELACIONADOS:
            for complemento in PRODUCTOS_RELACIONADOS[prod_comprado]:
                if complemento not in lista_final_recomendaciones:
                    lista_final_recomendaciones.append(complemento)
                    
    # 3. Mezcla final con el modelo KNN
    for prod in productos_knn:
        if prod not in lista_final_recomendaciones and prod not in nombres_comprados:
            lista_final_recomendaciones.append(prod)
            
    return lista_final_recomendaciones[:top_n]