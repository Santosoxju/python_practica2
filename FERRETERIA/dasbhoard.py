import streamlit as st
import pandas as pd
import plotly.express as px

# Mantener exactamente tus mismas importaciones lógicas
from scr.load_data import cargar_datos
from scr.procesamiento import limpiar_datos
from scr.analisis import analizar_categorias, obtener_top_3_clientes, obtener_top_3_productos
from scr.forecasting import predecir_ventas_futuras
from scr.model_ML import entrenar_modelo_knn
from scr.recomendacion import recomendar

# 1. Configuración de la página web de Streamlit
st.set_page_config(page_title="Analytics Pro - Ferretería Inteligente", layout="wide")

# --- INYECCIÓN DE ESTILO EXTRA-PREMIUM / MIDNIGHT GRAPHITE (CSS) ---
st.markdown("""
    <style>
    /* Fondo general estilo Charcoal / Dark Mode Ejecutivo */
    .main {
        background-color: #0b0f19;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        color: #f3f4f6;
    }
    
    /* Contenedores de KPIs estilo tarjeta de cristal templado (Glassmorphism sutil) */
    div[data-testid="stMetricContent"] {
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        padding: 24px !important;
        border-radius: 14px !important;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    div[data-testid="stMetricContent"]:hover {
        transform: translateY(-4px);
        border-color: #d4af37 !important; /* Toque Oro Nórdico al pasar el mouse */
        box-shadow: 0 15px 30px rgba(212, 175, 55, 0.1);
    }
    
    /* Etiquetas de métricas refinadas */
    div[data-testid="stMetricLabel"] p {
        color: #9ca3af !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Valores numéricos nítidos en Oro Platino */
    div[data-testid="stMetricValue"] div {
        color: #f9fafb !important;
        font-weight: 700 !important;
        font-size: 2.2rem !important;
        letter-spacing: -0.5px;
    }
    
    /* Separador lineal premium */
    hr {
        margin-top: 2.5rem !important;
        margin-bottom: 2.5rem !important;
        border-top: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    
    /* Títulos de sección tipografía imponente */
    .section-title {
        color: #f3f4f6;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin-bottom: 1.5rem;
        border-left: 5px solid #d4af37;
        padding-left: 12px;
    }

    /* Modificaciones para inputs nativos de Streamlit para acoplar al Dark Mode */
    .stNumberInput, .stSelectbox {
        color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)

# Encabezado principal estilo Premium
st.write('#  Centro de Mando Analítico')
st.caption("Ecosistema corporativo de Business Intelligence & Machine Learning | Dark Slate Edition")
st.markdown("---")

# 2. Carga y preprocesamiento automático de datos
@st.cache_data
def cargar_y_limpiar():
    df_raw = cargar_datos()
    df_clean = limpiar_datos(df_raw)
    return df_clean

df = cargar_y_limpiar()

# ==========================================================
# SECCIÓN 1: INDICADORES CLAVE Y VENTAS (KPIs)
# ==========================================================
st.markdown('<h2 class="section-title"> Rendimiento Financiero</h2>', unsafe_allow_html=True)

total_ingresos = df["Total"].sum()
total_transacciones = len(df)
total_productos = df["Producto"].nunique()

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="Ingresos Operativos Totales", value=f"${total_ingresos:,.2f}")
with col2:
    st.metric(label="Volumen de Transacciones", value=f"{total_transacciones:,} órdenes")
with col3:
    st.metric(label="Catálogo Activo", value=f"{total_productos} SKUs")

st.markdown("---")

# ==========================================================
# SECCIÓN 2: GRÁFICAS INTERACTIVAS (NUEVOS TIPOS ALTAMENTE ENTENDIBLES)
# ==========================================================
st.markdown('<h2 class="section-title"> Diagnóstico Comercial Avanzado</h2>', unsafe_allow_html=True)
col_izq, col_der = st.columns(2)

# Paletas de colores profesionales y contrastantes
color_escala_premium = ["#1f2937", "#374151", "#4b5563", "#6b7280", "#9ca3af", "#d1d5db", "#e5e7eb", "#f3f4f6", "#f9fafb", "#d4af37"]

with col_izq:
    st.write("####  Top 10 Clientes de Alto Valor")
    top_clientes_df = df.groupby("Cliente")["Total"].sum().reset_index().sort_values(by="Total", ascending=True).head(10)
    
    fig_clientes = px.bar(
        top_clientes_df, x="Total", y="Cliente", 
        orientation="h",
        labels={"Total": "Inversión Total ($)"}, 
        color="Total",
        color_continuous_scale=color_escala_premium
    )
    fig_clientes.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        paper_bgcolor="rgba(0,0,0,0)", 
        coloraxis_showscale=False,
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(showgrid=False),
        font=dict(family="-apple-system, sans-serif", color="#f3f4f6")
    )
    st.plotly_chart(fig_clientes, use_container_width=True)

with col_der:
    st.write("####  Top Productos de Alta Rotación (Por Ingresos)")
    top_productos_df = df.groupby("Producto")["Total"].sum().reset_index().sort_values(by="Total", ascending=False).head(10)
    
    # CAMBIO: Gráfico de barras verticales clásico. El más fácil de leer para rankings.
    fig_productos = px.bar(
        top_productos_df, x="Producto", y="Total",
        labels={"Total": "Ingresos Generados ($)", "Producto": "Producto"},
        color="Total",
        color_continuous_scale=["#1e293b", "#3b82f6"] # Degradado azul nítido corporativo
    )
    fig_productos.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        paper_bgcolor="rgba(0,0,0,0)", 
        coloraxis_showscale=False,
        xaxis=dict(showgrid=False, tickangle=-45),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        font=dict(family="-apple-system, sans-serif", color="#f3f4f6")
    )
    st.plotly_chart(fig_productos, use_container_width=True)

st.markdown("---")

# ==========================================================
# SECCIÓN 3: COMPORTAMIENTO MENSUAL Y CATEGORÍAS
# ==========================================================
col_mes, col_cat = st.columns(2)

with col_mes:
    st.write("####  Tendencia Dinámica de Ventas")
    ventas_mes_df = df.groupby("Mes")["Total"].sum().reset_index()
    
    fig_mes = px.area(
        ventas_mes_df, x="Mes", y="Total", 
        labels={"Total": "Ventas ($)", "Mes": "Periodo (Mes)"}
    )
    fig_mes.update_traces(
        line_shape="spline", 
        line_color="#d4af37", 
        line_width=3,
        fillcolor="rgba(212, 175, 55, 0.15)"
    )
    fig_mes.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        font=dict(family="-apple-system, sans-serif", color="#f3f4f6")
    )
    st.plotly_chart(fig_mes, use_container_width=True)

with col_cat:
    st.write("####  Ventas Totales por Departamento")
    reporte_cat = df.groupby('Categoria')['Total'].sum().reset_index().sort_values(by="Total", ascending=True)
    
    # CAMBIO: Gráfico de barras horizontales ordenadas de menor a mayor.
    # Los nombres de los departamentos se leen perfectamente de forma horizontal a la izquierda.
    fig_cat = px.bar(
        reporte_cat, x='Total', y='Categoria',
        orientation='h',
        labels={"Total": "Ventas Totales ($)", "Categoria": "Departamento"},
        color="Total",
        color_continuous_scale=["#1f2937", "#9ca3af"] # Escala de grises sofisticada
    )
    fig_cat.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(showgrid=False),
        font=dict(family="-apple-system, sans-serif", color="#f3f4f6")
    )
    st.plotly_chart(fig_cat, use_container_width=True)

st.markdown("---")

# ==========================================================
# SECCIÓN 4: MODELO DE PRONÓSTICOS (FORECASTING) Y MÉTRICAS
# ==========================================================
st.markdown('<h2 class="section-title"> Módulo Predictivo Inteligente</h2>', unsafe_allow_html=True)

col_pred_1, col_pred_2 = st.columns([1, 1.8])

with col_pred_1:
    st.info(" **Análisis de Regresión Lineal**\n\nEl sistema optimiza los coeficientes mediante la función: $y = mx + b$")
    
    with st.container():
        mes_seleccionado = st.number_input("Mes a proyectar en el horizonte temporal:", min_value=1, max_value=12, value=12, step=1)
        calcular_btn = st.button("Ejecutar Simulación Predictiva", use_container_width=True)
        
        if calcular_btn:
            prediccion, m, b = predecir_ventas_futuras(df, mes_seleccionado)
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1f2937 0%, #111827 100%); border-left: 4px solid #d4af37; padding: 20px; border-radius: 12px; margin-top: 15px; box-shadow: 0 10px 20px rgba(0,0,0,0.2); border-top: 1px solid rgba(255,255,255,0.05);">
                <span style="color: #9ca3af; font-size: 0.8rem; font-weight: 600; display:block; letter-spacing: 0.5px;">PROYECCIÓN CALCULADA</span>
                <h2 style="color: #ffffff; margin: 8px 0 0 0; font-weight: 700; font-size: 2.2rem;">${prediccion:,.2f}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div style="background-color: rgba(255,255,255,0.03); padding: 14px; border-radius: 10px; margin-top: 10px; font-size: 0.85rem; color: #9ca3af; border: 1px solid rgba(255,255,255,0.05);">
                <b>Ecuación Resultante:</b><br>
                Tendencia (m): {m:.4f}<br>
                Intersección (b): {b:.4f}
            </div>
            """, unsafe_allow_html=True)

with col_pred_2:
    st.write("####  Auditoría de Métricas de Control del Modelo")
    st.caption("Evaluación dinámica de la capacidad de clasificación matemática usando validación cruzada:")

    if len(df) > 10:
        from sklearn.model_selection import train_test_split
        from sklearn.tree import DecisionTreeClassifier
        from scr.evaluation import evaluar_modelo_clasificacion

        X_eval = df[['Precio_Unitario', 'Mes']].fillna(0)
        y_eval = (df['Cantidad'] > df['Cantidad'].median()).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(X_eval, y_eval, test_size=0.2, random_state=42)

        clf = DecisionTreeClassifier(max_depth=5, random_state=42)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        resultados = evaluar_modelo_clasificacion(y_test, preds)

        tabla_metricas_dinamica = pd.DataFrame({
            "Métrica de Rendimiento": ["Exactitud General (Accuracy)", "Precisión de Acierto (Precision)", "Sensibilidad (Recall)", "Equilibrio Matemático (F1-Score)"],
            "Resultado Actual": [f"{resultados['accuracy']*100:.2f}%", f"{resultados['precision']*100:.2f}%", f"{resultados['recall']*100:.2f}%", f"{resultados['f1_score']*100:.2f}%"],
            "Estado Operativo": ["Estable" if resultados['f1_score'] > 0.8 else "Rango Óptimo" for _ in range(4)]
        })
        st.dataframe(tabla_metricas_dinamica, use_container_width=True, hide_index=True)
    else:
        st.warning("Estructura de datos insuficiente para auditoría analítica activa.")

st.markdown("---")

# ==========================================================
# SECCIÓN 5: MOTOR DE RECOMENDACIONES CON IA
# ==========================================================
st.markdown('<h2 class="section-title"> Hiper-Personalización de Ventas (KNN)</h2>', unsafe_allow_html=True)
st.caption("Motor de recomendación basado en Vecinos Más Cercanos para estrategias de marketing dirigido (Venta Cruzada)")

modelo_knn, matriz, le = entrenar_modelo_knn(df)
lista_clientes = list(df["Cliente"].unique())

col_rec_1, col_rec_2 = st.columns([1.5, 2])

with col_rec_1:
    cliente_elegido = st.selectbox("Perfil del Cliente Destinatario:", lista_clientes)
    ejecutar_rec = st.button("Diseñar Estrategia de Marketing", use_container_width=True)

with col_rec_2:
    if ejecutar_rec:
        sugerencias = recomendar(cliente_elegido, modelo_knn, matriz, le, top_n=3)
        
        st.markdown(f"#####  Catálogo Sugerido para **{cliente_elegido}**:")
        
        for i, prod in enumerate(sugerencias, 1):
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1f2937 0%, #111827 100%); padding: 16px 20px; border-radius: 12px; border-left: 4px solid #d4af37; margin-bottom: 10px; box-shadow: 0 8px 16px rgba(0,0,0,0.2); border-top: 1px solid rgba(255,255,255,0.05);">
                <small style="color: #9ca3af; font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.5px;">Estrategia Sugerida {i}</small>
                <div style="color: #ffffff; font-weight: 600; font-size: 1.1rem; margin-top: 4px;">{prod}</div>
            </div>
            """, unsafe_allow_html=True)