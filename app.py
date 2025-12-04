import streamlit as st
import pandas as pd
import numpy as np
import io # Necesario para guardar gráficos en buffer y descargarlos
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, accuracy_score
import plotly.express as px
import plotly.graph_objects as go
import time

# --- Constantes y Configuración de Estilos (Branding RP - Verde Olivo) ---
ACCENT_COLOR = '#748C45' # Tono verde olivo
LOGO_TEXT = "RP DataLab"

# Establecer configuración de la página y título
st.set_page_config(
    page_title=f"{LOGO_TEXT} 🧪 Análisis y Modelado Predictivo",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS
st.markdown(f"""
<style>
.stApp {{
    background-color: #f0f2f6; /* Fondo claro */
}}
.sidebar .sidebar-content {{
    background-color: #ffffff; /* Sidebar blanco */
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 12px;
}}
.stTabs [data-baseweb="tab"] {{
    font-size: 16px;
    font-weight: bold;
    color: {ACCENT_COLOR}; /* Color de acento verde olivo para las pestañas */
}}
h1, h2, h3, .logo-text {{
    color: {ACCENT_COLOR};
}}
</style>
""", unsafe_allow_html=True)

# --- Funciones de Utilidad ---

@st.cache_data
def load_sample_data():
    """Genera un DataFrame de ejemplo para la demostración."""
    np.random.seed(42)
    data_size = 300
    
    feature_a = np.random.rand(data_size) * 100
    feature_b = feature_a * 0.5 + np.random.randn(data_size) * 15
    feature_c = np.random.randn(data_size) * 10 + 50
    
    category = np.random.choice(['Sector A', 'Sector B', 'Sector C'], data_size, p=[0.4, 0.3, 0.3])
    
    target_reg = feature_a * 1.2 + feature_b * 0.8 + np.random.randn(data_size) * 20
    target_cls = (target_reg > np.mean(target_reg)).astype(int)
    
    feature_c[np.random.choice(data_size, 15, replace=False)] = np.nan
    
    # Añadir algunos outliers manuales para probar la herramienta
    feature_a[0] = 300
    feature_b[1] = -100
    
    df = pd.DataFrame({
        'Feature_A': feature_a,
        'Feature_B': feature_b,
        'Feature_C': feature_c,
        'Category': category,
        'Target_Reg': target_reg,
        'Target_Cls': target_cls,
        'Date_Sim': pd.to_datetime(pd.Series(pd.date_range('2023-01-01', periods=data_size, freq='D')).dt.strftime('%Y-%m-%d')) # Columna de fecha simulada
    })
    return df

# --- Módulo de Carga de Datos ---
def data_loading_module():
    # --- Carga de archivo ---# Aquí se maneja CSV o Excel y se crea el dataframe df
    st.header(f"1. Carga y Preparación de Datos 📊")
    st.info("Carga tu archivo CSV o Excel para comenzar el análisis. La aplicación acepta formatos comunes (CSV, XLS, XLSX) y realiza una carga robusta con manejo de errores.")

    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Sube tu archivo (CSV, XLS, XLSX)", type=["csv", "xls", "xlsx"])
    
    with col2:
        if st.button("Restaurar Dataset Original"):
            if 'df_original' in st.session_state:
                st.session_state.df = st.session_state.df_original.copy()
                st.success("Dataset restaurado al estado original de carga.")
            else:
                st.warning("No hay un dataset original guardado para restaurar.")

    df = None
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            # --- Validación de archivo ---
            if df.empty or df.shape[0] == 0 or df.shape[1] == 0:
                st.error("Revisa el separador del CSV o la hoja del Excel, no se cargaron datos (0 filas o 0 columnas).")
                st.session_state.df = None
                return
            
            st.session_state.df = df
            st.session_state.df_original = df.copy() # Guardar original para resetear si es necesario
            st.success("Archivo cargado exitosamente.")
        except Exception as e:
            st.error(f"Error al cargar el archivo: {e}")
            st.session_state.df = load_sample_data() # Cargar sample si falla
    elif 'df' not in st.session_state:
        df = load_sample_data()
        st.session_state.df = df
        st.session_state.df_original = df.copy()
        st.warning("Usando dataset de ejemplo para demostración.")

    if 'df' in st.session_state and st.session_state.df is not None:
        st.subheader("Vista Previa de los Datos")
        st.dataframe(st.session_state.df.head(10), use_container_width=True)
        st.write(f"Dimensiones del Dataset: {st.session_state.df.shape[0]} Filas, {st.session_state.df.shape[1]} Columnas")

# --- Módulo EDA (Análisis Exploratorio de Datos) ---
def eda_module():
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Por favor, primero carga un dataset en la sección 'Inicio'.")
        return

    df = st.session_state.df.copy()
    st.header("2. Análisis Exploratorio de Datos (EDA) 🔍")

    tabs = st.tabs(["Estadísticas", "Valores Faltantes", "Correlación y Distribución", "Detección de Outliers", "Ajuste de Tipos de Columna"])

    # --- Sección de Estadísticas y Tipos ---
    with tabs[0]:
        st.subheader("Estadísticas Descriptivas")
        st.dataframe(df.describe(include='all').T, use_container_width=True) # include='all' para categóricas/fechas
        
        st.subheader("Tipos de Datos y Valores Únicos")
        data_info = pd.DataFrame({
            'Tipo de Dato': df.dtypes,
            'Valores Únicos': df.nunique(),
            'Valores Faltantes': df.isnull().sum()
        })
        st.dataframe(data_info, use_container_width=True)

    # --- Sección de Valores Faltantes ---
    with tabs[1]:
        st.subheader("Gestión de Valores Faltantes (NaN)")
        if df.isnull().sum().sum() == 0:
            st.success("¡Excelente! No hay valores faltantes en el dataset.")
        else:
            missing_data = df.isnull().sum()[df.isnull().sum() > 0].sort_values(ascending=False)
            st.warning(f"Se encontraron {missing_data.shape[0]} columnas con valores faltantes.")
            
            fig, ax = plt.subplots(figsize=(10, 5))
            missing_data.plot(kind='bar', color=ACCENT_COLOR, ax=ax)
            ax.set_title("Conteo de Valores Faltantes por Columna")
            ax.set_ylabel("Cantidad de NaN")
            st.pyplot(fig)
            
            st.markdown("---")
            st.write("Utiliza el módulo de Imputación de la sección anterior para limpiar tu dataset.")

    # --- Sección de Correlación y Distribución ---
    with tabs[2]:
        numeric_cols = df.select_dtypes(include=np.number).columns
        
        st.subheader("🔗 Correlaciones entre variables numéricas")
        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr()
            
            # Mostrar como tabla (como solicitaste)
            st.dataframe(corr.style.background_gradient(cmap='Greens').format(precision=2), use_container_width=True)

            # Mostrar como Heatmap (bonito con plotly)
            st.subheader("Visualización Heatmap")
            fig = px.imshow(corr, 
                            text_auto=".2f", 
                            aspect="auto",
                            color_continuous_scale=px.colors.sequential.Plotly3,
                            title="Heatmap de Correlación")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Se necesitan al menos dos columnas numéricas para calcular la correlación.")
        
        st.subheader("Visualización de Distribución")
        dist_col = st.selectbox("Selecciona columna para visualizar:", df.columns)
        if df[dist_col].dtype in ['int64', 'float64']:
            hist_fig = px.histogram(df, x=dist_col, marginal="box", color_discrete_sequence=[ACCENT_COLOR],
                                    title=f"Distribución de {dist_col}")
            st.plotly_chart(hist_fig, use_container_width=True)
        else:
            bar_fig = px.bar(df[dist_col].value_counts().reset_index(), x='index', y=dist_col, 
                             color_discrete_sequence=[ACCENT_COLOR],
                             labels={'index': dist_col, dist_col: 'Conteo'},
                             title=f"Frecuencia de {dist_col}")
            st.plotly_chart(bar_fig, use_container_width=True)

    # --- Sección de Detección de Outliers ---
    with tabs[3]:
        st.subheader("Detección Simple de Outliers (Media ± 3 * Desviación Estándar)")
        st.info("Para eliminar outliers de forma interactiva y avanzada, ve a la sección '6. Limpieza y Modificación de Datos'.")
        
        outlier_data = []
        numeric_cols = df.select_dtypes(include=np.number).columns
        
        if not numeric_cols.empty:
            for col in numeric_cols:
                data = df[col].dropna()
                if data.empty: continue

                mean = data.mean()
                std = data.std()
                
                # Criterio: valores fuera de (media - 3*std) o (media + 3*std)
                lower_bound = mean - 3 * std
                upper_bound = mean + 3 * std
                
                outliers = data[(data < lower_bound) | (data > upper_bound)]
                count = len(outliers)
                percentage = (count / len(df)) * 100
                
                outlier_data.append({
                    'Columna': col,
                    'Cantidad de Outliers (3σ)': count,
                    'Porcentaje del Total': f"{percentage:.2f}%"
                })
            
            outlier_df = pd.DataFrame(outlier_data)
            outlier_df = outlier_df.sort_values(by='Cantidad de Outliers (3σ)', ascending=False)
            st.dataframe(outlier_df, use_container_width=True)
        else:
            st.warning("No hay columnas numéricas para la detección de outliers.")

    # --- Sección de Ajuste de Tipos de Columna ---
    with tabs[4]:
        st.subheader("Corrección Manual de Tipos de Columna")
        st.info("Utiliza esta sección si Pandas ha interpretado incorrectamente una columna (e.g., números como texto).")
        
        col_to_change = st.selectbox("Selecciona la columna a modificar:", df.columns, key="type_col_select")
        current_dtype = df[col_to_change].dtype
        
        st.write(f"Tipo de dato actual: **{current_dtype}**")
        
        target_dtype = st.selectbox("Selecciona el nuevo tipo de dato:", 
                                    ['Mantener Actual', 'Numérico (float)', 'Categórico (str)', 'Fecha (datetime)'],
                                    key="type_dtype_select")
        
        if st.button("Aplicar Cambio de Tipo"):
            try:
                if target_dtype == 'Numérico (float)':
                    st.session_state.df[col_to_change] = pd.to_numeric(st.session_state.df[col_to_change], errors='coerce')
                    st.session_state.df[col_to_change] = st.session_state.df[col_to_change].astype('float64')
                elif target_dtype == 'Categórico (str)':
                    st.session_state.df[col_to_change] = st.session_state.df[col_to_change].astype('str')
                elif target_dtype == 'Fecha (datetime)':
                    st.session_state.df[col_to_change] = pd.to_datetime(st.session_state.df[col_to_change], errors='coerce')
                
                st.success(f"Tipo de columna '{col_to_change}' cambiado a {target_dtype}.")
                st.rerun()
            except Exception as e:
                st.error(f"Error al cambiar el tipo de dato: {e}. Revisa el formato de los datos en la columna.")

# --- Módulo Clustering (K-Means) ---
def clustering_module():
    # (El código de clustering se mantiene igual)
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Por favor, primero carga un dataset en la sección 'Inicio'.")
        return

    df = st.session_state.df.copy().select_dtypes(include=np.number).dropna() # Limpiar NaN y seleccionar solo numéricas
    st.header("3. Clustering y Segmentación (K-Means) 🧬")
    st.markdown("Utiliza el algoritmo K-Means para descubrir grupos naturales en tus datos.")

    numeric_cols = df.columns
    if len(numeric_cols) < 2:
        st.error("Se necesitan al menos dos columnas numéricas sin valores faltantes para el Clustering.")
        return

    st.subheader("Selección de Características y Parámetros")
    
    col1, col2 = st.columns(2)
    with col1:
        feature_x = st.selectbox("Eje X (Característica Principal):", numeric_cols, key='cl_x')
    with col2:
        feature_y = st.selectbox("Eje Y (Característica Secundaria):", [col for col in numeric_cols if col != feature_x], key='cl_y')

    n_clusters = st.slider("Número de Clusters (K):", min_value=2, max_value=10, value=3)

    if st.button("Ejecutar K-Means"):
        with st.spinner('Entrenando modelo de Clustering...'):
            X = df[[feature_x, feature_y]].values
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
            df['Cluster'] = kmeans.fit_predict(X_scaled).astype(str)
            
            st.success(f"Clustering completado con {n_clusters} clusters.")
            
            st.subheader("Visualización de Clusters")
            
            cluster_fig = px.scatter(df, x=feature_x, y=feature_y, color='Cluster', 
                                     hover_data=['Cluster', feature_x, feature_y],
                                     title=f'Clusters K-Means (K={n_clusters})',
                                     color_discrete_sequence=px.colors.qualitative.T10)
            
            st.plotly_chart(cluster_fig, use_container_width=True)
            
            st.subheader("Estadísticas de Grupos")
            cluster_summary = df.groupby('Cluster')[[feature_x, feature_y]].agg(['mean', 'median', 'count'])
            st.dataframe(cluster_summary, use_container_width=True)

# --- Módulo Modelos Predictivos (ML) ---
def models_module():
    # (El código de modelado se mantiene igual)
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Por favor, primero carga un dataset en la sección 'Inicio'.")
        return

    df = st.session_state.df.copy().select_dtypes(include=np.number).dropna() # Limpiar NaN y seleccionar solo numéricas
    st.header("4. Modelos Predictivos (ML) 🤖")
    st.markdown("Prepara y entrena modelos de Regresión Lineal o Clasificación Logística.")
    
    numeric_cols = df.columns.tolist()
    if not numeric_cols:
        st.error("No hay columnas numéricas suficientes para entrenar modelos.")
        return

    # 1. Selección de Tarea y Variable Objetivo
    task = st.radio("Selecciona la Tarea:", ['Regresión', 'Clasificación'])
    target_col = st.selectbox("Selecciona la Variable Objetivo (Y):", numeric_cols)
    
    feature_options = [col for col in numeric_cols if col != target_col]
    features_X = st.multiselect("Selecciona las Características (X):", feature_options, default=feature_options[:min(2, len(feature_options))])

    if not features_X:
        st.warning("Debes seleccionar al menos una característica.")
        return

    # 2. Configuración del Modelo
    test_size = st.slider("Tamaño del Conjunto de Prueba:", 0.1, 0.5, 0.3, 0.05)
    
    if st.button("Entrenar Modelo"):
        with st.spinner(f'Entrenando modelo de {task}...'):
            
            X = df[features_X]
            y = df[target_col]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            st.success("Datos divididos y listos.")
            st.subheader("Resultados y Evaluación")
            
            if task == 'Regresión':
                model = LinearRegression()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                st.write(f"**Modelo:** Regresión Lineal")
                st.write(f"**Error Cuadrático Medio (MSE):** {mse:.2f}")
                st.write(f"**Coeficiente de Determinación (R²):** {r2:.2f}")
                
                results_df = pd.DataFrame({'Real': y_test, 'Predicción': y_pred})
                pred_fig = px.scatter(results_df, x='Real', y='Predicción', 
                                      title='Predicciones vs. Valores Reales', color_discrete_sequence=[ACCENT_COLOR])
                pred_fig.add_trace(go.Scatter(x=results_df['Real'], y=results_df['Real'], mode='lines', name='Línea Ideal'))
                st.plotly_chart(pred_fig, use_container_width=True)
                
            elif task == 'Clasificación':
                if y.nunique() > 2:
                    st.error("Para Clasificación Logística, la variable objetivo debe ser binaria (solo 2 valores únicos).")
                    return
                
                model = LogisticRegression(solver='liblinear', random_state=42)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                accuracy = accuracy_score(y_test, y_pred)
                cm = confusion_matrix(y_test, y_pred)
                
                st.write(f"**Modelo:** Regresión Logística")
                st.write(f"**Precisión (Accuracy):** {accuracy:.2f}")

                st.subheader("Matriz de Confusión")
                cm_fig = px.imshow(cm, labels=dict(x="Predicción", y="Real", color="Conteo"),
                                   x=['Clase 0', 'Clase 1'], y=['Clase 0', 'Clase 1'],
                                   text_auto=True, color_continuous_scale="Teal",
                                   title="Matriz de Confusión")
                st.plotly_chart(cm_fig, use_container_width=True)

# --- Módulo de Gráficos Rápidos ---
def quick_graphics_module():
    # (El código de gráficos rápidos se mantiene igual)
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Por favor, primero carga un dataset en la sección 'Inicio'.")
        return

    df = st.session_state.df.copy().dropna()
    st.header("5. Gráficos Rápidos y Descarga 📈")
    st.markdown("Genera gráficos Matplotlib/Seaborn de alta calidad y descárgalos fácilmente.")
    
    st.subheader("Configuración del Gráfico")
    
    col_plot, col_x, col_y = st.columns(3)
    
    with col_plot:
        plot_type = st.selectbox("Selecciona Tipo de Gráfico:", 
                                 ['Histograma', 'Diagrama de Dispersión (Scatter)', 'Boxplot', 'Gráfico de Barras'])
        
    with col_x:
        feature_x = st.selectbox("Eje X:", df.columns, key='g_x')

    feature_y = None
    if plot_type in ['Diagrama de Dispersión (Scatter)', 'Boxplot', 'Gráfico de Barras']:
        with col_y:
            feature_y = st.selectbox("Eje Y:", [col for col in df.columns if col != feature_x], key='g_y')

    if st.button("Generar Gráfico"):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        try:
            if plot_type == 'Histograma':
                sns.histplot(df, x=feature_x, kde=True, color=ACCENT_COLOR, ax=ax)
                ax.set_title(f"Histograma de {feature_x}")
            
            elif plot_type == 'Diagrama de Dispersión (Scatter)' and feature_y:
                sns.scatterplot(data=df, x=feature_x, y=feature_y, ax=ax, color=ACCENT_COLOR)
                ax.set_title(f"Diagrama de Dispersión: {feature_x} vs {feature_y}")

            elif plot_type == 'Boxplot' and feature_y:
                if df[feature_x].nunique() < 20 and df[feature_x].dtype not in ['int64', 'float64']:
                    sns.boxplot(data=df, x=feature_x, y=feature_y, ax=ax, palette=[ACCENT_COLOR])
                    ax.set_title(f"Boxplot de {feature_y} por {feature_x}")
                else:
                    st.error("Para Boxplot, el Eje X (variable categórica/grupal) debe tener < 20 valores únicos.")
                    st.stop()

            elif plot_type == 'Gráfico de Barras' and feature_y:
                if df[feature_x].nunique() < 20 and df[feature_x].dtype not in ['int64', 'float64']:
                    sns.barplot(data=df, x=feature_x, y=feature_y, ax=ax, color=ACCENT_COLOR)
                    ax.set_title(f"Gráfico de Barras de {feature_y} por {feature_x}")
                else:
                    st.error("Para Barras, el Eje X (variable categórica) debe tener < 20 valores únicos.")
                    st.stop()
            
            st.pyplot(fig)
            
            st.subheader("Descargar Gráfico")
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', bbox_inches='tight', dpi=300) # 300 DPI para alta calidad
            buffer.seek(0)
            
            st.download_button(
                label="Descargar como PNG de alta calidad (300 DPI)",
                data=buffer,
                file_name=f"{plot_type.lower()}_{feature_x}_{feature_y or 'dist'}.png",
                mime="image/png"
            )

        except Exception as e:
            st.error(f"Error al generar el gráfico. Verifica la selección de columnas: {e}")

# --- Nuevo Módulo: Limpieza Interactiva y Outliers ---
def data_cleaning_module():
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Por favor, primero carga un dataset en la sección 'Inicio'.")
        return

    st.header("6. Limpieza y Modificación de Datos 🧹")
    st.markdown("Elimina outliers automáticamente o selecciona puntos específicos para borrarlos.")

    # Siempre trabajar sobre una copia del estado actual
    df = st.session_state.df.copy()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    tab1, tab2 = st.tabs(["Eliminación Automática de Outliers", "Eliminación Manual Segura"])

    # --- Tab 1: Eliminación Automática ---
    with tab1:
        st.subheader("Filtrado Automático de Outliers")
        
        col_select = st.selectbox("Columna para evaluar outliers:", numeric_cols)
        method = st.radio("Método de detección:", ["Z-Score (Desviación Estándar)", "IQR (Rango Intercuartílico)"])
        
        if col_select:
            data_col = df[col_select].dropna()
            
            if method == "Z-Score (Desviación Estándar)":
                threshold = st.slider("Umbral Z-Score (σ):", 1.0, 5.0, 3.0, 0.1)
                mean = data_col.mean()
                std = data_col.std()
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
                
                outliers = data_col[(data_col < lower_bound) | (data_col > upper_bound)]
                st.write(f"Rango aceptado: [{lower_bound:.2f}, {upper_bound:.2f}]")
                
            else: # IQR
                factor = st.slider("Factor IQR (1.5 es estándar):", 0.5, 3.0, 1.5, 0.1)
                Q1 = data_col.quantile(0.25)
                Q3 = data_col.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                outliers = data_col[(data_col < lower_bound) | (data_col > upper_bound)]
                st.write(f"Rango aceptado (IQR): [{lower_bound:.2f}, {upper_bound:.2f}]")

            st.write(f"**Outliers detectados:** {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
            
            if not outliers.empty:
                st.dataframe(df.loc[outliers.index], use_container_width=True)
                
                if st.button(f"Eliminar {len(outliers)} filas (Automático)", type="primary"):
                    st.session_state.df = df.drop(outliers.index).reset_index(drop=True)
                    st.success(f"Se eliminaron {len(outliers)} filas correctamente.")
                    st.rerun()
            else:
                st.info("No se encontraron outliers con los parámetros seleccionados.")

    # --- Tab 2: Eliminación Manual Robusta (Data Editor) ---
    with tab2:
        st.subheader("Eliminación Manual Precisa")
        st.markdown("""
        **Instrucciones:**
        1. Usa el gráfico para **identificar visualmente** los puntos anómalos (pasa el cursor para ver el `Index`).
        2. Busca esos registros en la tabla de abajo.
        3. Marca la casilla **'Eliminar'** en la tabla para borrarlos.
        """)
        
        col_x = st.selectbox("Eje X (Visualización):", numeric_cols, index=0)
        col_y = st.selectbox("Eje Y (Visualización):", numeric_cols, index=min(1, len(numeric_cols)-1))
        
        # Resetear índice para asegurar que 'Index' sea una columna visible y única
        df_display = df.reset_index().rename(columns={'index': 'Index'})
        
        # Gráfico para identificación
        fig = px.scatter(df_display, x=col_x, y=col_y, hover_data=['Index'], 
                         title="Identificador Visual de Puntos",
                         color_discrete_sequence=[ACCENT_COLOR])
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.write("### Tabla de Edición (Selecciona para Borrar)")
        
        # Agregamos una columna temporal 'Eliminar' inicializada en False
        df_display['Eliminar'] = False
        
        # Configuración del editor: Columna 'Eliminar' al principio, editable
        column_config = {
            "Eliminar": st.column_config.CheckboxColumn(
                "¿Eliminar?",
                help="Marca para borrar esta fila",
                default=False,
            ),
            "Index": st.column_config.NumberColumn(
                "ID Original",
                disabled=True
            )
        }
        
        # Mostrar el editor de datos
        edited_df = st.data_editor(
            df_display,
            key="data_editor_manual",
            column_config=column_config,
            use_container_width=True,
            hide_index=True,
            num_rows="fixed" # No permitir agregar filas nuevas, solo editar
        )
        
        # Lógica de eliminación
        if st.button("Confirmar Eliminación de Seleccionados", type="primary"):
            # Filtrar las filas donde 'Eliminar' es True
            rows_to_delete = edited_df[edited_df['Eliminar'] == True]
            
            if not rows_to_delete.empty:
                # Obtener los índices originales de las filas a borrar
                indices_to_drop = rows_to_delete['Index'].tolist()
                
                # Borrar del dataframe de sesión usando los índices originales
                # Importante: st.session_state.df no tiene la columna 'Index' ni 'Eliminar', usamos iloc/loc
                st.session_state.df = st.session_state.df.drop(index=indices_to_drop).reset_index(drop=True)
                
                st.success(f"Se eliminaron {len(indices_to_drop)} filas correctamente.")
                st.rerun()
            else:
                st.warning("No has seleccionado ninguna fila para eliminar.")

# --- Módulo de Notas y Resumen para Informes ---
def reporting_module():
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Por favor, primero carga un dataset en la sección 'Inicio'.")
        return

    df = st.session_state.df
    st.header("7. Reportes y Notas del Ingeniero 📝")
    st.markdown("Documenta tus hallazgos y genera un resumen de tu análisis para informes rápidos.")

    # --- Campo Notas del Ingeniero ---
    st.subheader("Notas del Ingeniero de Datos")
    
    # Usar session_state para persistir las notas
    if 'engineer_notes' not in st.session_state:
        st.session_state.engineer_notes = ""

    notes = st.text_area(
        "Escribe tus observaciones clave, anomalías, o decisiones de limpieza de datos aquí:",
        value=st.session_state.engineer_notes,
        height=200,
        key="notes_area"
    )
    st.session_state.engineer_notes = notes # Asegurar que se guarde el valor al cambiar

    # --- Botón para Descargar Resumen ---
    st.subheader("Descargar Resumen del Análisis")
    st.info("Genera un archivo Markdown (.md) con la información general, estadísticas y datos de faltantes y outliers.")

    if st.button("Generar Resumen y Descargar"):
        # 1. Información General
        summary_md = f"# Resumen de Análisis del DataLab\n\n"
        summary_md += f"**Fecha del Reporte:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        summary_md += f"**Dimensiones del Dataset:** {df.shape[0]} Filas, {df.shape[1]} Columnas\n\n"
        summary_md += f"## Notas del Ingeniero\n\n{st.session_state.engineer_notes or '*(No se agregaron notas)*'}\n\n"

        # 2. Resumen Estadístico (Numéricas)
        summary_md += f"## Estadísticas Descriptivas (Numéricas)\n\n"
        summary_md += df.describe().to_markdown() + "\n\n"

        # 3. Faltantes
        summary_md += f"## Conteo de Valores Faltantes\n\n"
        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ['Columna', 'Faltantes']
        missing_df = missing_df[missing_df['Faltantes'] > 0]
        summary_md += missing_df.to_markdown(index=False) + "\n\n"

        # 4. Outliers (Reutilizando la lógica de detección)
        outlier_data = []
        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols:
            data = df[col].dropna()
            if data.empty: continue
            mean, std = data.mean(), data.std()
            outliers = data[(data < mean - 3 * std) | (data > mean + 3 * std)]
            outlier_data.append({
                'Columna': col,
                'Outliers (3σ)': len(outliers),
                'Porcentaje': f"{(len(outliers) / len(df)) * 100:.2f}%"
            })
        
        summary_md += f"## Detección de Outliers (3 Desviaciones Estándar)\n\n"
        outlier_df = pd.DataFrame(outlier_data)
        summary_md += outlier_df.to_markdown(index=False) + "\n\n"
        
        # Botón de descarga
        st.download_button(
            label="Descargar Reporte (.md)",
            data=summary_md,
            file_name="datalab_resumen_analisis.md",
            mime="text/markdown"
        )
        st.success("Resumen listo para descargar. Puedes copiar el contenido Markdown a Word/PowerPoint.")

# --- Estructura Principal de la Aplicación Streamlit ---
def main():
    
    st.markdown(f'<div class="logo-text"><h1 style="color:{ACCENT_COLOR};">RP DataLab 🔬 Ingeniería de Datos y Modelado</h1></div>', unsafe_allow_html=True)
    st.markdown("Plataforma interactiva para el Análisis Exploratorio, la Segmentación y el desarrollo de Modelos Predictivos.")

    # --- Guía Paso a Paso para el Usuario ---
    st.markdown("""
    ---
    ### 👨‍💻 Guía Rápida del DataLab:
    1. **Inicio y Carga:** Sube un archivo (CSV o Excel) desde la barra lateral izquierda o usa el dataset de ejemplo.
    2. **EDA:** Revisa la información general, **ajusta los tipos de columna si es necesario**, y detecta **outliers** y **faltantes**.
    3. **Correlación/Gráficos:** Usa los paneles de Correlación y Gráficos Rápidos (sección 5) para explorar relaciones y distribuciones.
    4. **Modelado:** Prueba modelos de **Clustering (K-Means)** y **Predictivos (ML)** para extraer valor.
    5. **Reporte:** Usa la sección 7 para documentar tus **Notas del Ingeniero** y descargar un resumen completo.
    ---
    """)

    # Sidebar para navegación
    st.sidebar.title("Navegación del DataLab")
    app_mode = st.sidebar.selectbox(
        "Elige la funcionalidad:",
        ("1. Inicio y Carga de Datos", "2. Análisis Exploratorio (EDA)", "3. Clustering (K-Means)", "4. Modelos Predictivos (ML)", "5. Gráficos Rápidos y Guardado", "6. Limpieza y Modificación de Datos", "7. Reportes y Notas")
    )

    # Lógica de enrutamiento
    if app_mode == "1. Inicio y Carga de Datos":
        data_loading_module()
    elif app_mode == "2. Análisis Exploratorio (EDA)":
        eda_module()
    elif app_mode == "3. Clustering (K-Means)":
        clustering_module()
    elif app_mode == "4. Modelos Predictivos (ML)":
        models_module()
    elif app_mode == "5. Gráficos Rápidos y Guardado":
        quick_graphics_module()
    elif app_mode == "6. Limpieza y Modificación de Datos":
        data_cleaning_module()
    elif app_mode == "7. Reportes y Notas":
        reporting_module()

if __name__ == "__main__":
    main()