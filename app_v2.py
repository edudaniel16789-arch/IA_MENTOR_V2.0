import streamlit as st
import pandas as pd
import numpy as np
import math
from sklearn.linear_model import LogisticRegression
import warnings

# Configuración de la página (título y diseño móvil)
st.set_page_config(page_title="EV Calculator", layout="centered")
warnings.filterwarnings('ignore')

# ==============================================================================
# ⚙️ 1. CONFIGURACIÓN & CACHÉ (Para velocidad)
# ==============================================================================
HORA_INICIO_OP = 9.0    
HORA_FIN_OP = 11.0      
EV_UMBRAL_MINIMO = 0.20 
BLOQUES_POR_HORA = 12   

# Usamos @st.cache_resource para entrenar el modelo UNA sola vez y no cada vez que tocas un botón
@st.cache_resource
def cargar_modelos_y_datos():
    status_text = st.empty()
    status_text.text("🔄 Cargando Cerebro Cuantitativo...")
    
    # --- DATA ENGINEER (Time Gate) ---
    try:
        df_time = pd.read_csv('trades_master_time.csv')
        df_time['Z_Score'] = -0.8
        
        # Reconstrucción lógica Mentor Strategy
        cond_align = [df_time['Alignment_Score'] >= 1.5, df_time['Alignment_Score'] <= -1.5]
        df_time['Z_Score'] += np.select(cond_align, [1.8, -3.0], default=0.0)
        df_time['Z_Score'] += np.where(df_time['Day_Ordinal'].isin([1, 2, 3]), 0.25, -0.1)
        df_time['Z_Score'] += np.where(df_time['Structure_Choch'] == 1, 0.3, 0.2)
        df_time['Z_Score'] += np.where(df_time['Timing_Despues'] == 1, 0.4, -0.6)
        
        es_int = (df_time['Liquidity_Si Bsl Interno']==1)|(df_time['Liquidity_Si Ssl Interno']==1)
        df_time['Z_Score'] += np.select([es_int, df_time['Liquidity_Unknown']==1], [0.3, -1.5], default=0.1)
        
        df_time['Mentor_Prob'] = 1 / (1 + np.exp(-df_time['Z_Score']))
        df_time['Mentor_EV'] = (df_time['Mentor_Prob'] * 1.5) - ((1 - df_time['Mentor_Prob']) * 1.0)
        
        df_time_good = df_time[df_time['Mentor_EV'] > 0.20].copy()
        df_time_good['Bucket_ID'] = np.floor(df_time_good['Time_Decimal'] * BLOQUES_POR_HORA).astype(int)
        df_time_good['Is_Profitable'] = np.where(df_time_good['Max_Potential_R'] >= 1.5, 1.5, -1.0)
        
        pnl_per_bucket = df_time_good.groupby('Bucket_ID')['Is_Profitable'].sum()
        valid_buckets = set(pnl_per_bucket[pnl_per_bucket > 0].index)
        
    except Exception as e:
        st.error(f"Error cargando Time Gate: {e}")
        valid_buckets = set()

    # --- QUANT MODELING ---
    model_1 = None
    model_15 = None
    cols_existentes = []
    
    try:
        df_ml = pd.read_csv('trades_encoded.csv')
        features = ['Day_Ordinal', 'Hour_Sin', 'Alignment_Score', 'Structure_Choch', 
                    'Timing_Rompimiento', 'Timing_Despues', 'Liquidity_Si Bsl Interno', 
                    'Liquidity_Si Ssl Interno', 'Liquidity_Si Ssl', 'Liquidity_Si Bsl', 
                    'Direction_Sell']
        
        cols_existentes = [c for c in features if c in df_ml.columns]
        X = df_ml[cols_existentes].fillna(0)
        
        # Modelo 1R
        y_1 = np.where(df_ml['Max_Potential_R'] >= 1.0, 1, 0)
        model_1 = LogisticRegression(class_weight='balanced', C=1.0, solver='liblinear')
        model_1.fit(X, y_1)
        
        # Modelo 1.5R
        y_15 = np.where(df_ml['Max_Potential_R'] >= 1.5, 1, 0)
        model_15 = LogisticRegression(class_weight='balanced', C=1.0, solver='liblinear')
        model_15.fit(X, y_15)
        
    except Exception as e:
        st.error(f"Error en Modelos ML: {e}")

    status_text.empty() # Limpiar mensaje de carga
    return valid_buckets, model_1, model_15, cols_existentes

# Cargar todo al iniciar
valid_buckets, model_1, model_15, cols_existentes = cargar_modelos_y_datos()

# ==============================================================================
# 📱 2. INTERFAZ GRÁFICA (FRONT-END)
# ==============================================================================
st.title("🧮 EV Calculator v2.0")
st.markdown("### ☁️ Mobile Edition")

# --- Inputs ---
col1, col2 = st.columns(2)
with col1:
    # Mapeo de opciones para valores numéricos
    map_intencion = {'🟢 COMPRA (LONG)': 0, '🔴 VENTA (SHORT)': 1}
    in_intencion = st.selectbox('Intención', list(map_intencion.keys()))
    val_intencion = map_intencion[in_intencion]

with col2:
    map_dia = {'Lunes': 0, 'Martes': 1, 'Miércoles': 2, 'Jueves': 3, 'Viernes': 4}
    in_dia = st.selectbox('Día', list(map_dia.keys()))
    val_dia = map_dia[in_dia]

st.markdown("---")
st.subheader("🕒 Tiempo (Hora NY)")
col_t1, col_t2 = st.columns(2)
with col_t1:
    val_hora = st.number_input("Hora", min_value=0, max_value=23, value=9)
with col_t2:
    val_minuto = st.number_input("Minuto", min_value=0, max_value=59, value=30, step=5)

st.markdown("---")
st.subheader("📊 Estructura y Liquidez")

map_estruc = {'Alcista 📈': 1, 'Bajista 📉': 2, 'Rango/Indef ↔️': 3}
col_s1, col_s2 = st.columns(2)
with col_s1:
    in_m15 = st.selectbox('Estruc. M15', list(map_estruc.keys()))
    val_m15 = map_estruc[in_m15]
with col_s2:
    in_m5 = st.selectbox('Estruc. M5', list(map_estruc.keys()))
    val_m5 = map_estruc[in_m5]

map_liq = {'Nada / Inducement': 0, 'Liquidez INTERNA': 2, 'Liquidez EXTERNA': 1}
in_liq = st.selectbox('Liquidez Tomada', list(map_liq.keys()))
val_liq = map_liq[in_liq]

col_ex1, col_ex2 = st.columns(2)
with col_ex1:
    map_choch = {'🔁 REVERSIÓN (CHOCH)': 1, '➡️ CONTINUACIÓN (BOS)': 0}
    in_choch = st.selectbox('Tipo Setup', list(map_choch.keys()))
    val_choch = map_choch[in_choch]
with col_ex2:
    map_timing = {'Rompimiento Directo': 1, 'After / Test': 2, 'Anticipada': 3}
    in_timing = st.selectbox('Timing', list(map_timing.keys()))
    val_timing = map_timing[in_timing]

# ==============================================================================
# 🚀 3. LÓGICA DE EJECUCIÓN
# ==============================================================================
if st.button('🔥 CALCULAR EV', use_container_width=True, type="primary"):
    
    # 1. Validación de Tiempo
    time_decimal = val_hora + (val_minuto / 60.0)
    bucket_actual = int(np.floor(time_decimal * BLOQUES_POR_HORA))
    
    # HARD GATE CHECKS
    stop = False
    if time_decimal < HORA_INICIO_OP or time_decimal >= HORA_FIN_OP:
        st.error(f"⛔ FUERA DE SESIÓN (09:00 - 11:00 NY). Actual: {val_hora:02d}:{val_minuto:02d}")
        stop = True
    elif bucket_actual not in valid_buckets:
        st.warning(f"❌ STOP: BLOQUE TÓXICO ({val_hora:02d}:{val_minuto:02d}). Esperanza Matemática Negativa histórica.")
        stop = True
        
    if not stop:
        # Feature Engineering (Igual a tu código original)
        align = 0.0
        if val_intencion == 0: # BUY
            if val_m15 == 1 and val_m5 == 1: align = 2.0
            elif val_m15 == 2: align = -2.0
            elif val_m5 == 2: align = -1.0
        else: # SELL
            if val_m15 == 2 and val_m5 == 2: align = 2.0
            elif val_m15 == 1: align = -2.0
            elif val_m5 == 1: align = -1.0
            
        l_bsl_int, l_ssl_int, l_bsl, l_ssl = 0, 0, 0, 0
        if val_intencion == 1: # SHORT
            if val_liq == 2: l_bsl_int = 1
            if val_liq == 1: l_bsl = 1
        else: # LONG
            if val_liq == 2: l_ssl_int = 1
            if val_liq == 1: l_ssl = 1
            
        input_data = {
            'Day_Ordinal': val_dia,
            'Hour_Sin': math.sin(2 * math.pi * time_decimal / 24),
            'Alignment_Score': align,
            'Structure_Choch': val_choch,
            'Timing_Rompimiento': 1 if val_timing == 1 else 0,
            'Timing_Despues': 1 if val_timing == 2 else 0,
            'Liquidity_Si Bsl Interno': l_bsl_int,
            'Liquidity_Si Ssl Interno': l_ssl_int,
            'Liquidity_Si Ssl': l_ssl,
            'Liquidity_Si Bsl': l_bsl,
            'Direction_Sell': val_intencion
        }
        
        input_df = pd.DataFrame([input_data])
        input_vector = input_df[cols_existentes]
        
        # Predicción
        prob_1 = model_1.predict_proba(input_vector)[0][1]
        prob_15 = model_15.predict_proba(input_vector)[0][1]
        
        ev_1 = (prob_1 * 1.0) - ((1 - prob_1) * 1.0)
        ev_15 = (prob_15 * 1.5) - ((1 - prob_15) * 1.0)
        best_ev = max(ev_1, ev_15)
        
        if best_ev < EV_UMBRAL_MINIMO:
            st.warning(f"⚠️ FILTRADO POR EV. Máximo: {best_ev:.2f}R (Mínimo {EV_UMBRAL_MINIMO}R)")
        else:
            if ev_15 >= ev_1:
                rec_rr, rec_ev, rec_prob = "1 : 1.5", ev_15, prob_15
                msg = "Alta probabilidad: Busca mayor recorrido."
            else:
                rec_rr, rec_ev, rec_prob = "1 : 1", ev_1, prob_1
                msg = "Probabilidad ajustada: Toma 1:1."
            
            st.success("✅ EJECUTAR TRADE")
            
            # Métricas visuales grandes
            c1, c2, c3 = st.columns(3)
            c1.metric("EV Calculado", f"+{rec_ev:.2f}R")
            c2.metric("Probabilidad", f"{rec_prob*100:.1f}%")
            c3.metric("RR Óptimo", rec_rr)
            
            st.info(f"💡 {msg}")