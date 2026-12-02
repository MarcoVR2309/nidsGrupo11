import json
import os
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
CART_MODEL_PATH = BASE_DIR / "agente_nids_cart.pkl"
METRICS_PATH = BASE_DIR / "metricas_benchmark.json"
MLP_MODEL_PATH = BASE_DIR / "agente_nids_mlp.keras"
MLP_PREPROCESSOR_PATH = BASE_DIR / "preprocesador_mlp.pkl"

CATEGORICAL_COLS = ("protocol_type", "service", "flag")


def resolver_ruta_test() -> Path:
    """Resuelve la ruta de KDDTest.parquet de forma independiente al CWD."""
    candidatos = [
        PROJECT_DIR / "data" / "KDDTest.parquet",
        BASE_DIR / "KDDTest.parquet",
    ]
    for ruta in candidatos:
        if ruta.exists():
            return ruta
    return candidatos[0]


@st.cache_resource
def cargar_recursos_base():
    """Carga el pipeline CART, métricas trazables y dataset ciego KDDTest+."""
    modelo = joblib.load(CART_MODEL_PATH)
    with open(METRICS_PATH, encoding="utf-8") as f:
        metricas = json.load(f)
    df_test = pd.read_parquet(resolver_ruta_test())
    return modelo, metricas, df_test


@st.cache_resource
def cargar_recursos_mlp():
    """Carga perezosa del preprocesador y red neuronal MLP solo bajo demanda."""
    import tensorflow as tf

    pre_mlp = joblib.load(MLP_PREPROCESSOR_PATH)
    modelo_mlp = tf.keras.models.load_model(MLP_MODEL_PATH)
    return pre_mlp, modelo_mlp


def extraer_ruta_decision_cart(pipeline, X_fila: pd.DataFrame) -> list[dict]:
    """
    Extrae las reglas reales recorridas por una instancia en el árbol CART.
    Desescala los umbrales numéricos a sus unidades originales para legibilidad SOC.
    """
    preprocessor = pipeline.named_steps["Preprocessor"]
    scaler = pipeline.named_steps["Scaler"]
    cart = pipeline.named_steps["CART"]

    X_pre = preprocessor.transform(X_fila)
    X_scaled = scaler.transform(X_pre)

    feature_names = list(preprocessor.get_feature_names_out())
    tree = cart.tree_
    node_indicator = cart.decision_path(X_scaled)
    node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    reglas = []
    paso = 0
    for node_id in node_indices:
        if tree.children_left[node_id] == tree.children_right[node_id]:
            continue
        paso += 1
        feat_idx = int(tree.feature[node_id])
        feat_name = str(feature_names[feat_idx])
        thr_scaled = float(tree.threshold[node_id])
        val_scaled = float(X_scaled[0, feat_idx])
        val_pre = float(X_pre[0, feat_idx])

        raw_thr = thr_scaled * float(scaler.scale_[feat_idx]) + float(scaler.mean_[feat_idx])
        operador = "<=" if val_scaled <= thr_scaled else ">"

        if feat_name in CATEGORICAL_COLS:
            cat_raw = str(X_fila[feat_name].iloc[0])
            valor_str = f"{cat_raw} (cód. {int(round(val_pre))})"
            cond_str = f"código {operador} {raw_thr:.2f}"
        else:
            valor_str = f"{val_pre:.4g}"
            cond_str = f"{operador} {raw_thr:.4g}"

        reglas.append(
            {
                "Paso": paso,
                "Atributo": feat_name,
                "Valor_Paquete": valor_str,
                "Condición_CART": cond_str,
                "Muestras_Nodo_Train": int(tree.n_node_samples[node_id]),
            }
        )
    return reglas


def evaluar_perfil_atributos(paquete_fila: pd.Series, percentiles: dict) -> list[dict]:
    """
    Construye el perfil visual de los 3 atributos críticos frente a percentiles
    históricos reales (p05, p50, p95) del tráfico legítimo en KDDTrain+.
    """
    val_bytes = float(paquete_fila["src_bytes"])
    val_count = float(paquete_fila["count"])
    val_port_rate = float(paquete_fila["dst_host_same_src_port_rate"])

    p_bytes = percentiles["src_bytes"]
    p_count = percentiles["count"]
    p_port = percentiles["dst_host_same_src_port_rate"]

    # 1. Volumen de bytes de origen (tratamiento explícito de carga útil nula = 0 bytes)
    if val_bytes == 0.0:
        estado_bytes = "warning"
        msg_bytes = (
            f"0 bytes — Paquete sin carga útil (posible sonda o inundación SYN; "
            f"mediana normal={p_bytes['p50']:.0f} B, p95={p_bytes['p95']:.0f} B)"
        )
        prog_bytes = 0.05
    elif val_bytes <= p_bytes["p95"]:
        estado_bytes = "success"
        msg_bytes = (
            f"{val_bytes:,.0f} bytes — Dentro del percentil 95 de tráfico normal "
            f"(p50={p_bytes['p50']:.0f} B, p95={p_bytes['p95']:.0f} B)"
        )
        prog_bytes = float(min(max(val_bytes / max(p_bytes["p95"], 1.0), 0.0), 1.0))
    else:
        estado_bytes = "error"
        msg_bytes = (
            f"{val_bytes:,.0f} bytes — Anomalía volumétrica: supera p95 normal "
            f"({p_bytes['p95']:,.0f} B)"
        )
        prog_bytes = 1.0

    # 2. Conexiones concurrentes en ventana de 2 segundos (count)
    if val_count <= p_count["p50"]:
        estado_count = "success"
        msg_count = (
            f"{val_count:.0f} conexiones — Flujo habitual bajo mediana normal "
            f"(p50={p_count['p50']:.0f}, p95={p_count['p95']:.0f})"
        )
    elif val_count <= p_count["p95"]:
        estado_count = "warning"
        msg_count = (
            f"{val_count:.0f} conexiones — Concurrencia moderada-alta entre p50 y p95 "
            f"(p50={p_count['p50']:.0f}, p95={p_count['p95']:.0f})"
        )
    else:
        estado_count = "error"
        msg_count = (
            f"{val_count:.0f} conexiones — Ráfaga anómala: supera p95 normal "
            f"({p_count['p95']:.0f} hilos en 2s)"
        )
    prog_count = float(min(max(val_count / max(p_count["p95"], 1.0), 0.0), 1.0))

    # 3. Tasa de conexiones al mismo puerto origen en host destino
    if val_port_rate <= p_port["p50"]:
        estado_port = "success"
        msg_port = (
            f"{val_port_rate:.2f} — Tasa dentro de mediana normal "
            f"(p50={p_port['p50']:.2f}, p95={p_port['p95']:.2f})"
        )
    elif val_port_rate <= p_port["p95"]:
        estado_port = "warning"
        msg_port = (
            f"{val_port_rate:.2f} — Tasa elevada entre p50 y p95 normal "
            f"(p50={p_port['p50']:.2f}, p95={p_port['p95']:.2f})"
        )
    else:
        estado_port = "error"
        msg_port = (
            f"{val_port_rate:.2f} — Concentración extrema de puerto origen: supera p95 "
            f"({p_port['p95']:.2f})"
        )
    prog_port = float(min(max(val_port_rate / max(p_port["p95"], 1e-6), 0.0), 1.0))

    return [
        {
            "titulo": "1. Volumen de Bytes de Origen (`src_bytes`)",
            "valor": val_bytes,
            "estado": estado_bytes,
            "mensaje": msg_bytes,
            "progreso": prog_bytes,
        },
        {
            "titulo": "2. Conexiones Concurrentes en 2 Segundos (`count`)",
            "valor": val_count,
            "estado": estado_count,
            "mensaje": msg_count,
            "progreso": prog_count,
        },
        {
            "titulo": "3. Tasa de Mismo Puerto Origen en Host Destino (`dst_host_same_src_port_rate`)",
            "valor": val_port_rate,
            "estado": estado_port,
            "mensaje": msg_port,
            "progreso": prog_port,
        },
    ]


def generar_nota_soc(prediccion: int, prob_ataque: float, reglas_cart: list[dict]) -> str:
    """Genera una nota operativa dinámica coherente con el veredicto del modelo CART."""
    n_reglas = len(reglas_cart)
    primer_atrib = reglas_cart[0]["Atributo"] if reglas_cart else "src_bytes"
    if prediccion == 0:
        return (
            f"💡 **Nota del SOC (Tráfico Permitido):** El árbol de decisión CART evaluó {n_reglas} "
            f"condiciones jerárquicas (iniciando por `{primer_atrib}`) y ubicó el paquete dentro de una "
            f"hoja de tráfico legítimo con confianza de {(1.0 - prob_ataque) * 100:.1f}%. No se requiere "
            "contención perimetral."
        )
    return (
        f"🛡️ **Nota del SOC (Intrusión Bloqueada):** El árbol de decisión CART atravesó {n_reglas} "
        f"nodos discriminantes (partiendo desde `{primer_atrib}`) y clasificó la conexión como maliciosa "
        f"con probabilidad de {prob_ataque * 100:.1f}%, activando el bloqueo preventivo en el perímetro."
    )


def render_alerta_barra(estado: str, texto: str):
    if estado == "success":
        st.success(texto)
    elif estado == "warning":
        st.warning(texto)
    else:
        st.error(texto)


def registrar_en_historial(registros: list[dict]):
    if "historial_soc" not in st.session_state:
        st.session_state["historial_soc"] = []
    st.session_state["historial_soc"].extend(registros)


def main():
    st.set_page_config(page_title="SOC - NIDS Corporativo", layout="wide", page_icon="🛡️")

    if "historial_soc" not in st.session_state:
        st.session_state["historial_soc"] = []
    if "ultima_latencia_ms" not in st.session_state:
        st.session_state["ultima_latencia_ms"] = None

    try:
        agente_nids, metricas, df_test = cargar_recursos_base()
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(
            "Error crítico cargando los recursos del agente NIDS "
            f"(`agente_nids_cart.pkl`, `metricas_benchmark.json` o `KDDTest.parquet`). Detalle: {exc}"
        )
        return

    st.title("🛡️ Centro de Operaciones de Seguridad (SOC)")
    st.markdown("### Agente de Detección de Intrusiones Perimetrales (NIDS) — Benchmark NSL-KDD")
    st.markdown("---")

    # --- BARRA LATERAL ---
    with st.sidebar:
        st.header("⚙️ Simulador de Tráfico Perimetral")
        st.info(
            "**Entorno Simulado (NSL-KDD / KDDTest+):** Este panel ingesta registros reales del conjunto "
            "de prueba ciego (`22,544` flujos, incluyendo 17 subtipos de ataques no vistos en entrenamiento). "
            "No sustituye a un sensor de red productivo sobre tráfico cifrado contemporáneo."
        )

        modo_operacion = st.radio(
            "Modo de interceptación:",
            (
                "Paquete Individual",
                "Modo Ráfaga (25 paquetes)",
                "Modo Ráfaga (50 paquetes)",
            ),
        )

        tipo_simulacion = st.radio(
            "Perfil de tráfico a muestrear:",
            (
                "Aleatorio (Cualquiera)",
                "Forzar paquete Legítimo (Normal)",
                "Forzar paquete Malicioso (Ataque)",
            ),
        )

        st.markdown("---")
        activar_hibrido = st.toggle(
            "🧠 Activar Comparación Híbrida (CART vs. MLP)",
            value=False,
            help="Carga bajo demanda la red neuronal MLP para contrastar sus predicciones y ajustar su umbral τ.",
        )

        mlp_meta = metricas["holdout_kddtest"]["mlp"]
        tau_youden = float(mlp_meta["thresholds"]["youden"]["threshold"])
        tau_soc = float(mlp_meta["thresholds"]["soc_fpr_le_005"]["threshold"])
        tau_mlp_activo = tau_youden

        if activar_hibrido:
            regimen_tau = st.selectbox(
                "Régimen de umbral MLP (τ):",
                (
                    "Calibrado Youden (desde JSON)",
                    "Operativo SOC FPR ≤ 5% (desde JSON)",
                    "Slider Estándar (0.05 - 0.95)",
                    "Ajuste Fino Completo (0.0001 - 0.9500)",
                ),
            )
            if regimen_tau == "Calibrado Youden (desde JSON)":
                tau_mlp_activo = tau_youden
                st.caption(f"Umbral calibrado óptimo Youden cargado: `τ = {tau_mlp_activo:.4f}`")
            elif regimen_tau == "Operativo SOC FPR ≤ 5% (desde JSON)":
                tau_mlp_activo = tau_soc
                st.caption(f"Umbral operativo SOC cargado: `τ = {tau_mlp_activo:.4f}`")
            elif regimen_tau == "Slider Estándar (0.05 - 0.95)":
                default_clamped = float(np.clip(tau_youden, 0.05, 0.95))
                tau_mlp_activo = st.slider(
                    "Umbral de decisión MLP (τ)",
                    min_value=0.05,
                    max_value=0.95,
                    value=default_clamped,
                    step=0.01,
                    help=(
                        f"El óptimo Youden del benchmark ({tau_youden:.4f}) es < 0.05; "
                        "se inicia en el límite inferior 0.05. Usa 'Calibrado Youden' o 'Ajuste Fino' para valores < 0.05."
                    ),
                )
            else:
                tau_mlp_activo = st.slider(
                    "Umbral de decisión MLP fino (τ)",
                    min_value=0.0001,
                    max_value=0.9500,
                    value=round(tau_youden, 4),
                    step=0.0001,
                    format="%.4f",
                )

        st.markdown("---")
        analizar_btn = st.button("🔍 Interceptar y Analizar", type="primary", use_container_width=True)

    # --- CABECERA CON MÉTRICAS REALES Y TRAZABLES ---
    cart_cv = metricas["cv_10fold"]["scaled"]["CART"]
    cart_holdout = metricas["holdout_kddtest"]["cart"]
    latencia_actual = st.session_state["ultima_latencia_ms"]
    latencia_str = f"{latencia_actual:.3f} ms" if latencia_actual is not None else "En espera"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Exactitud 10-Fold CV (KDDTrain+)",
            value=f"{cart_cv['accuracy_mean'] * 100:.2f}%",
            delta=f"±{cart_cv['accuracy_std'] * 100:.2f}% desv. est.",
            delta_color="off",
        )
    with col2:
        delta_shift = (cart_holdout["accuracy"] - cart_cv["accuracy_mean"]) * 100
        st.metric(
            label="Exactitud Prueba Ciega (KDDTest+)",
            value=f"{cart_holdout['accuracy'] * 100:.2f}%",
            delta=f"{delta_shift:.2f} pp vs CV (17 ataques nuevos)",
            delta_color="off",
        )
    with col3:
        st.metric(
            label="Falsas Alarmas CART (KDDTest+ FPR)",
            value=f"{cart_holdout['fpr'] * 100:.2f}%",
            delta=f"ROC-AUC: {cart_holdout['roc_auc']:.4f}",
            delta_color="off",
        )
    with col4:
        latencia_placeholder = st.empty()
        latencia_placeholder.metric(
            label="Latencia Real por Paquete",
            value=latencia_str,
            delta="Inferencia medida en vivo",
            delta_color="off",
        )

    # --- EXPANDER DE CONFIGURACIÓN E HIPERPARÁMETROS ---
    with st.expander("⚙️ Configuración e Hiperparámetros del Modelo Desplegado", expanded=False):
        cart_step = agente_nids.named_steps["CART"]
        cart_params = cart_step.get_params()
        c_cfg1, c_cfg2 = st.columns(2)
        with c_cfg1:
            st.markdown("**Tubería Activa (`sklearn.pipeline.Pipeline`)**")
            st.json(
                {
                    "pasos": list(agente_nids.named_steps.keys()),
                    "n_features_entrada": int(agente_nids.n_features_in_),
                    "profundidad_real_arbol": int(cart_step.tree_.max_depth),
                    "total_nodos": int(cart_step.tree_.node_count),
                    "total_hojas": int(cart_step.get_n_leaves()),
                    "hiperparametros_cart": {
                        "criterion": cart_params["criterion"],
                        "splitter": cart_params["splitter"],
                        "max_depth": cart_params["max_depth"],
                        "min_samples_split": cart_params["min_samples_split"],
                        "min_samples_leaf": cart_params["min_samples_leaf"],
                        "ccp_alpha": cart_params["ccp_alpha"],
                        "random_state": cart_params["random_state"],
                    },
                }
            )
        with c_cfg2:
            st.markdown("**Referencia Benchmark Holdout (`KDDTest+`, n = 22,544)**")
            th = mlp_meta["thresholds"]
            df_ref = pd.DataFrame(
                [
                    {
                        "Modelo / Régimen": "CART Pipeline (Desplegado)",
                        "Umbral": "N/A",
                        "Accuracy": f"{cart_holdout['accuracy']*100:.2f}%",
                        "Recall": f"{cart_holdout['recall']*100:.2f}%",
                        "FPR": f"{cart_holdout['fpr']*100:.2f}%",
                        "FNR": f"{cart_holdout['fnr']*100:.2f}%",
                        "ROC-AUC": f"{cart_holdout['roc_auc']:.4f}",
                    },
                    {
                        "Modelo / Régimen": "MLP Estándar",
                        "Umbral": "0.5000",
                        "Accuracy": f"{th['default_050']['accuracy']*100:.2f}%",
                        "Recall": f"{th['default_050']['recall']*100:.2f}%",
                        "FPR": f"{th['default_050']['fpr']*100:.2f}%",
                        "FNR": f"{th['default_050']['fnr']*100:.2f}%",
                        "ROC-AUC": f"{mlp_meta['roc_auc']:.4f}",
                    },
                    {
                        "Modelo / Régimen": "MLP Calibrado (Youden)",
                        "Umbral": f"{th['youden']['threshold']:.4f}",
                        "Accuracy": f"{th['youden']['accuracy']*100:.2f}%",
                        "Recall": f"{th['youden']['recall']*100:.2f}%",
                        "FPR": f"{th['youden']['fpr']*100:.2f}%",
                        "FNR": f"{th['youden']['fnr']*100:.2f}%",
                        "ROC-AUC": f"{mlp_meta['roc_auc']:.4f}",
                    },
                    {
                        "Modelo / Régimen": "MLP Operativo SOC",
                        "Umbral": f"{th['soc_fpr_le_005']['threshold']:.4f}",
                        "Accuracy": f"{th['soc_fpr_le_005']['accuracy']*100:.2f}%",
                        "Recall": f"{th['soc_fpr_le_005']['recall']*100:.2f}%",
                        "FPR": f"{th['soc_fpr_le_005']['fpr']*100:.2f}%",
                        "FNR": f"{th['soc_fpr_le_005']['fnr']*100:.2f}%",
                        "ROC-AUC": f"{mlp_meta['roc_auc']:.4f}",
                    },
                ]
            )
            st.dataframe(df_ref, use_container_width=True, hide_index=True)

    st.markdown("---")

    # --- LÓGICA DE INTERCEPTACIÓN Y PREDICCIÓN ---
    if analizar_btn:
        if tipo_simulacion == "Forzar paquete Legítimo (Normal)":
            df_filtrado = df_test[df_test["class"] == "normal"]
        elif tipo_simulacion == "Forzar paquete Malicioso (Ataque)":
            df_filtrado = df_test[df_test["class"] != "normal"]
        else:
            df_filtrado = df_test

        if modo_operacion == "Paquete Individual":
            n_muestras = 1
        elif modo_operacion == "Modo Ráfaga (25 paquetes)":
            n_muestras = 25
        else:
            n_muestras = 50

        lote_muestra = df_filtrado.sample(n=min(n_muestras, len(df_filtrado)), replace=False)
        X_lote = lote_muestra.drop(columns=["class", "classnum"], errors="ignore")
        etiquetas_reales_txt = lote_muestra["class"].astype(str).tolist()
        etiquetas_reales_bin = (lote_muestra["class"] != "normal").astype(int).to_numpy()

        # Inferencia real medida con perf_counter
        t_inicio = time.perf_counter()
        preds_cart = agente_nids.predict(X_lote)
        probs_cart = agente_nids.predict_proba(X_lote)[:, 1]
        latencia_total_ms = (time.perf_counter() - t_inicio) * 1000.0
        latencia_por_paquete_ms = latencia_total_ms / len(X_lote)
        st.session_state["ultima_latencia_ms"] = latencia_por_paquete_ms
        latencia_placeholder.metric(
            label="Latencia Real por Paquete",
            value=f"{latencia_por_paquete_ms:.3f} ms",
            delta="Inferencia medida en vivo",
            delta_color="off",
        )

        # Inferencia opcional del MLP para comparación híbrida
        probs_mlp = None
        preds_mlp = None
        latencia_mlp_ms = None
        if activar_hibrido:
            pre_mlp, modelo_mlp = cargar_recursos_mlp()
            t_mlp = time.perf_counter()
            X_lote_mlp = pre_mlp.transform(X_lote)
            probs_mlp = modelo_mlp.predict(X_lote_mlp, verbose=0).flatten()
            preds_mlp = (probs_mlp >= tau_mlp_activo).astype(int)
            latencia_mlp_ms = ((time.perf_counter() - t_mlp) * 1000.0) / len(X_lote)

        # Registro en historial SOC de sesión
        ahora_str = datetime.now().strftime("%H:%M:%S")
        nuevos_logs = []
        for idx_row in range(len(X_lote)):
            fila_raw = lote_muestra.iloc[idx_row]
            pred_c = int(preds_cart[idx_row])
            real_b = int(etiquetas_reales_bin[idx_row])
            entry = {
                "Hora": ahora_str,
                "Protocolo": str(fila_raw["protocol_type"]),
                "Servicio": str(fila_raw["service"]),
                "Flag": str(fila_raw["flag"]),
                "src_bytes": int(fila_raw["src_bytes"]),
                "count": int(fila_raw["count"]),
                "dst_host_same_src_port_rate": round(float(fila_raw["dst_host_same_src_port_rate"]), 3),
                "Etiqueta_Real": etiquetas_reales_txt[idx_row],
                "Real_Bin": real_b,
                "Pred_CART": pred_c,
                "Veredicto_CART": "Ataque" if pred_c == 1 else "Normal",
                "Confianza_CART": round(float(probs_cart[idx_row] if pred_c == 1 else 1.0 - probs_cart[idx_row]), 4),
                "Acierto_CART": pred_c == real_b,
                "Latencia_ms": round(latencia_por_paquete_ms, 4),
            }
            if probs_mlp is not None:
                pred_m = int(preds_mlp[idx_row])
                entry["Prob_MLP"] = round(float(probs_mlp[idx_row]), 5)
                entry["Veredicto_MLP"] = "Ataque" if pred_m == 1 else "Normal"
            nuevos_logs.append(entry)
        registrar_en_historial(nuevos_logs)

        if n_muestras == 1:
            paquete_fila = lote_muestra.iloc[0]
            prediccion = int(preds_cart[0])
            prob_ataque = float(probs_cart[0])
            confianza = prob_ataque if prediccion == 1 else (1.0 - prob_ataque)
            etiqueta_real = etiquetas_reales_txt[0]

            st.subheader("Veredicto del Agente CART:")
            if prediccion == 0:
                st.success(
                    f"✅ TRÁFICO LEGÍTIMO: Paquete permitido | Confianza CART: **{confianza * 100:.1f}%** "
                    f"| Latencia: **{latencia_por_paquete_ms:.3f} ms** | Etiqueta real (`KDDTest+`): `{etiqueta_real}`"
                )
            else:
                st.error(
                    f"🚨 ALERTA DE INTRUSIÓN: Paquete bloqueado | Confianza CART: **{confianza * 100:.1f}%** "
                    f"| Latencia: **{latencia_por_paquete_ms:.3f} ms** | Etiqueta real (`KDDTest+`): `{etiqueta_real}`"
                )

            st.markdown("#### Metadatos de Red del Paquete Interceptado:")
            d_col1, d_col2, d_col3, d_col4, d_col5 = st.columns(5)
            d_col1.metric("Protocolo / Servicio", f"{paquete_fila['protocol_type']} / {paquete_fila['service']}")
            d_col2.metric("Flag TCP", str(paquete_fila["flag"]))
            d_col3.metric("Bytes Origen (src_bytes)", f"{int(paquete_fila['src_bytes']):,}")
            d_col4.metric("Conexiones (count)", int(paquete_fila["count"]))
            d_col5.metric("Tasa Puertos Dest.", f"{float(paquete_fila['dst_host_same_src_port_rate']):.2f}")

            # --- COMPARACIÓN HÍBRIDA OPCIONAL (CART vs. MLP) ---
            if activar_hibrido and probs_mlp is not None:
                st.markdown("---")
                st.markdown("### 🧠 Comparación Híbrida en Vivo (CART vs. MLP)")
                prob_m = float(probs_mlp[0])
                pred_m = int(preds_mlp[0])
                hc1, hc2, hc3 = st.columns(3)
                hc1.metric(
                    "Veredicto CART",
                    "🚨 Ataque (1)" if prediccion == 1 else "✅ Normal (0)",
                    delta=f"P(Ataque)={prob_ataque:.4f} | {latencia_por_paquete_ms:.3f} ms",
                    delta_color="off",
                )
                hc2.metric(
                    f"Veredicto MLP (τ = {tau_mlp_activo:.4f})",
                    "🚨 Ataque (1)" if pred_m == 1 else "✅ Normal (0)",
                    delta=f"P(Ataque)={prob_m:.5f} | {latencia_mlp_ms:.3f} ms",
                    delta_color="off",
                )
                consenso = "✅ Consenso entre modelos" if prediccion == pred_m else "⚠️ Discrepancia CART vs MLP"
                hc3.metric("Estado de Consenso", consenso, delta=f"Real: {etiqueta_real}", delta_color="off")

            # --- MÓDULO XAI EXCLUSIVO DE CART ---
            st.markdown("---")
            st.markdown("### 📊 Explicabilidad del Agente (XAI Exclusivo del Clasificador CART)")
            st.caption(
                "Alcance metodológico: tanto la ruta de decisión extraída como las importancias Gini del "
                "benchmark corresponden exclusivamente a la lógica del árbol de decisión CART."
            )

            reglas_cart = extraer_ruta_decision_cart(agente_nids, X_lote)
            st.markdown("#### Ruta Real de Nodos Evaluada en CART (`decision_path` con umbrales desescalados)")
            if reglas_cart:
                st.dataframe(pd.DataFrame(reglas_cart), use_container_width=True, hide_index=True)
            else:
                st.write("El paquete cayó directamente en el nodo raíz del árbol.")

            st.markdown("#### Perfil Contextual de los Tres Atributos Críticos frente a Percentiles Legítimos (`KDDTrain+`)")
            barras_perfil = evaluar_perfil_atributos(paquete_fila, metricas["normal_traffic_percentiles"])
            for item in barras_perfil:
                st.markdown(f"##### {item['titulo']}")
                render_alerta_barra(item["estado"], item["mensaje"])
                st.progress(item["progreso"])

            st.info(generar_nota_soc(prediccion, prob_ataque, reglas_cart))

        else:
            # --- MODO RÁFAGA (25 o 50 PAQUETES) ---
            st.subheader(f"📦 Análisis en Modo Ráfaga ({len(X_lote)} paquetes reales de KDDTest+)")
            aciertos_lote = int(np.sum(preds_cart == etiquetas_reales_bin))
            ataques_detectados = int(np.sum(preds_cart == 1))
            normales_permitidos = int(np.sum(preds_cart == 0))
            exactitud_lote = aciertos_lote / len(X_lote) * 100.0

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Paquetes Procesados", len(X_lote))
            b2.metric("Alertas de Intrusión (CART)", ataques_detectados)
            b3.metric(
                "Exactitud en Ráfaga",
                f"{exactitud_lote:.1f}%",
                delta=f"{aciertos_lote}/{len(X_lote)} aciertos",
                delta_color="off",
            )
            b4.metric("Latencia Media / Paquete", f"{latencia_por_paquete_ms:.4f} ms", delta=f"Total lote: {latencia_total_ms:.2f} ms", delta_color="off")

            df_lote_res = pd.DataFrame(nuevos_logs)
            cols_vista = [
                "Protocolo",
                "Servicio",
                "Flag",
                "src_bytes",
                "count",
                "Etiqueta_Real",
                "Veredicto_CART",
                "Confianza_CART",
                "Acierto_CART",
            ]
            if probs_mlp is not None:
                cols_vista.extend(["Prob_MLP", "Veredicto_MLP"])
            st.dataframe(df_lote_res[cols_vista], use_container_width=True, hide_index=True)

            if activar_hibrido and probs_mlp is not None:
                aciertos_mlp = int(np.sum(preds_mlp == etiquetas_reales_bin))
                acuerdo = float(np.mean(preds_cart == preds_mlp) * 100.0)
                st.info(
                    f"🧠 **Resumen Híbrido en Ráfaga (τ = {tau_mlp_activo:.4f}):** "
                    f"Exactitud CART: `{exactitud_lote:.1f}%` ({latencia_por_paquete_ms:.4f} ms/paq) vs. "
                    f"Exactitud MLP: `{aciertos_mlp / len(X_lote) * 100:.1f}%` ({latencia_mlp_ms:.4f} ms/paq) | "
                    f"Acuerdo entre modelos: `{acuerdo:.1f}%`."
                )

    else:
        st.info(
            "📡 Agente NIDS en espera. Selecciona el modo de interceptación en el panel izquierdo y "
            "haz clic en **Interceptar y Analizar**."
        )

    # --- HISTORIAL DE INCIDENTES (LOG SOC EN SESIÓN) ---
    st.markdown("---")
    st.markdown("### 📑 Historial de Incidentes de Sesión (Log SOC)")
    historial = st.session_state["historial_soc"]
    if historial:
        df_hist = pd.DataFrame(historial)
        total_ses = len(df_hist)
        bloqueados_ses = int((df_hist["Pred_CART"] == 1).sum())
        permitidos_ses = int((df_hist["Pred_CART"] == 0).sum())
        acierto_ses = float(df_hist["Acierto_CART"].mean() * 100.0)

        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Total Analizados (Sesión)", total_ses)
        h2.metric("Bloqueados (Intrusión)", bloqueados_ses)
        h3.metric("Permitidos (Normal)", permitidos_ses)
        h4.metric("Tasa de Acierto Real", f"{acierto_ses:.1f}%")

        st.dataframe(df_hist.iloc[::-1].head(100), use_container_width=True, hide_index=True)

        btn_c1, btn_c2 = st.columns([1, 3])
        with btn_c1:
            csv_bytes = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Exportar Log SOC (.csv)",
                data=csv_bytes,
                file_name="historial_incidentes_soc.csv",
                mime="text/csv",
            )
        with btn_c2:
            if st.button("🗑️ Limpiar historial de sesión"):
                st.session_state["historial_soc"] = []
                st.rerun()
    else:
        st.caption("Aún no se han registrado paquetes interceptados en la sesión actual.")


if __name__ == "__main__":
    main()
