# app.py
from flask import Flask, jsonify, request
import os
import requests
import pandas as pd
from prophet import Prophet
import numpy as np  
from flask_cors import CORS
from datetime import datetime

app = Flask(__name__)
CORS(app) 
#COMENTARIO
# ========= Configuración por variables de entorno =========
# Ejemplo (en cPanel -> Setup Python App -> Environment Variables):

# AUTH_URL=https://gestionapr.cl/public/Auth/create
# DATA_URL_HIST=https://gestionapr.cl/public/AquiaIA/consulta_historico_consumo

# AUTH_USER=puntoblue
# AUTH_PASS=pb380380$#

# AUTH_URL      = os.getenv("AUTH_URL", "http://127.0.0.1/public_html/public/Auth/create")
# DATA_URL_HIST = os.getenv("DATA_URL_HIST", "http://127.0.0.1/public_html/public/AquiaIA/consulta_historico_consumo")

AUTH_URL      = os.getenv("AUTH_URL", "https://gestionapr.cl/public/Auth/create")
DATA_URL_HIST = os.getenv("DATA_URL_HIST", "https://gestionapr.cl/public/AquiaIA/consulta_historico_consumo")

AUTH_USER     = os.getenv("AUTH_USER", "aquaia")
AUTH_PASS     = os.getenv("AUTH_PASS", "aquaia1234")

TIMEOUT = 25  # segundos

# ========= Helpers de red =========

def get_token():
    """Obtiene token desde Auth/create con usuario/clave."""
    try:
        resp = requests.post(
            AUTH_URL,
            data={"usuario": AUTH_USER, "clave": AUTH_PASS},
            timeout=TIMEOUT
        )
        resp.raise_for_status()
        j = resp.json()
        token = j.get("token")
        if not token:
            raise ValueError("Auth/create no devolvió 'token'")
        return token
    except Exception as e:
        raise RuntimeError(f"No se pudo obtener token: {e}")

def call_php_post(url, payload, token):
    """POST a API PHP con Authorization: <token> y FORM payload."""
    headers = {
        "Authorization": token,                 # si usas 'Bearer ' ajusta aquí
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }
    # OJO: usa data= (NO json=)
    resp = requests.post(url, data=payload, headers=headers, timeout=TIMEOUT)
    return resp

    """GET a API PHP con Authorization: <token> y querystring."""
    headers = {"Authorization": token}
    resp = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    return resp

def to_dataframe_from_php(resp):
    """Convierte respuesta PHP (puede ser [..] o {data:[..]}) a DataFrame."""
    payload = resp.json()
    data = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    df = pd.DataFrame(data)
    return df

def score_morosidad(df_socio):
    df_socio = df_socio.sort_values("ds")

    pagos = df_socio["total"].fillna(0)
    deuda = df_socio.loc[df_socio["estado_up"] == "PENDIENTE", "total"].sum()

    # % meses impagos
    meses_totales = len(df_socio)
    meses_impagos = (df_socio["estado_up"] == "PENDIENTE").sum()
    ratio_impago = meses_impagos / meses_totales if meses_totales else 0

    # tendencia pagos
    tendencia = pagos.diff().mean()

    score = (
        0.5 * ratio_impago +
        0.3 * (1 if tendencia < 0 else 0) +
        0.2 * min(deuda / (pagos.sum() + 1), 1)
    )

    return round(float(score), 2)


def consumo_anomalo(df_socio):
    c = df_socio["y"]
    if len(c) < 4:
        return False
    z = (c.iloc[-1] - c.mean()) / (c.std() + 1e-6)
    return abs(z) > 2.5

def consumo_anomalo_detallado(g, ventana=6, umbral_pct=40, min_eventos=2):
    g = g.sort_values("ds")

    # necesitamos: 6 meses históricos + 1 mes actual
    if len(g) < ventana + 1:
        return None

    # separar histórico y mes actual
    historico = g.iloc[-(ventana + 1):-1].copy()  # SOLO meses cerrados
    actual = g.iloc[-1]

    # excluir series sin consumo real
    if historico["y"].sum() == 0:
        return None

    promedio = historico["y"].mean()
    if promedio <= 0:
        return None

    # variación histórica (para persistencia)
    historico["var_pct"] = ((historico["y"] - promedio) / promedio) * 100
    eventos = historico[historico["var_pct"].abs() >= umbral_pct]

    # variación del mes actual (evaluación)
    var_pct_actual = ((actual["y"] - promedio) / promedio) * 100

    # el mes actual debe ser anómalo
    if abs(var_pct_actual) < umbral_pct:
        return None

    # persistencia: históricos + mes actual
    if len(eventos) + 1 < min_eventos:
        return None

    nivel = "alto" if abs(var_pct_actual) >= 80 else "medio"

    limite_inf = promedio * (1 - umbral_pct / 100)
    limite_sup = promedio * (1 + umbral_pct / 100)

    # HISTORIAL: SOLO meses históricos (sin mes actual)
    historial = [
        {
            "mes": row["ds"].strftime("%Y-%m"),
            "consumo": float(row["y"])
        }
        for _, row in historico.iterrows()
    ]

    return {
        # === métricas clave ===
        "consumo_actual_m3": float(round(actual["y"], 2)),
        "consumo_promedio_m3": float(round(promedio, 2)),
        "consumo_min_m3": float(round(historico["y"].min(), 2)),
        "consumo_max_m3": float(round(historico["y"].max(), 2)),
        "variacion_pct": float(round(var_pct_actual, 1)),

        # === contexto temporal ===
        "mes_actual": actual["ds"].strftime("%Y-%m"),
        "periodo_analizado": f"{ventana} meses cerrados",

        # === comportamiento ===
        "eventos_detectados": int(len(eventos) + 1),
        "rango_esperado": {
            "inferior": float(round(limite_inf, 2)),
            "superior": float(round(limite_sup, 2))
        },

        # === clasificación ===
        "criterio": f"{min_eventos}+ meses fuera de ±{umbral_pct}%",
        "nivel": nivel,
        "motivo": (
            "Aumento persistente de consumo"
            if var_pct_actual > 0
            else "Disminución persistente de consumo"
        ),
        "recomendacion": (
            "Verificar posible fuga, desuso del inmueble o revisión del medidor"
            if var_pct_actual < 0
            else "Evaluar aumento de consumo, posibles fugas internas o cambios de uso"
        ),
        "historial": historial
    }



# ========= Endpoints =========

@app.route("/", methods=["GET"])
def health():
    return "✅ AquaIA API OK"

# --------- (1) Predicción por APR (POST) -----------
# Body JSON:
# {
#   "id_apr": 7,                   // requerido
#   "id_socio": 1841,              // opcional
#   "from": "2021-01-01",          // opcional
#   "to":   "2025-08-01",          // opcional
#   "periods": 6                   // opcional (meses a proyectar)
# }
@app.route("/predicciones/consumo", methods=["POST"])
def prediccion_consumo_por_apr():
    body = request.get_json(silent=True) or {}
    print("body:", body)
    
    id_apr   = body.get("id_apr")
    id_socio = body.get("id_socio")
    date_from = body.get("from")
    date_to   = body.get("to")
    periods   = int(body.get("periods", 8))
    start_from = body.get("start_from")  # opcional: "now" o "YYYY-MM-DD"
    

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # 1) token
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # 2) POST a tu PHP consulta_historico_consumo
    php_payload = {"id_apr": id_apr}
    if id_socio is not None: php_payload["id_socio"] = id_socio
    if date_from: php_payload["from"] = date_from
    if date_to:   php_payload["to"]   = date_to
    
    # return jsonify(php_payload), 502

    try:
        resp = call_php_post(DATA_URL_HIST, php_payload, token)
       
        # return resp
    except requests.RequestException as e:
        return jsonify({"error": "No se pudo conectar a API PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({"error": "API PHP respondió con error", "status": resp.status_code, "body": resp.text[:500]}), 502

    # 3) DataFrame
    try:
        df = to_dataframe_from_php(resp)
    except Exception as e:
        return jsonify({"error": "Respuesta PHP inválida", "detail": str(e)}), 502

    if df.empty:
        return jsonify({"error": "No hay datos para entrenar"}), 400

    apr_nombre = None
    if "apr_nombre" in df.columns:
        # primer no-nulo, o la moda si prefieres asegurar consistencia
        non_null = df["apr_nombre"].dropna()
        if not non_null.empty:
            apr_nombre = non_null.mode().iloc[0]  # usa el valor más frecuente

    if "estado" in df.columns:
            df = df.loc[df["estado"].str.upper() != "ELIMINADO"]

    # 4) Normalizar tipos esperados por Prophet: ds (fecha mensual), y (numérico)
    if "ds" not in df or "y" not in df:
        return jsonify({"error": "Faltan columnas requeridas (ds, y) en la respuesta de PHP"}), 500

    # Asegurar tipos
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"]  = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["ds", "y"])

    # Si pediste por socio, trabajar directo con esa serie;
    # si no, agregamos global por APR (sum por fecha)
    if id_socio is None:
        df = df.groupby("ds", as_index=False)["y"].sum()


    if len(df) < 6:
        return jsonify({"error": "Datos insuficientes para entrenar (mínimo 6 puntos mensuales)"}), 400

       # 5) Prophet (no-negativos con growth logístico + cap dinámico)
    try:
        # Ordenar por fecha
        df = df.sort_values("ds").reset_index(drop=True)

        # cap dinámico: 30% sobre el máx histórico (ajusta si quieres)
        cap = float(df["y"].max()) * 1.2
        # Si hay ceros y usaremos estacionalidad multiplicativa,
        # agrega una epsilon mínima para evitar problemas numéricos
        eps = 1e-6
        y_is_all_zero = (df["y"].max() <= 0)
        if y_is_all_zero:
            # evita entrenar con todo 0 (no tiene sentido para multiplicativa)
            return jsonify({"error": "Todos los valores históricos son 0; no es posible entrenar."}), 400

        df["cap"] = cap
        df["floor"] = 0.0
        # Sugerencia: si tienes muchos ceros, puedes elevarlos un poco:
        df["y"] = np.where(df["y"] < eps, eps, df["y"])

        model = Prophet(
            growth="logistic",
            yearly_seasonality=True,
            seasonality_mode="multiplicative",   # estacionalidad proporcional al nivel
            # Algunos knobs que ayudan a suavizar/ajustar:
            changepoint_prior_scale=0.5,         # menos/más flex en tendencia
            seasonality_prior_scale=10.0,
            interval_width=0.20         # ajusta si sobre/infra-ajusta
        )
        model.fit(df[["ds", "y", "cap", "floor"]])

        # Futuro a INICIO de mes (más prolijo para series mensuales)
        future = model.make_future_dataframe(periods=periods, freq="MS")
        future["cap"] = cap
        future["floor"] = 0.0
        fc = model.predict(future)
    except Exception as e:
        return jsonify({"error": "Falla al entrenar/predict con Prophet", "detail": str(e)}), 500

    # === Determinar desde dónde cortar el forecast ===
    start_from = body.get("start_from")       # "now" | "YYYY-MM-DD" | None
    include_fitted = bool(body.get("include_fitted", False))  # <- NUEVO

    # 1) Normalizar start_pref
    if start_from:
        if start_from == "now":
            today = pd.Timestamp.today()
            start_pref = pd.Timestamp(today.year, today.month, 1)
        else:
            try:
                parsed = pd.to_datetime(start_from)
                start_pref = pd.Timestamp(parsed.year, parsed.month, 1)
            except Exception:
                today = pd.Timestamp.today()
                start_pref = pd.Timestamp(today.year, today.month, 1)
    else:
        # si no viene, por defecto arranca en el mes siguiente al histórico
        start_pref = df["ds"].max() + pd.offsets.MonthBegin(1)

    # 2) Calcular el primer mes realmente "futuro" según el histórico
    first_after_hist = df["ds"].max() + pd.offsets.MonthBegin(1)

    # 3) Elegir la fecha de corte efectiva:
    #    - si include_fitted=True -> usa start_pref tal cual (permite meses dentro del histórico)
    #    - si include_fitted=False -> no permitir antes de first_after_hist (solo futuro)
    start_cut = start_pref if include_fitted else max(start_pref, first_after_hist)

    # 4) Asegurar tipo fecha y cortar
    fc["ds"] = pd.to_datetime(fc["ds"], errors="coerce")
    fc_slice = fc.loc[fc["ds"] >= start_cut].head(periods)

    if fc_slice.empty:
        last_fc = fc["ds"].max()
        first_fc = fc["ds"].min()
        return jsonify({
            "error": f"No hay proyecciones desde {start_cut.strftime('%Y-%m-%d')}.",
            "hint": {
                "start_from_solicitado": start_from,
                "include_fitted": include_fitted,
                "primer_mes_en_fc": first_fc.strftime("%Y-%m-%d") if pd.notna(first_fc) else None,
                "ultimo_mes_en_fc": last_fc.strftime("%Y-%m-%d") if pd.notna(last_fc) else None
            }
        }), 400

    out = fc_slice[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
    out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")

    return jsonify({
        "meta": {
            "id_apr": id_apr,
            "apr_nombre": apr_nombre,  
            "id_socio": id_socio,
            "periods": periods,
            "growth": "logistic",
            "floor": 0,
            "cap": cap,
            "seasonality_mode": "multiplicative",
            "clipped_nonnegative": True,
            "start_from_requested": start_from,
            "include_fitted": include_fitted,
            "start_from_effective": start_cut.strftime("%Y-%m-%d")
        },
        "prediccion": out.to_dict(orient="records")
    })

@app.route("/predicciones/ganancias", methods=["POST"])
def prediccion_ganancias():
    body = request.get_json(silent=True) or {}
    print("body:", body)

    id_apr      = body.get("id_apr")
    id_socio    = body.get("id_socio")
    date_from   = body.get("from")
    date_to     = body.get("to")
    periods     = int(body.get("periods", 8))
    start_from  = body.get("start_from")               # "now" | "YYYY-MM-DD" | None
    include_fit = bool(body.get("include_fitted", False))

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # 1) token
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # 2) POST a tu PHP (mismo endpoint que consumo histórico)
    php_payload = {"id_apr": id_apr}
    if id_socio is not None: php_payload["id_socio"] = id_socio
    if date_from: php_payload["from"] = date_from
    if date_to:   php_payload["to"]   = date_to

    try:
        resp = call_php_post(DATA_URL_HIST, php_payload, token)
    except requests.RequestException as e:
        return jsonify({"error": "No se pudo conectar a API PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({"error": "API PHP respondió con error", "status": resp.status_code, "body": resp.text[:500]}), 502

    # 3) DataFrame
    try:
        df = to_dataframe_from_php(resp)
    except Exception as e:
        return jsonify({"error": "Respuesta PHP inválida", "detail": str(e)}), 502

    if df.empty:
        return jsonify({"error": "No hay datos para entrenar"}), 400

    # --- Capturar nombre APR (si viene) ---
    apr_nombre = None
    if "apr_nombre" in df.columns:
        non_null = df["apr_nombre"].dropna()
        if not non_null.empty:
            apr_nombre = non_null.mode().iloc[0]

    # 4) Normalizar columnas
    if "ds" not in df or "total" not in df:
        return jsonify({"error": "Faltan columnas requeridas en respuesta PHP (ds, total)"}), 500

    # Si el PHP no filtró por socio y lo enviaste, filtramos aquí por seguridad
    if id_socio is not None and "id_socio" in df.columns:
        try:
            df["id_socio"] = pd.to_numeric(df["id_socio"], errors="coerce")
            df = df.loc[df["id_socio"] == int(id_socio)]
        except Exception:
            pass

    # Tipos
    df["ds"]     = pd.to_datetime(df["ds"], errors="coerce")
    df["total"]  = pd.to_numeric(df["total"], errors="coerce")  # pesos
    df = df.dropna(subset=["ds", "total"])

    # (Opcional) si hay columna "estado" y quieres excluir eliminados:
    if "estado" in df.columns:
        df = df.loc[df["estado"].str.upper() != "ELIMINADO"]
        df = df.loc[df["estado"].str.upper() != "PENDIENTE"]

    # Agregación por mes si NO hay socio (ganancia total APR)
    if id_socio is None:
        df = df.groupby("ds", as_index=False)["total"].sum()

    df = df.rename(columns={"y": "metros"})
    # Prophet espera y
    df = df.rename(columns={"total": "y"})

    if len(df) < 6:
        return jsonify({"error": "Datos insuficientes para entrenar (mínimo 6 puntos mensuales)"}), 400

    # 5) Prophet (no-negativos con growth logístico + cap dinámico)
    try:
        df = df.sort_values("ds").reset_index(drop=True)

        # cap: 20% sobre el máximo histórico de $ (ajusta si quieres)
        cap_factor = 1.20
        cap = float(df["y"].max()) * cap_factor

        eps = 1e-6
        if df["y"].max() <= 0:
            return jsonify({"error": "Todos los valores históricos de $ son 0; no es posible entrenar."}), 400

        df["y"] = np.where(df["y"] < eps, eps, df["y"])
        df["cap"] = cap
        df["floor"] = 0.0

        print(df)
        model = Prophet(
            growth="logistic",
            yearly_seasonality=True,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.5,
            seasonality_prior_scale=10.0,
            interval_width=0.95       # banda de confianza 95%
        )
        model.fit(df[["ds", "y", "cap", "floor"]])

        future = model.make_future_dataframe(periods=periods, freq="MS")  # inicio de mes
        future["cap"] = cap
        future["floor"] = 0.0
        fc = model.predict(future)
    except Exception as e:
        return jsonify({"error": "Falla al entrenar/predict con Prophet", "detail": str(e)}), 500

    # 6) Corte según start_from / include_fitted
    if start_from:
        if start_from == "now":
            today = pd.Timestamp.today()
            start_pref = pd.Timestamp(today.year, today.month, 1)
        else:
            try:
                parsed = pd.to_datetime(start_from)
                start_pref = pd.Timestamp(parsed.year, parsed.month, 1)
            except Exception:
                today = pd.Timestamp.today()
                start_pref = pd.Timestamp(today.year, today.month, 1)
    else:
        start_pref = df["ds"].max() + pd.offsets.MonthBegin(1)

    first_after_hist = df["ds"].max() + pd.offsets.MonthBegin(1)
    start_cut = start_pref if include_fit else max(start_pref, first_after_hist)

    fc["ds"] = pd.to_datetime(fc["ds"], errors="coerce")
    fc_slice = fc.loc[fc["ds"] >= start_cut].head(periods)

    if fc_slice.empty:
        last_fc = fc["ds"].max()
        first_fc = fc["ds"].min()
        return jsonify({
            "error": f"No hay proyecciones desde {start_cut.strftime('%Y-%m-%d')}.",
            "hint": {
                "start_from_solicitado": start_from,
                "include_fitted": include_fit,
                "primer_mes_en_fc": first_fc.strftime("%Y-%m-%d") if pd.notna(first_fc) else None,
                "ultimo_mes_en_fc": last_fc.strftime("%Y-%m-%d") if pd.notna(last_fc) else None
            }
        }), 400

    out = fc_slice[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
    out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")

    return jsonify({
        "meta": {
            "id_apr": id_apr,
            "apr_nombre": apr_nombre,
            "id_socio": id_socio,
            "periods": periods,
            "growth": "logistic",
            "floor": 0,
            "cap": cap,
            "cap_factor": cap_factor,
            "seasonality_mode": "multiplicative",
            "interval_width": 0.95,
            "clipped_nonnegative": True,
            "start_from_requested": start_from,
            "include_fitted": include_fit,
            "start_from_effective": start_cut.strftime("%Y-%m-%d"),
            "units": "CLP"
        },
        "prediccion": out.to_dict(orient="records")
    })

@app.route("/estadisticas", methods=["POST"])
def estadisticas_apr():
    """
    Estadísticas a partir del endpoint PHP:
      Base (solo PAGADO):
        - resumen_mensual (sum total, sum y, socios activos)
        - ticket_promedio_mensual
        - variacion (MoM / YoY) sobre total/consumo/ticket
        - distribucion_tarifa
        - estacionalidad
      Morosidad (PENDIENTE):
        - morosidad_mensual (pendiente por mes, morosos únicos)
        - pagado_vs_pendiente_mensual (apilado)
        - kpis_morosidad (totales periodo, tasa)
        - top_deudores
    """
    body = request.get_json(silent=True) or {}
    id_apr   = body.get("id_apr")
    id_socio = body.get("id_socio")
    date_from = body.get("from")
    date_to   = body.get("to")

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # 1) token
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # 2) Traer datos desde PHP
    php_payload = {"id_apr": id_apr}
    if id_socio is not None: php_payload["id_socio"] = id_socio
    if date_from: php_payload["from"] = date_from
    if date_to:   php_payload["to"]   = date_to

    try:
        resp = call_php_post(DATA_URL_HIST, php_payload, token)
    except requests.RequestException as e:
        return jsonify({"error": "No se pudo conectar a API PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({
            "error": "API PHP respondió con error",
            "status": resp.status_code,
            "body": resp.text[:500]
        }), 502

    # 3) a DataFrame
    try:
        df = to_dataframe_from_php(resp)
        # print(df)
    except Exception as e:
        return jsonify({"error": "Respuesta PHP inválida", "detail": str(e)}), 502

    if df.empty:
        return jsonify({"error": "No hay datos"}), 400

    # 4) Capturar nombre APR si viene
    apr_nombre = None
    if "apr_nombre" in df.columns:
        nn = df["apr_nombre"].dropna()
        if not nn.empty:
            apr_nombre = nn.mode().iloc[0]

    # 5) Normalizar tipos base
    req_cols = {"ds", "y", "total"}
    if not req_cols.issubset(set(df.columns)):
        return jsonify({"error": "Faltan columnas requeridas (ds, y, total)"}), 500

    df["ds"]    = pd.to_datetime(df["ds"], errors="coerce")
    df["y"]     = pd.to_numeric(df["y"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce")

    # limpiar estados eliminados, normalizar 'estado'
    if "estado" in df.columns:
        df["estado_up"] = df["estado"].astype(str).str.upper().str.strip()
        df = df.loc[df["estado_up"] != "ELIMINADO"]
    else:
        df["estado_up"] = "PAGADO"  # si no viene, asumimos pagado (defensivo)

    # Filtrado defensivo por socio
    if id_socio is not None and "id_socio" in df.columns:
        df["id_socio"] = pd.to_numeric(df["id_socio"], errors="coerce")
        df = df.loc[df["id_socio"] == int(id_socio)]

    df = df.dropna(subset=["ds", "y", "total"]).sort_values("ds").reset_index(drop=True)
    if df.empty:
        return jsonify({"error": "No hay datos válidos tras normalizar"}), 400

    # === Split por estado
    df_paid = df.loc[df["estado_up"] == "PAGADO"].copy()
    df_pend = df.loc[df["estado_up"] == "PENDIENTE"].copy()

    # --------- BASE (solo PAGADO) ---------
    # Socios activos por mes en pagado
    mensual = df_paid.groupby("ds", as_index=False).agg(
        total_mensual=("total", "sum"),
        consumo_mensual=("y", "sum"),
        socios_activos=("id_socio", lambda s: s.nunique() if s is not None else 0)
    )

    # Ticket promedio mensual
    mensual["ticket_promedio"] = mensual.apply(
        lambda r: (r["total_mensual"] / r["socios_activos"]) if r["socios_activos"] not in [0, None] else None,
        axis=1
    )

    # Top socios (pagado)
    top_socios = []
    if "id_socio" in df_paid.columns and "nombre" in df_paid.columns:
        agg_socios = df_paid.groupby(["id_socio", "nombre"], as_index=False).agg(
            total_sum=("total", "sum"),
            consumo_sum=("y", "sum")
        ).sort_values(["total_sum", "consumo_sum"], ascending=[False, False])
        top_socios = agg_socios.head(5).to_dict(orient="records")

    # Distribución por tarifa (pagado)
    dist_tarifa = []
    if "tarifa" in df_paid.columns:
        grp = df_paid.groupby("tarifa", as_index=False).agg(
            total_sum=("total", "sum"),
            consumo_sum=("y", "sum"),
            socios_unicos=("id_socio", lambda s: s.nunique() if s is not None else 0)
        ).sort_values("total_sum", ascending=False)
        total_global = grp["total_sum"].sum() or 0
        if total_global > 0:
            grp["participacion"] = grp["total_sum"] / total_global
        dist_tarifa = grp.to_dict(orient="records")

    # Variaciones (MoM/YoY) sobre pagado
    variacion = {}
    if len(mensual) >= 2:
        m = mensual.set_index("ds").sort_index()
        ultimo = m.iloc[-1]; penultimo = m.iloc[-2]
        def pct(a, b): 
            return (a - b) / b if pd.notna(a) and pd.notna(b) and b not in [0, None] else None
        variacion["MoM_total"]   = pct(ultimo["total_mensual"],   penultimo["total_mensual"])
        variacion["MoM_consumo"] = pct(ultimo["consumo_mensual"], penultimo["consumo_mensual"])
        variacion["MoM_ticket"]  = pct(ultimo["ticket_promedio"], penultimo["ticket_promedio"])

    try:
        mens = mensual.copy()
        mens["year"] = mens["ds"].dt.year
        mens["month"] = mens["ds"].dt.month
        last_row = mens.iloc[-1]
        prev = mens[(mens["year"] == last_row["year"] - 1) & (mens["month"] == last_row["month"])]
        if not prev.empty:
            def pct2(a, b): 
                return (a - b) / b if pd.notna(a) and pd.notna(b) and b not in [0, None] else None
            variacion["YoY_total"]   = pct2(last_row["total_mensual"],   prev.iloc[0]["total_mensual"])
            variacion["YoY_consumo"] = pct2(last_row["consumo_mensual"], prev.iloc[0]["consumo_mensual"])
            variacion["YoY_ticket"]  = pct2(last_row["ticket_promedio"], prev.iloc[0]["ticket_promedio"])
    except Exception:
        pass

    # Estacionalidad (promedios sobre pagado)
    estacionalidad = []
    try:
        tmp = df_paid.copy()
        tmp["mes_calendario"] = tmp["ds"].dt.month
        est = tmp.groupby("mes_calendario", as_index=False).agg(
            total_prom=("total", "mean"),
            consumo_prom=("y", "mean")
        ).sort_values("mes_calendario")
        estacionalidad = est.to_dict(orient="records")
    except Exception:
        pass

    # Serialización del mensual (pagado)
    mensual_out = mensual.copy()
    mensual_out["ds"] = mensual_out["ds"].dt.strftime("%Y-%m-%d")

    # --------- MOROSIDAD (PENDIENTE) ---------
    morosidad_mensual = []
    pagado_vs_pendiente_mensual = []
    kpis_morosidad = {
        "total_pagado_periodo": 0.0,
        "total_pendiente_periodo": 0.0,
        "tasa_morosidad_periodo": None,
        "morosos_unicos_ultimo_mes": None
    }
    top_deudores = []

    if not df_pend.empty:
        pend_m = df_pend.groupby("ds", as_index=False).agg(
            pendiente_mensual=("total", "sum"),
            morosos_unicos=("id_socio", lambda s: s.nunique() if s is not None else 0)
        ).sort_values("ds")
        morosidad_mensual = pend_m.assign(
            ds=pend_m["ds"].dt.strftime("%Y-%m-%d")
        ).to_dict(orient="records")

        # Pagado vs pendiente por mes (para apilar)
        paid_m = df_paid.groupby("ds", as_index=False).agg(pagado_mensual=("total", "sum"))
        mix = pd.merge(paid_m, pend_m, on="ds", how="outer").fillna(0.0).sort_values("ds")
        pagado_vs_pendiente_mensual = mix.assign(
            ds=mix["ds"].dt.strftime("%Y-%m-%d")
        ).to_dict(orient="records")

        # KPIs periodo
        total_pagado = df_paid["total"].sum() if not df_paid.empty else 0.0
        total_pend   = df_pend["total"].sum()
        tasa = (total_pend / (total_pend + total_pagado)) if (total_pend + total_pagado) > 0 else None

        # Morosos únicos del último mes disponible (en pendiente)
        last_ds_pend = df_pend["ds"].max()
        morosos_ult = None
        if pd.notna(last_ds_pend):
            morosos_ult = df_pend.loc[df_pend["ds"] == last_ds_pend, "id_socio"].nunique()

        kpis_morosidad = {
            "total_pagado_periodo": float(total_pagado),
            "total_pendiente_periodo": float(total_pend),
            "tasa_morosidad_periodo": float(tasa) if tasa is not None else None,
            "morosos_unicos_ultimo_mes": int(morosos_ult) if morosos_ult is not None else None,
            "ultimo_mes_morosidad": last_ds_pend.strftime("%Y-%m-%d") if pd.notna(last_ds_pend) else None
        }
        # Top deudores
        if "id_socio" in df_pend.columns and "nombre" in df_pend.columns:
            td = df_pend.copy()
            # Normaliza a mes (YYYY-MM)
            td["mes"] = td["ds"].dt.to_period("M")
            td_agg = td.groupby(["id_socio", "nombre"], as_index=False).agg(
                pendiente_sum=("total", "sum"),
                consumo_sum=("y", "sum"),
                meses_morosidad=("mes", "nunique")   # <-- NUEVO
            ).sort_values(["pendiente_sum", "meses_morosidad"], ascending=[False, False])
            top_deudores = td_agg.head(10).to_dict(orient="records")
            
    return jsonify({
        "meta": {
            "id_apr": id_apr,
            "apr_nombre": apr_nombre,
            "id_socio": id_socio,
            "from": date_from,
            "to": date_to
        },
        # Base (PAGADO)
        "resumen_mensual": mensual_out.to_dict(orient="records"),
        "ticket_promedio_mensual": [
            {"ds": r["ds"], "ticket_promedio": r["ticket_promedio"]} 
            for r in mensual_out.to_dict(orient="records")
        ],
        "top_socios": top_socios,
        "distribucion_tarifa": dist_tarifa,
        "variacion": variacion,
        "estacionalidad": estacionalidad,

        # Morosidad (PENDIENTE)
        "morosidad_mensual": morosidad_mensual,                     # [{ds, pendiente_mensual, morosos_unicos}]
        "pagado_vs_pendiente_mensual": pagado_vs_pendiente_mensual, # [{ds, pagado_mensual, pendiente_mensual, morosos_unicos}]
        "kpis_morosidad": kpis_morosidad,                           # totales en el periodo + tasa
        "top_deudores": top_deudores                                # top 10 por deuda
    })

@app.route("/predicciones/morosidad_total", methods=["POST"])
def prediccion_morosidad_total():
    """
    Predice la deuda PENDIENTE total mensual (CLP) usando el mismo endpoint PHP.
    Parámetros JSON:
      - id_apr (req)
      - id_socio (opt)
      - from, to (opt)
      - periods (opt, default 8)
      - start_from: "now" | "YYYY-MM-DD" | None (por defecto: mes siguiente al último histórico)
      - include_fitted: bool (si True, permite iniciar dentro del histórico)
    """
    body = request.get_json(silent=True) or {}

    id_apr       = body.get("id_apr")
    id_socio     = body.get("id_socio")
    date_from    = body.get("from")
    date_to      = body.get("to")
    periods      = int(body.get("periods", 8))
    start_from   = body.get("start_from")               # "now" | "YYYY-MM-DD" | None
    include_fit  = bool(body.get("include_fitted", False))

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # 1) token
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # 2) traer datos desde PHP
    php_payload = {"id_apr": id_apr}
    if id_socio is not None: php_payload["id_socio"] = id_socio
    if date_from: php_payload["from"] = date_from
    if date_to:   php_payload["to"]   = date_to

    try:
        resp = call_php_post(DATA_URL_HIST, php_payload, token)
    except requests.RequestException as e:
        return jsonify({"error": "No se pudo conectar a API PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({
            "error": "API PHP respondió con error",
            "status": resp.status_code,
            "body": resp.text[:500]
        }), 502

    # 3) DataFrame
    try:
        df = to_dataframe_from_php(resp)
    except Exception as e:
        return jsonify({"error": "Respuesta PHP inválida", "detail": str(e)}), 502

    if df.empty:
        return jsonify({"error": "No hay datos"}), 400

    # 4) nombre APR si viene
    apr_nombre = None
    if "apr_nombre" in df.columns:
        nn = df["apr_nombre"].dropna()
        if not nn.empty:
            apr_nombre = nn.mode().iloc[0]

    # 5) normalizar tipos base
    # Requerimos: ds (fecha), total (CLP), estado
    for col in ("ds", "total", "estado"):
        if col not in df.columns:
            return jsonify({"error": f"Falta columna requerida '{col}' en respuesta PHP"}), 500

    # Filtrado defensivo por socio si corresponde
    if id_socio is not None and "id_socio" in df.columns:
        try:
            df["id_socio"] = pd.to_numeric(df["id_socio"], errors="coerce")
            df = df.loc[df["id_socio"] == int(id_socio)]
        except Exception:
            pass

    # Tipos y limpieza
    df["ds"]     = pd.to_datetime(df["ds"], errors="coerce")
    df["total"]  = pd.to_numeric(df["total"], errors="coerce")
    df["estado"] = df["estado"].astype(str).str.upper()

    # QUEDARNOS SOLO CON PENDIENTE
    df = df.loc[df["estado"] == "PENDIENTE"]

    # Eliminar filas inválidas
    df = df.dropna(subset=["ds", "total"]).sort_values("ds").reset_index(drop=True)

    if df.empty:
        return jsonify({"error": "No hay registros con estado PENDIENTE en el periodo/criterios seleccionados"}), 400

    # Agregar por mes (CLP pendiente total mensual)
    df = df.groupby("ds", as_index=False)["total"].sum().rename(columns={"total": "y"})

    if len(df) < 6:
        return jsonify({"error": "Datos insuficientes para entrenar (mínimo 6 meses con PENDIENTE)"}), 400

    # 6) Prophet con growth logístico (no negativos) + cap dinámico
    try:
        df = df.sort_values("ds").reset_index(drop=True)

        # cap = 20% sobre el máximo histórico (ajustable)
        cap_factor = 1.20
        y_max = float(pd.to_numeric(df["y"], errors="coerce").max())
        if not np.isfinite(y_max) or y_max <= 0:
            return jsonify({"error": "Todos los valores PENDIENTE son 0 o no válidos; no se puede entrenar."}), 400

        cap = y_max * cap_factor

        eps = 1e-6
        df["y"] = np.where(df["y"] < eps, eps, df["y"])
        df["cap"] = cap
        df["floor"] = 0.0

        model = Prophet(
            growth="logistic",
            yearly_seasonality=True,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.5,
            seasonality_prior_scale=10.0,
            interval_width=0.90
        )
        model.fit(df[["ds", "y", "cap", "floor"]])

        future = model.make_future_dataframe(periods=periods, freq="MS")  # inicio de mes
        future["cap"] = cap
        future["floor"] = 0.0
        fc = model.predict(future)
    except Exception as e:
        return jsonify({"error": "Falla al entrenar/predict con Prophet", "detail": str(e)}), 500

    # 7) corte según start_from / include_fitted
    if start_from:
        if start_from == "now":
            today = pd.Timestamp.today()
            start_pref = pd.Timestamp(today.year, today.month, 1)
        else:
            try:
                parsed = pd.to_datetime(start_from)
                start_pref = pd.Timestamp(parsed.year, parsed.month, 1)
            except Exception:
                today = pd.Timestamp.today()
                start_pref = pd.Timestamp(today.year, today.month, 1)
    else:
        start_pref = df["ds"].max() + pd.offsets.MonthBegin(1)

    first_after_hist = df["ds"].max() + pd.offsets.MonthBegin(1)
    start_cut = start_pref if include_fit else max(start_pref, first_after_hist)

    fc["ds"] = pd.to_datetime(fc["ds"], errors="coerce")
    fc_slice = fc.loc[fc["ds"] >= start_cut].head(periods)

    if fc_slice.empty:
        return jsonify({
            "error": f"No hay proyecciones desde {start_cut.strftime('%Y-%m-%d')}."
        }), 400

    out = fc_slice[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
    out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")

    return jsonify({
        "meta": {
            "id_apr": id_apr,
            "apr_nombre": apr_nombre,
            "id_socio": id_socio,
            "from": date_from,
            "to": date_to,
            "periods": periods,
            "growth": "logistic",
            "seasonality_mode": "multiplicative",
            "floor": 0,
            "cap": cap,
            "cap_factor": cap_factor,
            "interval_width": 0.90,
            "clipped_nonnegative": True,
            "start_from_requested": start_from,
            "include_fitted": include_fit,
            "start_from_effective": start_cut.strftime("%Y-%m-%d"),
            "units": "CLP",
            "base_estado": "PENDIENTE"
        },
        "prediccion": out.to_dict(orient="records")
    })

@app.route("/predicciones/pagos", methods=["POST"])
def prediccion_pagos():
    """
    Predice la cantidad de pagos por mes (conteo) a partir del histórico.
    Usa el mismo endpoint PHP de histórico y filtra ESTADO='PAGADO'.
    Soporta:
      - id_apr (obligatorio), id_socio (opcional)
      - from / to (opcional)
      - periods = meses a proyectar (default 8)
      - start_from = "now" | "YYYY-MM-DD" | None
      - include_fitted = True/False (si True permite devolver meses dentro del histórico)
    """
    body = request.get_json(silent=True) or {}

    id_apr       = body.get("id_apr")
    id_socio     = body.get("id_socio")
    date_from    = body.get("from")
    date_to      = body.get("to")
    periods      = int(body.get("periods", 8))
    start_from   = body.get("start_from")                # "now" | "YYYY-MM-DD" | None
    include_fit  = bool(body.get("include_fitted", False))

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # 1) token
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # 2) Traer datos desde PHP (mismo endpoint histórico)
    php_payload = {"id_apr": id_apr}
    if id_socio is not None:
        php_payload["id_socio"] = id_socio
    if date_from:
        php_payload["from"] = date_from
    if date_to:
        php_payload["to"] = date_to

    try:
        resp = call_php_post(DATA_URL_HIST, php_payload, token)
    except requests.RequestException as e:
        return jsonify({"error": "No se pudo conectar a API PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({
            "error": "API PHP respondió con error",
            "status": resp.status_code,
            "body": resp.text[:500]
        }), 502

    # 3) a DataFrame
    try:
        df = to_dataframe_from_php(resp)
    except Exception as e:
        return jsonify({"error": "Respuesta PHP inválida", "detail": str(e)}), 502

    if df.empty:
        return jsonify({"error": "No hay datos"}), 400

    # 4) Capturar nombre del APR si viene
    apr_nombre = None
    if "apr_nombre" in df.columns:
        nn = df["apr_nombre"].dropna()
        if not nn.empty:
            apr_nombre = nn.mode().iloc[0]

    # 5) Campos mínimos: ds (fecha). Vamos a contar pagos (estado='PAGADO')
    if "ds" not in df.columns:
        return jsonify({"error": "Falta columna requerida 'ds' en la respuesta de PHP"}), 500

    # Normalizar fecha
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df = df.dropna(subset=["ds"])

    # Filtrado defensivo por socio si vino todo el universo
    if id_socio is not None and "id_socio" in df.columns:
        df["id_socio"] = pd.to_numeric(df["id_socio"], errors="coerce")
        df = df.loc[df["id_socio"] == int(id_socio)]

    # Excluir eliminados si aplica
    if "estado" in df.columns:
        df["estado"] = df["estado"].astype(str).str.upper()
        df = df.loc[df["estado"] != "ELIMINADO"]
        # Quedarnos solo con pagos efectivos
        df_pagado = df.loc[df["estado"] == "PAGADO"].copy()
    else:
        # Si no llega columna estado, asumimos que todo es pagado
        df_pagado = df.copy()

    if df_pagado.empty:
        return jsonify({"error": "No hay registros con estado PAGADO en el rango/params dados"}), 400

    # 6) Construir serie MENSUAL de conteos (número de pagos por mes)
    #    Normaliza a primer día del mes (evita problemas con to_timestamp("MS"))
    df_pagado["ds"] = df_pagado["ds"].apply(lambda x: pd.Timestamp(x.year, x.month, 1))

    # Conteo por mes
    ser = df_pagado.groupby("ds").size().rename("y")

    # Rellenar meses faltantes para continuidad temporal
    idx = pd.date_range(ser.index.min(), ser.index.max(), freq="MS")
    ser = ser.reindex(idx, fill_value=0)

    dfy = ser.reset_index().rename(columns={"index": "ds"})  # columnas: ds, y

    # Con pocos puntos no vale la pena modelar
    if len(dfy) < 6:
        return jsonify({"error": "Datos insuficientes para entrenar (mínimo 6 meses con continuidad)"}), 400

    # 7) Prophet — serie de conteos (no negativos).
    #    Para estabilidad con meses en 0, usamos estacionalidad ADITIVA (evita problemas con multiplicativa).
    try:
        dfy = dfy.sort_values("ds").reset_index(drop=True)

        # growth logístico con cap dinámico (20% sobre máximo de pagos/mes)
        cap_factor = 1.20
        cap = float(dfy["y"].max()) * cap_factor

        # Evitar todo 0 (poco informativo)
        if dfy["y"].max() <= 0:
            return jsonify({"error": "Todos los valores de pagos mensuales son 0; no es posible entrenar."}), 400

        # Para logistic se requieren cap/floor
        dfy["cap"] = cap
        dfy["floor"] = 0.0

        model = Prophet(
            growth="logistic",
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",    # mejor para conteos con ceros
            changepoint_prior_scale=0.5,
            seasonality_prior_scale=10.0,
            interval_width=0.8              # CI 80% (ajustable)
        )
        model.fit(dfy[["ds", "y", "cap", "floor"]])

        # Futuro a INICIO de mes
        future = model.make_future_dataframe(periods=periods, freq="MS")
        future["cap"] = cap
        future["floor"] = 0.0

        fc = model.predict(future)
    except Exception as e:
        return jsonify({"error": "Falla al entrenar/predict con Prophet", "detail": str(e)}), 500

    # 8) Corte según start_from / include_fitted
    if start_from:
        if start_from == "now":
            today = pd.Timestamp.today()
            start_pref = pd.Timestamp(today.year, today.month, 1)
        else:
            try:
                parsed = pd.to_datetime(start_from)
                start_pref = pd.Timestamp(parsed.year, parsed.month, 1)
            except Exception:
                today = pd.Timestamp.today()
                start_pref = pd.Timestamp(today.year, today.month, 1)
    else:
        start_pref = dfy["ds"].max() + pd.offsets.MonthBegin(1)

    first_after_hist = dfy["ds"].max() + pd.offsets.MonthBegin(1)
    start_cut = start_pref if include_fit else max(start_pref, first_after_hist)

    fc["ds"] = pd.to_datetime(fc["ds"], errors="coerce")
    fc_slice = fc.loc[fc["ds"] >= start_cut].head(periods)

    if fc_slice.empty:
        last_fc = fc["ds"].max()
        first_fc = fc["ds"].min()
        return jsonify({
            "error": f"No hay proyecciones desde {start_cut.strftime('%Y-%m-%d')}.",
            "hint": {
                "start_from_solicitado": start_from,
                "include_fitted": include_fit,
                "primer_mes_en_fc": first_fc.strftime("%Y-%m-%d") if pd.notna(first_fc) else None,
                "ultimo_mes_en_fc": last_fc.strftime("%Y-%m-%d") if pd.notna(last_fc) else None
            }
        }), 400

    # 9) Salida
    out = fc_slice[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    # Nunca negativos
    out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
    out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")

    return jsonify({
        "meta": {
            "id_apr": id_apr,
            "apr_nombre": apr_nombre,
            "id_socio": id_socio,
            "from": date_from,
            "to": date_to,
            "periods": periods,
            "units": "pagos/mes",
            "growth": "logistic",
            "seasonality_mode": "additive",
            "interval_width": 0.8,
            "cap": cap,
            "cap_factor": cap_factor,
            "start_from_requested": start_from,
            "include_fitted": include_fit,
            "start_from_effective": start_cut.strftime("%Y-%m-%d")
        },
        "prediccion": out.to_dict(orient="records")
    })

@app.route("/alertas/predictivas", methods=["POST"])
def alertas_predictivas():
    body = request.get_json(silent=True) or {}
    id_apr = body.get("id_apr")

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # 1) Token
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # 2) Datos desde PHP
    try:
        resp = call_php_post(DATA_URL_HIST, {"id_apr": id_apr}, token)
    except Exception as e:
        return jsonify({"error": "Error conectando a PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({"error": "PHP error", "body": resp.text[:300]}), 502

    df = to_dataframe_from_php(resp)

    if df.empty:
        return jsonify({"error": "Sin datos"}), 400

    # 3) Normalización
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce")

    df["estado_up"] = df.get("estado", "PAGADO").astype(str).str.upper()
    df = df.dropna(subset=["ds", "y", "total"])

    alertas = []

    # ---------- ALERTAS POR SOCIO ----------
    for socio_id, g in df.groupby("id_socio"):
        score = score_morosidad(g)

        if score >= 0.75:
            nivel = "alto"
        elif score >= 0.5:
            nivel = "medio"
        else:
            nivel = None

        if nivel:
            alertas.append({
                "tipo": "morosidad",
                "nivel": nivel,
                "id_socio": int(socio_id),
                "nombre": g["nombre"].iloc[0] if "nombre" in g.columns else None,
                "score": score,
                "mensaje": "Alta probabilidad de morosidad"
                           if nivel == "alto"
                           else "Riesgo moderado de morosidad"
            })

        detalle_consumo = consumo_anomalo_detallado(g)

        if detalle_consumo:
            alertas.append({
                "tipo": "consumo_anomalo",
                "nivel": detalle_consumo["nivel"],
                "id_socio": int(socio_id),
                "nombre": g["nombre"].iloc[0] if "nombre" in g.columns else None,
                "mensaje": "Consumo fuera de patrón histórico",
                "detalle": detalle_consumo,
                "criterio":detalle_consumo["criterio"]
            })


    # ---------- ALERTA GLOBAL INGRESOS ----------
    mensual = df.groupby(df["ds"].dt.to_period("M"))["total"].sum()

    if len(mensual) >= 3:
        tendencia = mensual.diff().mean()
        if tendencia < 0:
            alertas.append({
                "tipo": "ingresos",
                "nivel": "medio",
                "mensaje": "Tendencia negativa en ingresos del APR"
            })

    return jsonify({
        "id_apr": id_apr,
        "fecha": datetime.now().strftime("%Y-%m-%d"),
        "total_alertas": len(alertas),
        "alertas": alertas
    })

@app.route("/ranking", methods=["POST"])
def ranking():
    body = request.get_json(silent=True) or {}
    id_apr = body.get("id_apr")

    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # ✅ NUEVO: si viene id_socio_detalle, devolvemos detalle (consumo + pagos) y salimos
    id_socio_detalle = body.get("id_socio_detalle")

    # ====================================
    # 1) TOKEN
    # ====================================
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # ====================================
    # 2) DATOS DESDE PHP
    # ====================================
    try:
        resp = call_php_post(DATA_URL_HIST, {"id_apr": id_apr}, token)
    except Exception as e:
        return jsonify({"error": "Error conectando a PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({"error": "PHP error", "body": resp.text[:300]}), 502

    df = to_dataframe_from_php(resp)

    if df.empty:
        return jsonify({"error": "Sin datos"}), 400

    # ====================================
    # 3) NORMALIZACIÓN BASE
    # ====================================
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce")
    df["estado_up"] = df.get("estado", "PAGADO").astype(str).str.upper()

    df = df.dropna(subset=["ds", "y", "total"])

    # ====================================
    # ✅ NUEVO: DETALLE POR SOCIO (consumo + pagos)
    # ====================================
    if id_socio_detalle is not None:
        try:
            socio_id_int = int(id_socio_detalle)
        except Exception:
            return jsonify({"error": "id_socio_detalle inválido"}), 400

        g = df[df["id_socio"].astype(str) == str(socio_id_int)].sort_values("ds")

        if g.empty:
            return jsonify({"error": "Socio no encontrado", "id_socio": socio_id_int}), 404

        # últimos 6 meses (incluye mes actual si está)
        hist = g.tail(6).copy()

        # Consumo (m³)
        consumo = [
            {
                "mes": row["ds"].strftime("%Y-%m"),
                "consumo": float(round(row["y"], 2))
            }
            for _, row in hist.iterrows()
        ]

        # Pagos: usamos estado_up. Consideramos pagado si contiene "PAG" (PAGADO, PAGADA, etc.)
        pagos = [
            {
                "mes": row["ds"].strftime("%Y-%m"),
                "estado": str(row.get("estado_up", "")),
                "pagado": True if "PAG" in str(row.get("estado_up", "")) else False,
                "total": float(round(row["total"], 0))
            }
            for _, row in hist.iterrows()
        ]

        # Resumen simple
        total_no_pagados = sum(1 for p in pagos if not p["pagado"])
        total_pagados = len(pagos) - total_no_pagados

        return jsonify({
            "id_apr": int(id_apr),
            "fecha": datetime.now().strftime("%Y-%m-%d"),
            "detalle": {
                "id_socio": socio_id_int,
                "nombre": g["nombre"].iloc[0] if "nombre" in g.columns else None,
                "ultimos_meses": len(hist),
                "resumen_pagos": {
                    "pagados": int(total_pagados),
                    "no_pagados": int(total_no_pagados)
                },
                "consumo": consumo,
                "pagos": pagos
            }
        })

    # ====================================
    # 4) CONSTRUCCIÓN RANKING
    # ====================================
    ranking_rows = []

    for socio_id, g in df.groupby("id_socio"):
        g = g.sort_values("ds")
        nombre = g["nombre"].iloc[0] if "nombre" in g.columns else None

        # ---- SCORE MOROSIDAD (usa tu función existente) ----
        score_moro = score_morosidad(g)

        # ---- VARIABILIDAD últimos 3 meses ----
        ultimos_3 = g.tail(3)
        variabilidad = float(ultimos_3["y"].std()) if len(ultimos_3) >= 2 else 0.0

        # ---- VARIACIÓN último mes vs promedio 6 meses ----
        ultimos_6 = g.tail(6)
        if len(ultimos_6) >= 2:
            promedio_6 = float(ultimos_6["y"].mean())
            ultimo = float(ultimos_6["y"].iloc[-1])
            variacion_pct = float(((ultimo - promedio_6) / promedio_6) * 100) if promedio_6 > 0 else 0.0
        else:
            variacion_pct = 0.0

        ranking_rows.append({
            "id_socio": int(socio_id),
            "nombre": nombre,
            "score_morosidad": round(float(score_moro), 3),
            "variabilidad_m3": round(float(variabilidad), 2),
            "variacion_consumo_pct": round(float(variacion_pct), 2)
        })

    ranking_df = pd.DataFrame(ranking_rows)

    if ranking_df.empty:
        return jsonify({"error": "Sin datos para ranking"}), 400

    # ====================================
    # 5) NORMALIZACIÓN ROBUSTA
    # ====================================
    ranking_df["variacion_negativa"] = ranking_df["variacion_consumo_pct"].apply(
        lambda x: abs(x) if x < 0 else 0
    )

    ranking_df["score_variabilidad"] = ranking_df["variabilidad_m3"].rank(pct=True)
    ranking_df["score_variacion"] = ranking_df["variacion_negativa"].rank(pct=True)

    # ====================================
    # 6) SCORE TOTAL (ponderación estratégica)
    # ====================================
    ranking_df["score_total"] = (
        ranking_df["score_morosidad"] * 0.5 +
        ranking_df["score_variabilidad"] * 0.3 +
        ranking_df["score_variacion"] * 0.2
    ).round(3)

    # ====================================
    # 7) CLASIFICACIÓN EJECUTIVA
    # ====================================
    def clasificar(score):
        if score >= 0.75:
            return "CRITICO"
        elif score >= 0.6:
            return "ALTO"
        elif score >= 0.4:
            return "MEDIO"
        else:
            return "BAJO"

    ranking_df["nivel_riesgo"] = ranking_df["score_total"].apply(clasificar)

    # ====================================
    # 8) TOPS
    # ====================================
    ranking_combinado = ranking_df.sort_values("score_total", ascending=False).head(10)
    top_morosidad = ranking_df.sort_values("score_morosidad", ascending=False).head(10)
    top_caidas_consumo = ranking_df.sort_values("variacion_consumo_pct").head(10)
    socios_mas_inestables = ranking_df.sort_values("variabilidad_m3", ascending=False).head(10)

    # ====================================
    # 9) RESPUESTA
    # ====================================
    return jsonify({
        "id_apr": int(id_apr),
        "fecha": datetime.now().strftime("%Y-%m-%d"),
        "ranking": {
            "ranking_combinado": ranking_combinado.to_dict(orient="records"),
            "top_morosidad": top_morosidad.to_dict(orient="records"),
            "top_caidas_consumo": top_caidas_consumo.to_dict(orient="records"),
            "socios_mas_inestables": socios_mas_inestables.to_dict(orient="records")
        }
    })
@app.route("/simulaciones", methods=["POST"])
def simulaciones():
    body = request.get_json(silent=True) or {}

    id_apr = body.get("id_apr")
    if not id_apr:
        return jsonify({"error": "id_apr es requerido"}), 400

    # ====================================
    # 0) PARÁMETROS
    # ====================================
    def safe_float(val, default=0):
        try:
            return float(val)
        except:
            return default

    delta_morosidad = safe_float(body.get("morosidad_pct", 0))
    delta_consumo   = safe_float(body.get("consumo_pct", 0))
    delta_tarifa    = safe_float(body.get("tarifa_pct", 0))
    regularizacion  = safe_float(body.get("regularizacion_pct", 0))

    periods = int(body.get("periods", 6))

    # ====================================
    # 1) TOKEN
    # ====================================
    try:
        token = get_token()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    # ====================================
    # 2) DATOS DESDE PHP
    # ====================================
    try:
        resp = call_php_post(DATA_URL_HIST, {"id_apr": id_apr}, token)
    except Exception as e:
        return jsonify({"error": "Error conectando a PHP", "detail": str(e)}), 502

    if resp.status_code != 200:
        return jsonify({"error": "PHP error", "body": resp.text[:300]}), 502

    df = to_dataframe_from_php(resp)

    if df.empty:
        return jsonify({"error": "Sin datos"}), 400

    # ====================================
    # 3) NORMALIZACIÓN + LIMPIEZA
    # ====================================
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce")
    df["estado"] = df["estado"].astype(str).str.upper()

    df = df.dropna(subset=["ds", "y", "total"])

    # eliminar estados basura
    df = df[df["estado"].isin(["PAGADO", "PENDIENTE"])]

    if df.empty:
        return jsonify({"error": "Sin datos válidos (PAGADO/PENDIENTE)"}), 400

    # ====================================
    # 🚨 CORTE DESDE EL ORIGEN (ANTI FUTURO)
    # ====================================
    hoy = pd.Timestamp.today().normalize().replace(day=1)
    df = df[df["ds"] <= hoy]

    df_paid = df[df["estado"] == "PAGADO"]
    df_pend = df[df["estado"] == "PENDIENTE"]

    # ====================================
    # 4) BASELINE MENSUAL
    # ====================================
    consumo_mensual = df.groupby("ds")["y"].sum()
    ingresos_mensual = df_paid.groupby("ds")["total"].sum()
    morosidad_mensual = df_pend.groupby("ds")["total"].sum()

    base = pd.DataFrame({
        "consumo": consumo_mensual,
        "ingresos": ingresos_mensual,
        "morosidad": morosidad_mensual
    }).fillna(0).reset_index()

    base = base.sort_values("ds")

    # 🔥 CORTE CLAVE (doble seguridad)
    base = base[base["ds"] <= hoy]

    if len(base) < 6:
        return jsonify({"error": "Datos insuficientes"}), 400

    # ====================================
    # 5) MODELO
    # ====================================
    df_model = base[["ds", "ingresos"]].rename(columns={"ingresos": "y"})

    max_y = df_model["y"].max()
    if max_y <= 0:
        return jsonify({"error": "Ingresos históricos inválidos"}), 400

    df_model["cap"] = max_y * 1.2
    df_model["floor"] = 0

    model = Prophet(growth="logistic", yearly_seasonality=True)
    model.fit(df_model[["ds", "y", "cap", "floor"]])

    future = model.make_future_dataframe(periods=periods, freq="MS")
    future["cap"] = df_model["cap"].max()
    future["floor"] = 0

    forecast = model.predict(future)

    # ====================================
    # 🔥 FUTURO DESDE HOY
    # ====================================
    fc = forecast[["ds", "yhat"]].copy()
    fc = fc.sort_values("ds")
    fc = fc[fc["ds"] >= hoy]

    if fc.empty:
        return jsonify({"error": "No hay proyección disponible"}), 400

    fc = fc.head(periods)

    # ====================================
    # 6) FACTORES
    # ====================================
    consumo_factor   = max(0, 1 + (delta_consumo / 100))
    tarifa_factor    = max(0, 1 + (delta_tarifa / 100))
    morosidad_factor = max(0, 1 - (delta_morosidad / 100))
    recuperacion     = max(0, 1 + (regularizacion / 100))

    # ====================================
    # 7) SIMULACIÓN
    # ====================================
    resultados = []

    for _, row in fc.iterrows():
        ingreso_base = max(0, float(row["yhat"]))

        ingreso_simulado = (
            ingreso_base *
            consumo_factor *
            tarifa_factor *
            morosidad_factor *
            recuperacion
        )

        ingreso_simulado = max(0, ingreso_simulado)

        resultados.append({
            "fecha": row["ds"].strftime("%Y-%m"),
            "baseline": round(ingreso_base, 0),
            "simulado": round(ingreso_simulado, 0),
            "delta": round(ingreso_simulado - ingreso_base, 0)
        })

    # ====================================
    # 8) KPIs
    # ====================================
    total_base = sum(r["baseline"] for r in resultados)
    total_sim = sum(r["simulado"] for r in resultados)

    impacto = total_sim - total_base

    return jsonify({
        "id_apr": id_apr,
        "escenario": {
            "morosidad_pct": delta_morosidad,
            "consumo_pct": delta_consumo,
            "tarifa_pct": delta_tarifa,
            "regularizacion_pct": regularizacion
        },
        "resumen": {
            "ingreso_base_total": round(total_base, 0),
            "ingreso_simulado_total": round(total_sim, 0),
            "impacto_total": round(impacto, 0),
            "impacto_pct": round((impacto / total_base) * 100, 2) if total_base > 0 else 0
        },
        "proyeccion": resultados
    })
# ========= Main =========
if __name__ == "__main__":
    # Solo para desarrollo local. En cPanel/Passenger NO se usa app.run()
    app.run(host="127.0.0.1", port=5000, debug=True)
