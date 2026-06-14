"""
Sistema inteligente de gestión documental y priorización de trámites municipales.

Proyecto académico para el curso Taller de Desarrollo de Aplicaciones con Machine Learning.

Ejecución:
    python generar_dataset.py
    python train_model.py
    python app.py

Luego abrir:
    http://127.0.0.1:5000

Usuarios de prueba (se crean automáticamente la primera vez):
    admin        / admin123    -> Administrador
    mesadepartes / mesa123      -> Mesa de partes
    trabajador   / trabajo123   -> Trabajador
"""

from __future__ import annotations

import io
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from generar_dataset import generar_dataset
from train_model import entrenar_modelo

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "municipalidad_yau.db"
MODEL_PATH = BASE_DIR / "models" / "modelo_riesgo_tramites.pkl"
DATA_PATH = BASE_DIR / "data" / "tramites_historicos.csv"

app = Flask(__name__)
app.secret_key = "cambiar-esta-clave-en-produccion"

TIPOS_TRAMITE = [
    "Licencia de funcionamiento",
    "Permiso de construccion",
    "Constancia de posesion",
    "Certificado de residencia",
    "Reclamo ciudadano",
    "Acceso a informacion publica",
    "Pago de arbitrios",
    "Permiso para evento",
    "Licencia de edificacion",
    "Subdivision de terreno",
    "Habilitacion urbana",
    "Inspeccion tecnica de seguridad",
    "Autorizacion de anuncio publicitario",
    "Autorizacion de comercio ambulatorio",
    "Registro de junta vecinal",
    "Solicitud de poda de arboles",
    "Solicitud de limpieza publica",
    "Denuncia por ruidos molestos",
    "Denuncia por ocupacion de via publica",
    "Constancia de no adeudo",
    "Solicitud de alumbrado publico",
]

AREAS = [
    "Mesa de partes",
    "Atencion al ciudadano",
    "Administracion tributaria",
    "Catastro",
    "Obras privadas",
    "Desarrollo urbano",
    "Fiscalizacion",
    "Asesoria legal",
    "Desarrollo economico",
    "Gestion ambiental",
    "Defensa civil",
    "Seguridad ciudadana",
]

CARGAS = ["Baja", "Media", "Alta"]
ESTADOS = ["Registrado", "En revision", "Derivado", "Observado", "Aprobado", "Rechazado", "Finalizado"]

# Roles disponibles en el sistema.
ROLES = ["administrador", "mesa_de_partes", "trabajador"]

# Usuarios de prueba creados automáticamente la primera vez que se inicializa la BD.
USUARIOS_INICIALES = [
    ("admin", "admin123", "administrador", "Administrador del sistema"),
    ("mesadepartes", "mesa123", "mesa_de_partes", "Usuario de Mesa de Partes"),
    ("trabajador", "trabajo123", "trabajador", "Trabajador de área"),
]


# ---------------------------------------------------------------------------
# Base de datos
# ---------------------------------------------------------------------------
def conectar_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def inicializar_db() -> None:
    """Crea las tablas principales si todavía no existen."""
    with conectar_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ciudadanos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dni TEXT NOT NULL UNIQUE,
                nombres TEXT NOT NULL,
                telefono TEXT,
                correo TEXT,
                direccion TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tramites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                codigo TEXT NOT NULL UNIQUE,
                ciudadano_id INTEGER NOT NULL,
                tipo_tramite TEXT NOT NULL,
                area TEXT NOT NULL,
                documentos_completos TEXT NOT NULL,
                num_derivaciones INTEGER NOT NULL,
                dias_transcurridos INTEGER NOT NULL,
                carga_area TEXT NOT NULL,
                riesgo_retraso TEXT NOT NULL,
                probabilidad REAL NOT NULL,
                prioridad TEXT NOT NULL,
                estado TEXT NOT NULL,
                observaciones TEXT,
                fecha_registro TEXT NOT NULL,
                FOREIGN KEY (ciudadano_id) REFERENCES ciudadanos(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS historial (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tramite_id INTEGER NOT NULL,
                estado_anterior TEXT,
                estado_nuevo TEXT NOT NULL,
                comentario TEXT,
                fecha TEXT NOT NULL,
                FOREIGN KEY (tramite_id) REFERENCES tramites(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS usuarios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                usuario TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                rol TEXT NOT NULL,
                nombre TEXT NOT NULL
            )
            """
        )
        conn.commit()

        # Crear usuarios de prueba si la tabla está vacía.
        total_usuarios = conn.execute("SELECT COUNT(*) AS total FROM usuarios").fetchone()["total"]
        if total_usuarios == 0:
            for usuario, password, rol, nombre in USUARIOS_INICIALES:
                conn.execute(
                    "INSERT INTO usuarios (usuario, password_hash, rol, nombre) VALUES (?, ?, ?, ?)",
                    (usuario, generate_password_hash(password), rol, nombre),
                )
            conn.commit()


# ---------------------------------------------------------------------------
# Modelo ML
# ---------------------------------------------------------------------------
def asegurar_modelo():
    """Carga el modelo. Si no existe, crea dataset y entrena automáticamente."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generar_dataset().to_csv(DATA_PATH, index=False, encoding="utf-8")
    if not MODEL_PATH.exists():
        entrenar_modelo()
    return joblib.load(MODEL_PATH)


modelo_ml = None


def obtener_modelo():
    global modelo_ml
    if modelo_ml is None:
        modelo_ml = asegurar_modelo()
    return modelo_ml


def predecir_riesgo(datos: dict[str, Any]) -> tuple[str, float]:
    """Predice el riesgo de retraso usando el modelo entrenado."""
    modelo = obtener_modelo()
    entrada = pd.DataFrame(
        [
            {
                "tipo_tramite": datos["tipo_tramite"],
                "area": datos["area"],
                "documentos_completos": datos["documentos_completos"],
                "num_derivaciones": int(datos["num_derivaciones"]),
                "dias_transcurridos": int(datos["dias_transcurridos"]),
                "carga_area": datos["carga_area"],
            }
        ]
    )

    riesgo = str(modelo.predict(entrada)[0])
    probabilidad = 0.0

    if hasattr(modelo, "predict_proba"):
        clases = list(modelo.classes_)
        probabilidades = modelo.predict_proba(entrada)[0]
        probabilidad = float(probabilidades[clases.index(riesgo)])

    return riesgo, probabilidad


def prioridad_desde_riesgo(riesgo: str) -> str:
    return {"Alto": "Alta", "Medio": "Media", "Bajo": "Baja"}.get(riesgo, "Media")


def crear_codigo_expediente() -> str:
    fecha = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"YAU-{fecha}"


# ---------------------------------------------------------------------------
# Autenticación y control de acceso
# ---------------------------------------------------------------------------
def login_required(vista):
    """Exige que el usuario haya iniciado sesión."""

    @wraps(vista)
    def envoltura(*args, **kwargs):
        if "usuario_id" not in session:
            flash("Debe iniciar sesión para acceder a esta página.", "error")
            return redirect(url_for("login", next=request.path))
        return vista(*args, **kwargs)

    return envoltura


def roles_required(*roles_permitidos):
    """Exige que el usuario tenga uno de los roles indicados."""

    def decorador(vista):
        @wraps(vista)
        def envoltura(*args, **kwargs):
            if "usuario_id" not in session:
                flash("Debe iniciar sesión para acceder a esta página.", "error")
                return redirect(url_for("login", next=request.path))
            if session.get("rol") not in roles_permitidos:
                flash("No tiene permisos para acceder a esta sección.", "error")
                return redirect(url_for("index"))
            return vista(*args, **kwargs)

        return envoltura

    return decorador


@app.context_processor
def inyectar_usuario():
    """Hace disponible la información del usuario actual en todas las plantillas."""
    return {
        "usuario_actual": {
            "id": session.get("usuario_id"),
            "usuario": session.get("usuario"),
            "nombre": session.get("nombre"),
            "rol": session.get("rol"),
        },
        "ROLES_LABELS": {
            "administrador": "Administrador",
            "mesa_de_partes": "Mesa de partes",
            "trabajador": "Trabajador",
        },
    }


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        usuario = request.form.get("usuario", "").strip()
        password = request.form.get("password", "")

        with conectar_db() as conn:
            fila = conn.execute("SELECT * FROM usuarios WHERE usuario = ?", (usuario,)).fetchone()

        if fila and check_password_hash(fila["password_hash"], password):
            session["usuario_id"] = fila["id"]
            session["usuario"] = fila["usuario"]
            session["nombre"] = fila["nombre"]
            session["rol"] = fila["rol"]
            flash(f"Bienvenido(a), {fila['nombre']}.", "success")
            siguiente = request.args.get("next")
            return redirect(siguiente or url_for("index"))

        flash("Usuario o contraseña incorrectos.", "error")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Sesión cerrada correctamente.", "success")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Rutas principales
# ---------------------------------------------------------------------------
@app.route("/")
@login_required
def index():
    busqueda = request.args.get("q", "").strip()

    consulta = """
        SELECT t.*, c.dni, c.nombres
        FROM tramites t
        JOIN ciudadanos c ON c.id = t.ciudadano_id
    """
    parametros: list[Any] = []

    if busqueda:
        consulta += " WHERE c.dni LIKE ? OR t.codigo LIKE ?"
        comodin = f"%{busqueda}%"
        parametros.extend([comodin, comodin])

    consulta += " ORDER BY t.id DESC"

    with conectar_db() as conn:
        tramites = conn.execute(consulta, parametros).fetchall()

    return render_template("index.html", tramites=tramites, busqueda=busqueda)


@app.route("/registrar", methods=["GET", "POST"])
@roles_required("administrador", "mesa_de_partes")
def registrar():
    if request.method == "POST":
        dni = request.form.get("dni", "").strip()
        nombres = request.form.get("nombres", "").strip()
        telefono = request.form.get("telefono", "").strip()
        correo = request.form.get("correo", "").strip()
        direccion = request.form.get("direccion", "").strip()

        datos_tramite = {
            "tipo_tramite": request.form.get("tipo_tramite"),
            "area": request.form.get("area"),
            "documentos_completos": request.form.get("documentos_completos"),
            "num_derivaciones": request.form.get("num_derivaciones", 1),
            "dias_transcurridos": request.form.get("dias_transcurridos", 1),
            "carga_area": request.form.get("carga_area"),
        }

        if not dni or not nombres:
            flash("Debe ingresar DNI y nombres del ciudadano.", "error")
            return redirect(url_for("registrar"))

        riesgo, probabilidad = predecir_riesgo(datos_tramite)
        prioridad = prioridad_desde_riesgo(riesgo)
        codigo = crear_codigo_expediente()
        fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with conectar_db() as conn:
            ciudadano = conn.execute("SELECT id FROM ciudadanos WHERE dni = ?", (dni,)).fetchone()
            if ciudadano:
                ciudadano_id = ciudadano["id"]
                conn.execute(
                    """
                    UPDATE ciudadanos
                    SET nombres = ?, telefono = ?, correo = ?, direccion = ?
                    WHERE id = ?
                    """,
                    (nombres, telefono, correo, direccion, ciudadano_id),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO ciudadanos (dni, nombres, telefono, correo, direccion)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (dni, nombres, telefono, correo, direccion),
                )
                ciudadano_id = cursor.lastrowid

            cursor = conn.execute(
                """
                INSERT INTO tramites (
                    codigo, ciudadano_id, tipo_tramite, area, documentos_completos,
                    num_derivaciones, dias_transcurridos, carga_area, riesgo_retraso,
                    probabilidad, prioridad, estado, observaciones, fecha_registro
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    codigo,
                    ciudadano_id,
                    datos_tramite["tipo_tramite"],
                    datos_tramite["area"],
                    datos_tramite["documentos_completos"],
                    int(datos_tramite["num_derivaciones"]),
                    int(datos_tramite["dias_transcurridos"]),
                    datos_tramite["carga_area"],
                    riesgo,
                    probabilidad,
                    prioridad,
                    "Registrado",
                    "Trámite registrado y evaluado automáticamente por el modelo ML.",
                    fecha,
                ),
            )
            tramite_id = cursor.lastrowid
            conn.execute(
                """
                INSERT INTO historial (tramite_id, estado_anterior, estado_nuevo, comentario, fecha)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tramite_id, None, "Registrado", "Registro inicial del trámite.", fecha),
            )
            conn.commit()

        flash(f"Trámite registrado. Riesgo: {riesgo}. Prioridad: {prioridad}.", "success")
        return redirect(url_for("detalle_tramite", tramite_id=tramite_id))

    return render_template(
        "registrar.html",
        tipos_tramite=TIPOS_TRAMITE,
        areas=AREAS,
        cargas=CARGAS,
    )


@app.route("/tramite/<int:tramite_id>")
@login_required
def detalle_tramite(tramite_id: int):
    with conectar_db() as conn:
        tramite = conn.execute(
            """
            SELECT t.*, c.dni, c.nombres, c.telefono, c.correo, c.direccion
            FROM tramites t
            JOIN ciudadanos c ON c.id = t.ciudadano_id
            WHERE t.id = ?
            """,
            (tramite_id,),
        ).fetchone()
        historial = conn.execute(
            "SELECT * FROM historial WHERE tramite_id = ? ORDER BY id DESC",
            (tramite_id,),
        ).fetchall()

    if not tramite:
        flash("Trámite no encontrado.", "error")
        return redirect(url_for("index"))

    return render_template("detalle.html", tramite=tramite, historial=historial, estados=ESTADOS)


@app.route("/tramite/<int:tramite_id>/estado", methods=["POST"])
@roles_required("administrador", "mesa_de_partes", "trabajador")
def cambiar_estado(tramite_id: int):
    nuevo_estado = request.form.get("estado")
    comentario = request.form.get("comentario", "").strip()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with conectar_db() as conn:
        tramite = conn.execute("SELECT estado FROM tramites WHERE id = ?", (tramite_id,)).fetchone()
        if not tramite:
            flash("Trámite no encontrado.", "error")
            return redirect(url_for("index"))

        estado_anterior = tramite["estado"]
        conn.execute(
            "UPDATE tramites SET estado = ?, observaciones = ? WHERE id = ?",
            (nuevo_estado, comentario, tramite_id),
        )
        conn.execute(
            """
            INSERT INTO historial (tramite_id, estado_anterior, estado_nuevo, comentario, fecha)
            VALUES (?, ?, ?, ?, ?)
            """,
            (tramite_id, estado_anterior, nuevo_estado, comentario, fecha),
        )
        conn.commit()

    flash("Estado actualizado. Se simuló la notificación al ciudadano.", "success")
    return redirect(url_for("detalle_tramite", tramite_id=tramite_id))


@app.route("/reportes")
@roles_required("administrador", "mesa_de_partes")
def reportes():
    with conectar_db() as conn:
        total = conn.execute("SELECT COUNT(*) AS total FROM tramites").fetchone()["total"]
        por_riesgo = conn.execute(
            "SELECT riesgo_retraso, COUNT(*) AS total FROM tramites GROUP BY riesgo_retraso"
        ).fetchall()
        por_estado = conn.execute(
            "SELECT estado, COUNT(*) AS total FROM tramites GROUP BY estado"
        ).fetchall()
        por_area = conn.execute(
            "SELECT area, COUNT(*) AS total FROM tramites GROUP BY area ORDER BY total DESC"
        ).fetchall()
        criticos = conn.execute(
            """
            SELECT t.*, c.nombres
            FROM tramites t
            JOIN ciudadanos c ON c.id = t.ciudadano_id
            WHERE riesgo_retraso = 'Alto'
            ORDER BY probabilidad DESC
            LIMIT 10
            """
        ).fetchall()

    # Datos listos para los gráficos (Chart.js), como listas simples.
    grafico_riesgo = {
        "labels": [r["riesgo_retraso"] for r in por_riesgo],
        "valores": [r["total"] for r in por_riesgo],
    }
    grafico_estado = {
        "labels": [e["estado"] for e in por_estado],
        "valores": [e["total"] for e in por_estado],
    }
    grafico_area = {
        "labels": [a["area"] for a in por_area],
        "valores": [a["total"] for a in por_area],
    }

    return render_template(
        "reportes.html",
        total=total,
        por_riesgo=por_riesgo,
        por_estado=por_estado,
        por_area=por_area,
        criticos=criticos,
        grafico_riesgo=grafico_riesgo,
        grafico_estado=grafico_estado,
        grafico_area=grafico_area,
    )


@app.route("/reportes/exportar")
@roles_required("administrador", "mesa_de_partes")
def exportar_reportes():
    """Genera un archivo Excel (.xlsx) con varias hojas de reporte."""
    with conectar_db() as conn:
        df_tramites = pd.read_sql_query(
            """
            SELECT
                t.codigo AS "Codigo",
                c.dni AS "DNI",
                c.nombres AS "Ciudadano",
                t.tipo_tramite AS "Tipo de tramite",
                t.area AS "Area",
                t.documentos_completos AS "Documentos completos",
                t.num_derivaciones AS "Num. derivaciones",
                t.dias_transcurridos AS "Dias transcurridos",
                t.carga_area AS "Carga del area",
                t.riesgo_retraso AS "Riesgo",
                ROUND(t.probabilidad * 100, 2) AS "Probabilidad (%)",
                t.prioridad AS "Prioridad",
                t.estado AS "Estado",
                t.fecha_registro AS "Fecha de registro"
            FROM tramites t
            JOIN ciudadanos c ON c.id = t.ciudadano_id
            ORDER BY t.id DESC
            """,
            conn,
        )
        df_riesgo = pd.read_sql_query(
            "SELECT riesgo_retraso AS 'Riesgo', COUNT(*) AS 'Total' FROM tramites GROUP BY riesgo_retraso",
            conn,
        )
        df_estado = pd.read_sql_query(
            "SELECT estado AS 'Estado', COUNT(*) AS 'Total' FROM tramites GROUP BY estado",
            conn,
        )
        df_area = pd.read_sql_query(
            "SELECT area AS 'Area', COUNT(*) AS 'Total' FROM tramites GROUP BY area ORDER BY Total DESC",
            conn,
        )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_tramites.to_excel(writer, sheet_name="Tramites", index=False)
        df_riesgo.to_excel(writer, sheet_name="Por riesgo", index=False)
        df_estado.to_excel(writer, sheet_name="Por estado", index=False)
        df_area.to_excel(writer, sheet_name="Por area", index=False)

        # Ajustar ancho de columnas automáticamente.
        for nombre_hoja, df in (
            ("Tramites", df_tramites),
            ("Por riesgo", df_riesgo),
            ("Por estado", df_estado),
            ("Por area", df_area),
        ):
            hoja = writer.sheets[nombre_hoja]
            for indice, columna in enumerate(df.columns, start=1):
                if not df.empty:
                    max_len = int(df[columna].astype(str).map(len).max())
                else:
                    max_len = 10
                ancho = max(12, min(40, max_len + 2))
                hoja.column_dimensions[hoja.cell(row=1, column=indice).column_letter].width = ancho

    buffer.seek(0)
    nombre_archivo = f"reporte_tramites_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return send_file(
        buffer,
        as_attachment=True,
        download_name=nombre_archivo,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    inicializar_db()
    asegurar_modelo()
    app.run(debug=True)
