"""
Sistema inteligente de gestión documental y priorización de trámites municipales.

Proyecto académico para el curso Taller de Desarrollo de Aplicaciones con Machine Learning.

Ejecución:
    python generar_dataset.py
    python train_model.py
    python app.py

Luego abrir:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func

from generar_dataset import generar_dataset
from train_model import entrenar_modelo

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "municipalidad_yau.db"
MODEL_PATH = BASE_DIR / "models" / "modelo_riesgo_tramites.pkl"
DATA_PATH = BASE_DIR / "data" / "tramites_historicos.csv"

app = Flask(__name__)
app.secret_key = "cambiar-esta-clave-en-produccion"

# SQLAlchemy configuration (uses the same SQLite file)
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{DB_PATH}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

TIPOS_TRAMITE = [
    "Licencia de funcionamiento",
    "Permiso de construccion",
    "Constancia de posesion",
    "Certificado de residencia",
    "Reclamo ciudadano",
    "Acceso a informacion publica",
    "Pago de arbitrios",
    "Permiso para evento",
]

AREAS = [
    "Mesa de partes",
    "Desarrollo economico",
    "Obras privadas",
    "Catastro",
    "Atencion al ciudadano",
    "Asesoria legal",
]

CARGAS = ["Baja", "Media", "Alta"]
# Estados estandarizados que se mostrarán y guardarán en la aplicación
ESTADOS = ["Registrado", "En revisión", "Observado", "Finalizado"]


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
        conn.commit()


def asegurar_modelo():
    """Carga el modelo. Si no existe, crea dataset y entrena automáticamente."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generar_dataset().to_csv(DATA_PATH, index=False, encoding="utf-8")
    if not MODEL_PATH.exists():
        entrenar_modelo()
    return joblib.load(MODEL_PATH)


# --- ORM Models (map to existing SQLite tables) ---
class Ciudadano(db.Model):
    __tablename__ = 'ciudadanos'
    id = db.Column(db.Integer, primary_key=True)
    dni = db.Column(db.String, unique=True, nullable=False)
    nombres = db.Column(db.String, nullable=False)
    telefono = db.Column(db.String)
    correo = db.Column(db.String)
    direccion = db.Column(db.String)


class Tramite(db.Model):
    __tablename__ = 'tramites'
    id = db.Column(db.Integer, primary_key=True)
    codigo = db.Column(db.String, unique=True, nullable=False)
    ciudadano_id = db.Column(db.Integer, db.ForeignKey('ciudadanos.id'), nullable=False)
    tipo_tramite = db.Column(db.String, nullable=False)
    area = db.Column(db.String, nullable=False)
    documentos_completos = db.Column(db.String, nullable=False)
    num_derivaciones = db.Column(db.Integer, nullable=False)
    dias_transcurridos = db.Column(db.Integer, nullable=False)
    carga_area = db.Column(db.String, nullable=False)
    riesgo_retraso = db.Column(db.String, nullable=False)
    probabilidad = db.Column(db.Float, nullable=False)
    prioridad = db.Column(db.String, nullable=False)
    estado = db.Column(db.String, nullable=False)
    observaciones = db.Column(db.Text)
    fecha_registro = db.Column(db.String, nullable=False)


class Historial(db.Model):
    __tablename__ = 'historial'
    id = db.Column(db.Integer, primary_key=True)
    tramite_id = db.Column(db.Integer, db.ForeignKey('tramites.id'), nullable=False)
    estado_anterior = db.Column(db.String)
    estado_nuevo = db.Column(db.String, nullable=False)
    comentario = db.Column(db.Text)
    fecha = db.Column(db.String, nullable=False)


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


def normalize_estado(valor: str) -> str:
    """Normaliza variantes del estado a los valores estandarizados.

    Valores estándar: "Registrado", "En revisión", "Observado", "Finalizado"
    """
    if not valor:
        return valor
    v = valor.strip().lower()
    if v == "registrado":
        return "Registrado"
    if v in ("en revisión", "en revision", "en proceso", "en revision"):
        return "En revisión"
    if v in ("observado", "observación", "observacion"):
        return "Observado"
    if v in ("finalizado", "aprobado", "aprobada"):
        return "Finalizado"
    # Por defecto, capitalizar la primera letra y mantener el resto
    return valor.strip().capitalize()


@app.route("/")
def index():
    search = request.args.get("search", "").strip()

    consulta_base = """
        SELECT
            t.id,
            t.tipo_tramite,
            c.dni,
            t.area,
            t.riesgo_retraso,
            t.prioridad,
            t.estado,
            t.fecha_registro,
            t.codigo,
            c.nombres
        FROM tramites t
        JOIN ciudadanos c ON c.id = t.ciudadano_id
    """

    # Ejecutar consulta y obtener resultados de forma explícita
    with conectar_db() as conn:
        cursor = conn.cursor()
        if search:
            termino = f"%{search}%"
            cursor.execute(
                consulta_base
                + """
                WHERE CAST(t.id AS TEXT) LIKE ?
                   OR t.codigo LIKE ?
                   OR c.dni LIKE ?
                ORDER BY t.id DESC
                """,
                (termino, termino, termino),
            )
        else:
            cursor.execute(consulta_base + " ORDER BY t.id DESC")

        tramites = cursor.fetchall()

    # Cálculos dinámicos a partir de los datos recuperados
    total_tramites = len(tramites)
    riesgo_alto = sum(1 for t in tramites if t[4] == "Alto")
    riesgo_medio = sum(1 for t in tramites if t[4] == "Medio")
    riesgo_bajo = sum(1 for t in tramites if t[4] == "Bajo")

    return render_template(
        "index.html",
        tramites=tramites,
        total_tramites=total_tramites,
        riesgo_alto=riesgo_alto,
        riesgo_medio=riesgo_medio,
        riesgo_bajo=riesgo_bajo,
    )


@app.route("/registrar", methods=["GET", "POST"])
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

        resultado_prediccion = {
            "riesgo": riesgo,
            "prioridad": prioridad,
            "codigo": codigo,
            "tramite_id": tramite_id,
        }

        return render_template(
            "registrar.html",
            tipos_tramite=TIPOS_TRAMITE,
            areas=AREAS,
            cargas=CARGAS,
            resultado_prediccion=resultado_prediccion,
        )

    return render_template(
        "registrar.html",
        tipos_tramite=TIPOS_TRAMITE,
        areas=AREAS,
        cargas=CARGAS,
    )


@app.route("/tramite/<int:tramite_id>")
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


@app.route('/editar/<int:tramite_id>', methods=['GET', 'POST'])
def editar_tramite(tramite_id: int):
    if request.method == 'POST':
        # Datos del ciudadano
        dni = request.form.get('dni', '').strip()
        nombres = request.form.get('nombres', '').strip()
        telefono = request.form.get('telefono', '').strip()
        correo = request.form.get('correo', '').strip()
        direccion = request.form.get('direccion', '').strip()

        # Datos del trámite
        tipo_tramite = request.form.get('tipo_tramite')
        area = request.form.get('area')
        documentos_completos = request.form.get('documentos_completos')
        num_derivaciones = int(request.form.get('num_derivaciones', 1))
        dias_transcurridos = int(request.form.get('dias_transcurridos', 1))
        carga_area = request.form.get('carga_area')

        # Recalcular riesgo y probabilidad usando el modelo
        datos_tramite = {
            'tipo_tramite': tipo_tramite,
            'area': area,
            'documentos_completos': documentos_completos,
            'num_derivaciones': num_derivaciones,
            'dias_transcurridos': dias_transcurridos,
            'carga_area': carga_area,
        }
        riesgo, probabilidad = predecir_riesgo(datos_tramite)
        prioridad = prioridad_desde_riesgo(riesgo)

        fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with conectar_db() as conn:
            # Obtener ciudadano_id actual
            row = conn.execute("SELECT ciudadano_id FROM tramites WHERE id = ?", (tramite_id,)).fetchone()
            if not row:
                flash('Trámite no encontrado.', 'error')
                return redirect(url_for('index'))
            ciudadano_id = row['ciudadano_id']

            # Actualizar ciudadano
            conn.execute(
                "UPDATE ciudadanos SET dni = ?, nombres = ?, telefono = ?, correo = ?, direccion = ? WHERE id = ?",
                (dni, nombres, telefono, correo, direccion, ciudadano_id),
            )

            # Actualizar trámite
            conn.execute(
                """
                UPDATE tramites SET tipo_tramite = ?, area = ?, documentos_completos = ?, num_derivaciones = ?,
                    dias_transcurridos = ?, carga_area = ?, riesgo_retraso = ?, probabilidad = ?, prioridad = ?
                WHERE id = ?
                """,
                (
                    tipo_tramite,
                    area,
                    documentos_completos,
                    num_derivaciones,
                    dias_transcurridos,
                    carga_area,
                    riesgo,
                    probabilidad,
                    prioridad,
                    tramite_id,
                ),
            )

            # Registrar en historial edición
            conn.execute(
                "INSERT INTO historial (tramite_id, estado_anterior, estado_nuevo, comentario, fecha) VALUES (?, ?, ?, ?, ?)",
                (tramite_id, None, 'Editado', 'Edición realizada desde interfaz.', fecha),
            )
            conn.commit()

        flash('Trámite actualizado correctamente.', 'success')
        return redirect(url_for('detalle_tramite', tramite_id=tramite_id))

    # GET: mostrar formulario con datos actuales
    with conectar_db() as conn:
        tramite = conn.execute(
            "SELECT t.*, c.dni, c.nombres, c.telefono, c.correo, c.direccion FROM tramites t JOIN ciudadanos c ON c.id = t.ciudadano_id WHERE t.id = ?",
            (tramite_id,),
        ).fetchone()

    if not tramite:
        flash('Trámite no encontrado.', 'error')
        return redirect(url_for('index'))

    # preparar objetos para la plantilla
    ciudadano = {
        'dni': tramite['dni'],
        'nombres': tramite['nombres'],
        'telefono': tramite['telefono'],
        'correo': tramite['correo'],
        'direccion': tramite['direccion'],
    }

    return render_template('editar.html', tramite=tramite, ciudadano=ciudadano, tipos_tramite=TIPOS_TRAMITE, areas=AREAS, cargas=CARGAS)


@app.route('/eliminar/<int:id>', methods=['POST'])
def eliminar_tramite(id: int):
    # Usar SQLAlchemy para eliminar el registro (más seguro y consistente)
    tramite = Tramite.query.get_or_404(id)
    try:
        db.session.delete(tramite)
        db.session.commit()
        flash("Trámite eliminado correctamente.", "success")
    except Exception as e:
        db.session.rollback()
        flash("Error al eliminar el registro.", "danger")
        print(f"Error: {e}")

    return redirect(url_for('index'))


@app.route("/tramite/<int:tramite_id>/estado", methods=["POST"])
def cambiar_estado(tramite_id: int):
    # Obtener datos del formulario
    nuevo_estado = request.form.get("estado")
    comentario = request.form.get("comentario", "").strip()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not nuevo_estado:
        flash("No se recibió un nuevo estado.", "warning")
        return redirect(url_for("detalle_tramite", tramite_id=tramite_id))

    # Normalizar el valor del estado a una forma estandarizada antes de guardar
    nuevo_estado = normalize_estado(nuevo_estado)

    # Usar SQLAlchemy para actualizar el trámite y crear el historial en una sola transacción
    tramite = Tramite.query.get_or_404(tramite_id)
    try:
        estado_anterior = normalize_estado(tramite.estado)

        # 1) Actualizar el estado y observaciones del trámite principal
        tramite.estado = nuevo_estado
        tramite.observaciones = comentario

        # 2) Crear registro de historial asociado
        nuevo_historial = Historial(
            tramite_id=tramite.id,
            estado_anterior=estado_anterior,
            estado_nuevo=nuevo_estado,
            comentario=comentario,
            fecha=fecha,
        )
        db.session.add(nuevo_historial)

        # 3) Guardar ambos cambios en un único commit
        db.session.commit()

        flash("Estado actualizado correctamente.", "success")
    except Exception as e:
        db.session.rollback()
        flash("Error al actualizar el estado del trámite.", "danger")
        print(f"Error al cambiar estado: {e}")

    return redirect(url_for("detalle_tramite", tramite_id=tramite_id))


@app.route("/reportes")
def reportes():
    # 1. Contador total de trámites
    total_tramites = Tramite.query.count()

    # 2. Conteos por nivel de riesgo (usar el campo correcto 'riesgo_retraso')
    riesgo_alto = Tramite.query.filter_by(riesgo_retraso='Alto').count()
    riesgo_medio = Tramite.query.filter_by(riesgo_retraso='Medio').count()
    riesgo_bajo = Tramite.query.filter_by(riesgo_retraso='Bajo').count()

    # 3. Agrupados para tablas y gráficos (ORM + func)
    raw_por_riesgo = db.session.query(Tramite.riesgo_retraso, func.count(Tramite.id).label('total')).group_by(Tramite.riesgo_retraso).all()
    raw_por_estado = db.session.query(Tramite.estado, func.count(Tramite.id).label('total')).group_by(Tramite.estado).all()
    raw_por_area = db.session.query(Tramite.area, func.count(Tramite.id).label('total')).group_by(Tramite.area).order_by(func.count(Tramite.id).desc()).all()

    # Normalizar resultados a listas de diccionarios para Jinja
    def _row_to_dict(row, keys):
        """Intenta mapear un Row/tuple/obj a dict usando nombres en keys."""
        out = {}
        # row may be a tuple, namedtuple, ORM object or Row
        for i, k in enumerate(keys):
            try:
                # primero, intentar acceso por atributo
                out[k] = getattr(row, k)
            except Exception:
                try:
                    # si row es tuple-like con posiciones
                    out[k] = row[i]
                except Exception:
                    try:
                        # si row es mapping (RowProxy)
                        out[k] = row[k]
                    except Exception:
                        out[k] = None
        return out

    por_riesgo = []
    for r in raw_por_riesgo:
        # r puede ser (riesgo, total) o un Row con atributos
        if hasattr(r, '_asdict'):
            d = r._asdict()
            por_riesgo.append({'riesgo': d.get('riesgo_retraso') or d.get('riesgo'), 'total': d.get('total')})
        else:
            por_riesgo.append({'riesgo': getattr(r, 'riesgo_retraso', None) or (r[0] if len(r) > 0 else None), 'total': getattr(r, 'total', None) or (r[1] if len(r) > 1 else None)})

    por_estado = []
    for r in raw_por_estado:
        if hasattr(r, '_asdict'):
            d = r._asdict()
            por_estado.append({'estado': d.get('estado'), 'total': d.get('total')})
        else:
            por_estado.append({'estado': getattr(r, 'estado', None) or (r[0] if len(r) > 0 else None), 'total': getattr(r, 'total', None) or (r[1] if len(r) > 1 else None)})

    por_area = []
    for r in raw_por_area:
        if hasattr(r, '_asdict'):
            d = r._asdict()
            por_area.append({'area': d.get('area'), 'total': d.get('total')})
        else:
            por_area.append({'area': getattr(r, 'area', None) or (r[0] if len(r) > 0 else None), 'total': getattr(r, 'total', None) or (r[1] if len(r) > 1 else None)})

    # 4. Trámites críticos (riesgo Alto) con nombre del ciudadano
    # Determinar atributo de clave foránea en el modelo Tramite (evitar typos)
    fk_attr = 'ciudadano_id' if hasattr(Tramite, 'ciudadano_id') else None
    if fk_attr is None:
        # fallback: intentar nombre alternativo común
        fk_attr = 'ciudadano__id' if hasattr(Tramite, 'ciudadano__id') else None

    join_left = getattr(Tramite, fk_attr) if fk_attr else Tramite.ciudadano_id

    raw_criticos = (
        db.session.query(Tramite, Ciudadano.nombres.label('ciudadano_nombre'))
        .join(Ciudadano, join_left == Ciudadano.id, isouter=True)
        .filter(Tramite.riesgo_retraso == 'Alto')
        .order_by(Tramite.probabilidad.desc())
        .limit(10)
        .all()
    )

    criticos = []
    for item in raw_criticos:
        # item puede ser (Tramite, nombre) o a Row
        tramite_obj = None
        nombre_ciudadano = None
        if isinstance(item, tuple) and len(item) >= 2:
            tramite_obj, nombre_ciudadano = item[0], item[1]
        else:
            # intentar acceder por atributos
            try:
                tramite_obj = item.Tramite
                nombre_ciudadano = item.ciudadano_nombre
            except Exception:
                try:
                    d = item._asdict()
                    # crear dic con los campos esperados
                    criticos.append({
                        'id': d.get('id'),
                        'codigo': d.get('codigo'),
                        'tipo_tramite': d.get('tipo_tramite'),
                        'area': d.get('area'),
                        'riesgo_retraso': d.get('riesgo_retraso'),
                        'prioridad': d.get('prioridad'),
                        'probabilidad': d.get('probabilidad'),
                        'fecha_registro': d.get('fecha_registro'),
                        'ciudadano_nombre': d.get('ciudadano_nombre') or None,
                    })
                    continue
                except Exception:
                    continue

        # construir dict desde ORM o Row-like
        c = {
            'id': getattr(tramite_obj, 'id', None) if tramite_obj is not None else None,
            'codigo': getattr(tramite_obj, 'codigo', None) if tramite_obj is not None else None,
            'tipo_tramite': getattr(tramite_obj, 'tipo_tramite', None) if tramite_obj is not None else None,
            'area': getattr(tramite_obj, 'area', None) if tramite_obj is not None else None,
            'riesgo_retraso': getattr(tramite_obj, 'riesgo_retraso', None) if tramite_obj is not None else None,
            'prioridad': getattr(tramite_obj, 'prioridad', None) if tramite_obj is not None else None,
            'probabilidad': getattr(tramite_obj, 'probabilidad', None) if tramite_obj is not None else None,
            'fecha_registro': getattr(tramite_obj, 'fecha_registro', None) if tramite_obj is not None else None,
            'nombres': nombre_ciudadano,
            'estado': getattr(tramite_obj, 'estado', None) if tramite_obj is not None else None,
        }
        criticos.append(c)

    return render_template(
        "reportes.html",
        total_tramites=total_tramites,
        riesgo_alto=riesgo_alto,
        riesgo_medio=riesgo_medio,
        riesgo_bajo=riesgo_bajo,
        por_riesgo=por_riesgo,
        por_estado=por_estado,
        por_area=por_area,
        criticos=criticos,
    )


if __name__ == "__main__":
    inicializar_db()
    asegurar_modelo()
    app.run(debug=True)
