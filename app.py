import tempfile
import os
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

from estadistica import (
    cargar_y_limpiar, descriptivos, descriptivos_ordinales,
    frecuencias, tabla_sturges, detectar_atipicos,
    correlaciones, chi_cuadrado, generar_graficos, interpretar,
)

app = Flask(__name__)
app.secret_key = "cambia_esta_clave"

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


def _tabla_html(df, index=False):
    return df.to_html(classes="table table-sm table-striped table-hover align-middle",
                      border=0, index=index, justify="left", escape=False)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analizar", methods=["POST"])
def analizar():
    archivo = request.files.get("archivo")
    if not archivo or archivo.filename == "":
        flash("Debes seleccionar un archivo .xlsx")
        return redirect(url_for("index"))

    if not archivo.filename.lower().endswith(".xlsx"):
        flash("Solo se aceptan archivos .xlsx")
        return redirect(url_for("index"))

    try:
        # Leemos el archivo directamente en memoria (evita problemas de disco en Render)
        file_stream = io.BytesIO(archivo.read())
        
        # Pasamos el stream a la función de limpieza
        df = cargar_y_limpiar(file_stream)
    except Exception as e:
        flash(f"Error al procesar el archivo: {e}")
        return redirect(url_for("index"))

    if df.empty:
        flash("El archivo no contiene registros válidos después de la limpieza.")
        return redirect(url_for("index"))

    # --- A partir de aquí todo queda igual ---
    desc = descriptivos(df)
    desc_ord = descriptivos_ordinales(df)
    frec_campus = frecuencias(df, "Campus")
    frec_sexo = frecuencias(df, "sexo")
    frec_media = frecuencias(df, "mediateca")
    frec_colec = frecuencias(df, "colecciones_especiales")
    frec_modulo = frecuencias(df, "modulo_servicios")
    frec_espacios = frecuencias(df, "espacios_comunes")

    sturges_edad = tabla_sturges(df, "edad")
    sturges_fisicos = tabla_sturges(df, "fisicos")
    sturges_digitales = tabla_sturges(df, "digitales")

    atipicos_edad = detectar_atipicos(df, "edad")
    atipicos_fisicos = detectar_atipicos(df, "fisicos")
    atipicos_digitales = detectar_atipicos(df, "digitales")

    pearson, spearman = correlaciones(df)
    chi = chi_cuadrado(df)
    graficos = generar_graficos(df)
    textos = interpretar(df, desc, chi, atipicos_edad)

    contexto = {
        "n": len(df),
        "desc_html": _tabla_html(desc),
        "desc_ord_html": _tabla_html(desc_ord),
        "frec_campus_html": _tabla_html(frec_campus),
        "frec_sexo_html": _tabla_html(frec_sexo),
        "frec_media_html": _tabla_html(frec_media),
        "frec_colec_html": _tabla_html(frec_colec),
        "frec_modulo_html": _tabla_html(frec_modulo),
        "frec_espacios_html": _tabla_html(frec_espacios),
        "sturges_edad_html": _tabla_html(sturges_edad),
        "sturges_fisicos_html": _tabla_html(sturges_fisicos),
        "sturges_digitales_html": _tabla_html(sturges_digitales),
        "atipicos_edad": atipicos_edad,
        "atipicos_fisicos": atipicos_fisicos,
        "atipicos_digitales": atipicos_digitales,
        "pearson_html": _tabla_html(pearson.reset_index().rename(columns={"index": "Variable"})),
        "spearman_html": _tabla_html(spearman.reset_index().rename(columns={"index": "Variable"})),
        "chi": chi,
        "chi_tabla_html": _tabla_html(chi["tabla"]),
        "graficos": graficos,
        "textos": textos,
    }
    return render_template("resultados.html", **contexto)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
