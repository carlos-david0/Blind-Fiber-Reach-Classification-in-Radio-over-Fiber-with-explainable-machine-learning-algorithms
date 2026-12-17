#!/usr/bin/env python3
"""Genera un informe PDF vectorial a partir de los CSV de resultados."""

from __future__ import annotations

import csv
import html
import math
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
RESULTS = PROJECT_ROOT / "Data" / "resultados"
OUTPUT = RESULTS / "Informe_graficas_Proyecto9.pdf"
IMAGE_DIR = RESULTS / "graficas_individuales"
W, H = 1122, 794  # A4 apaisado, viewBox en px
NAVY = "#17324D"
GREEN = "#197653"
TEAL = "#34889A"
ORANGE = "#E89A3C"
RED = "#C95F55"
PALE = "#F2F6F7"
MID = "#627485"
GRID = "#DCE4E8"
WHITE = "#FFFFFF"


def read_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Falta {path}. Este informe requiere los CSV del análisis histórico."
        )
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


class Page:
    def __init__(self, number: int, title: str, subtitle: str, total_pages: int = 7):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 {W} {H}">']
        self.rect(0, 0, W, H, WHITE)
        self.rect(0, 0, W, 12, GREEN)
        self.text(54, 52, "PACD · PROYECTO FINAL", 15, GREEN, bold=True, spacing=2)
        self.text(54, 101, title, 31, NAVY, bold=True)
        self.text(55, 132, subtitle, 15, MID)
        self.line(54, 153, W - 54, 153, GRID, 1)
        self.number = number
        self.total_pages = total_pages

    def rect(self, x, y, w, h, fill, rx=0, stroke="none", sw=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self, x1, y1, x2, y2, color=GRID, sw=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def circle(self, x, y, r, fill, stroke="none", sw=0):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x, y, value, size=14, color=NAVY, bold=False, anchor="start", spacing=0):
        weight = "700" if bold else "400"
        self.parts.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" letter-spacing="{spacing}">{esc(value)}</text>')

    def multiline(self, x, y, lines, size=14, color=NAVY, leading=21, bold=False):
        weight = "700" if bold else "400"
        spans = "".join(f'<tspan x="{x}" dy="{0 if i == 0 else leading}">{esc(line)}</tspan>' for i, line in enumerate(lines))
        self.parts.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{spans}</text>')

    def footer(self):
        self.line(54, 748, W - 54, 748, GRID, 1)
        self.text(54, 772, "Fuente: procesamiento de las capturas NPZ del manifiesto del Proyecto 9", 11, MID)
        self.text(W - 54, 772, f"{self.number} / {self.total_pages}", 11, MID, anchor="end")

    def svg(self) -> str:
        self.footer()
        return "\n".join(self.parts + ["</svg>"])


def title_block(page: Page, x: int, y: int, title: str, note: str = ""):
    page.text(x, y, title, 18, NAVY, bold=True)
    if note:
        page.text(x, y + 23, note, 12, MID)


def metric_card(page: Page, x: int, y: int, w: int, label: str, value: str, sub: str, color: str):
    page.rect(x, y, w, 94, PALE, rx=12)
    page.rect(x, y, 6, 94, color, rx=3)
    page.text(x + 19, y + 25, label.upper(), 11, MID, bold=True, spacing=1)
    page.text(x + 19, y + 61, value, 29, color, bold=True)
    page.text(x + 19, y + 81, sub, 11, MID)


def fnum(row: dict, key: str, default=0.0) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def render_page1(counts, source_summary, transfer_summary) -> str:
    p = Page(1, "Fuente óptica: invariancia en RoF", "Resultados del análisis DFB vs. USPL · características TSFEL por captura")
    n_total = sum(counts.values())
    best_source = max(source_summary, key=lambda r: fnum(r, "f1_macro_mean"))
    inv_best = max(transfer_summary, key=lambda r: fnum(r, "f1_macro_mean") if r["conjunto_features"] == "invariantes" else -1)
    metric_card(p, 54, 174, 235, "Capturas", f"{n_total}", "DFB y USPL · 4 distancias", GREEN)
    metric_card(p, 304, 174, 235, "Características", "238", "TSFEL estadístico, temporal y espectral", TEAL)
    metric_card(p, 554, 174, 235, "Fuente · mejor F1", f"{fnum(best_source, 'f1_macro_mean'):.2f}", f"{best_source['modelo']} · media de 5 folds", GREEN)
    metric_card(p, 804, 174, 264, "Transferencia · mejor F1", f"{fnum(inv_best, 'f1_macro_mean'):.2f}", f"{inv_best['origen_entrenamiento']} → {inv_best['origen_prueba']} · invariantes", ORANGE)

    title_block(p, 58, 320, "Capturas por distancia", "Cada barra representa una fuente; los NPZ tienen tamaños distintos.")
    base_y, chart_h, chart_x, chart_w = 644, 265, 112, 410
    max_count = max(counts.values())
    for tick in range(0, max_count + 1, 25):
        y = base_y - tick / max_count * chart_h
        p.line(chart_x, y, chart_x + chart_w, y, GRID, 1)
        p.text(chart_x - 11, y + 4, str(tick), 10, MID, anchor="end")
    distances = ["0", "2", "20", "40"]
    bar_w = 28
    for i, dist in enumerate(distances):
        gx = chart_x + 45 + i * 92
        for j, source in enumerate(["DFB", "USPL"]):
            value = counts.get((source, dist), 0)
            bh = value / max_count * chart_h
            x = gx + j * (bar_w + 5)
            p.rect(x, base_y - bh, bar_w, bh, GREEN if source == "DFB" else ORANGE, rx=4)
            p.text(x + bar_w / 2, base_y - bh - 7, str(value), 10, NAVY, anchor="middle")
        p.text(gx + 30, base_y + 24, f"{dist} km", 12, NAVY, anchor="middle")
    p.rect(chart_x + 84, 684, 12, 12, GREEN, rx=2)
    p.text(chart_x + 102, 695, "DFB", 11, MID)
    p.rect(chart_x + 158, 684, 12, 12, ORANGE, rx=2)
    p.text(chart_x + 176, 695, "USPL", 11, MID)

    title_block(p, 592, 320, "Clasificación de fuente", "F1 macro · promedio y desviación estándar entre folds.")
    bx, by, bw, bh = 646, 644, 397, 265
    for tick in [0, .25, .5, .75, 1.0]:
        y = by - tick * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 10, y + 4, f"{tick:.2f}", 10, MID, anchor="end")
    models = ["KNN", "DT", "SVM", "MLP", "XGBoost"]
    colors = {"KNN": TEAL, "DT": MID, "SVM": GREEN, "MLP": "#8773B5", "XGBoost": ORANGE}
    for i, name in enumerate(models):
        row = next(r for r in source_summary if r["modelo"] == name)
        val, err = fnum(row, "f1_macro_mean"), fnum(row, "f1_macro_std")
        x = bx + 22 + i * 74
        height = val * bh
        p.rect(x, by - height, 42, height, colors[name], rx=4)
        top = by - height
        p.line(x + 21, by - min(1, val + err) * bh, x + 21, by - max(0, val - err) * bh, NAVY, 2)
        p.line(x + 14, by - min(1, val + err) * bh, x + 28, by - min(1, val + err) * bh, NAVY, 2)
        p.line(x + 14, by - max(0, val - err) * bh, x + 28, by - max(0, val - err) * bh, NAVY, 2)
        p.text(x + 21, top - 10, f"{val:.2f}", 10, NAVY, bold=True, anchor="middle")
        p.text(x + 21, by + 20, name, 10, NAVY, anchor="middle")
    p.rect(54, 704, 505, 35, "#FFF8EC", rx=8)
    p.text(68, 727, "La clasificación mide asociación con la fuente; no prueba causalidad.", 12, NAVY)
    return p.svg()


def render_page2(predictions, per_distance) -> str:
    p = Page(2, "¿Se distinguen las fuentes?", "Predicciones out-of-fold del SVM, el modelo con mayor F1 macro promedio")
    model = "SVM"
    subset = [r for r in predictions if r["modelo"] == model]
    labels = ["DFB", "USPL"]
    matrix = Counter((r["fuente_real"], r["fuente_predicha"]) for r in subset)
    row_n = {label: sum(matrix[(label, pred)] for pred in labels) for label in labels}
    title_block(p, 74, 204, "Matriz de confusión normalizada", "Cada fila suma 100 %; se combinaron predicciones de los 5 folds externos.")
    x0, y0, cell = 214, 292, 170
    p.text(x0 + cell, y0 - 24, "Predicha", 13, MID, bold=True, anchor="middle")
    for j, label in enumerate(labels):
        p.text(x0 + (j + .5) * cell, y0 + 2, label, 15, NAVY, bold=True, anchor="middle")
    p.text(x0 - 42, y0 + cell + 8, "Real", 13, MID, bold=True, anchor="middle")
    for i, actual in enumerate(labels):
        p.text(x0 - 20, y0 + (i + .5) * cell + 5, actual, 15, NAVY, bold=True, anchor="end")
        for j, predicted in enumerate(labels):
            count = matrix[(actual, predicted)]
            ratio = count / row_n[actual] if row_n[actual] else 0
            fill = GREEN if i == j else "#F4D9D5"
            opacity = .16 + .74 * ratio if i == j else .35 + .35 * ratio
            p.parts.append(f'<rect x="{x0 + j*cell}" y="{y0 + i*cell}" width="{cell-5}" height="{cell-5}" rx="12" fill="{fill}" fill-opacity="{opacity:.2f}"/>')
            p.text(x0 + (j + .5) * cell - 2, y0 + (i + .5) * cell - 4, f"{ratio:.1%}", 26, NAVY, bold=True, anchor="middle")
            p.text(x0 + (j + .5) * cell - 2, y0 + (i + .5) * cell + 25, f"n={count}", 12, MID, anchor="middle")

    title_block(p, 650, 204, "F1 macro por distancia", "SVM · clasificación DFB/USPL sobre predicciones retenidas.")
    rows = {r["distancia_km"]: r for r in per_distance if r["modelo"] == "SVM"}
    distances = ["0", "2", "20", "40"]
    bx, by, bw, bh = 700, 632, 330, 300
    for tick in [0, .25, .5, .75, 1.0]:
        y = by - tick * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 10, y + 4, f"{tick:.2f}", 10, MID, anchor="end")
    for i, dist in enumerate(distances):
        row = rows.get(dist, {})
        val = fnum(row, "f1_macro")
        x = bx + 26 + i * 77
        hh = val * bh
        p.rect(x, by - hh, 44, hh, GREEN if val >= .7 else TEAL, rx=4)
        p.text(x + 22, by - hh - 10, f"{val:.2f}", 11, NAVY, bold=True, anchor="middle")
        p.text(x + 22, by + 20, f"{dist} km", 11, NAVY, anchor="middle")
    p.rect(73, 667, 978, 57, PALE, rx=10)
    p.text(91, 691, "Lectura", 12, GREEN, bold=True)
    p.text(91, 712, "El SVM separa las clases de forma moderada; los resultados cambian según distancia, así que conviene reportarlos por condición.", 13, NAVY)
    return p.svg()


def render_page3(transfer) -> str:
    p = Page(3, "¿Generalizan las features entre fuentes?", "Predicción de distancia entrenando con una fuente y probando en la otra")
    directions = [("DFB", "USPL"), ("USPL", "DFB")]
    models = ["KNN", "DT", "SVM", "MLP", "XGBoost"]
    palette = {"todas": TEAL, "invariantes": ORANGE}
    for panel, (train, test) in enumerate(directions):
        left = 67 + panel * 548
        title_block(p, left, 201, f"{train} → {test}", "F1 macro medio ± desviación estándar · 5 folds")
        x0, y0, chart_w, chart_h = left + 44, 640, 451, 350
        ymax = .65
        for tick in [0, .1, .2, .3, .4, .5, .6]:
            y = y0 - tick / ymax * chart_h
            p.line(x0, y, x0 + chart_w, y, GRID, 1)
            p.text(x0 - 10, y + 4, f"{tick:.1f}", 10, MID, anchor="end")
        random_y = y0 - .25 / ymax * chart_h
        p.line(x0, random_y, x0 + chart_w, random_y, RED, 2, "7 5")
        group_w = chart_w / len(models)
        for i, model in enumerate(models):
            for j, kind in enumerate(["todas", "invariantes"]):
                row = next((r for r in transfer if r["origen_entrenamiento"] == train and r["origen_prueba"] == test and r["modelo"] == model and r["conjunto_features"] == kind), None)
                if row is None:
                    continue
                val = fnum(row, "f1_macro_mean")
                err = fnum(row, "f1_macro_std")
                barw = 27
                x = x0 + i * group_w + 15 + j * (barw + 5)
                hh = val / ymax * chart_h
                p.rect(x, y0 - hh, barw, hh, palette[kind], rx=3)
                top, bottom = y0 - min(ymax, val + err) / ymax * chart_h, y0 - max(0, val - err) / ymax * chart_h
                p.line(x + barw/2, top, x + barw/2, bottom, NAVY, 1.5)
                p.line(x + barw/2 - 5, top, x + barw/2 + 5, top, NAVY, 1.5)
                p.line(x + barw/2 - 5, bottom, x + barw/2 + 5, bottom, NAVY, 1.5)
            p.text(x0 + i * group_w + group_w/2, y0 + 20, model, 10, NAVY, anchor="middle")
        p.text(x0 + chart_w - 2, random_y - 7, "azar 0,25", 10, RED, anchor="end")
    p.rect(177, 681, 12, 12, TEAL, rx=2)
    p.text(196, 692, "Todas las features", 11, MID)
    p.rect(338, 681, 12, 12, ORANGE, rx=2)
    p.text(357, 692, "Features invariantes", 11, MID)
    p.line(535, 687, 561, 687, RED, 2, "7 5")
    p.text(570, 692, "azar 4 clases", 11, MID)
    p.rect(67, 711, 987, 30, "#FFF8EC", rx=7)
    p.text(82, 731, "La selección de invariantes usa datos de calibración de ambos dominios dentro del entrenamiento; la prueba queda separada.", 11, NAVY)
    return p.svg()


def render_page4(ranking) -> str:
    p = Page(4, "Características menos y más dependientes de la fuente", "Diferencia estandarizada entre DFB y USPL, calculada por distancia")
    clean = [r for r in ranking if r.get("efecto_fuente_abs_estandarizado_mediana") not in (None, "")]
    clean.sort(key=lambda r: float(r["efecto_fuente_abs_estandarizado_mediana"]))
    low, high = clean[:12], clean[-12:][::-1]
    panels = [(70, low, "Menor diferencia observada", GREEN), (585, high, "Mayor diferencia observada", ORANGE)]
    for left, rows, title, color in panels:
        title_block(p, left, 202, title, "Mediana del efecto absoluto estandarizado en distancias comparables.")
        vals = [float(r["efecto_fuente_abs_estandarizado_mediana"]) for r in rows]
        maxv = max(vals) if max(vals) > 0 else 1
        label_w, bx, bw = 294, left + 306, 177
        ystart, step = 278, 30
        for i, (row, val) in enumerate(zip(rows, vals)):
            y = ystart + i * step
            name = row["feature"]
            if len(name) > 43:
                name = name[:40] + "…"
            p.text(left, y + 15, name, 10, NAVY)
            p.rect(bx, y, bw, 16, PALE, rx=4)
            p.rect(bx, y, max(1, bw * val / maxv), 16, color, rx=4)
            p.text(bx + bw + 8, y + 13, f"{val:.2g}", 10, MID)
    p.rect(70, 668, 981, 64, PALE, rx=10)
    p.text(88, 692, "Cómo leerlo", 12, GREEN, bold=True)
    p.text(88, 714, "Efectos cercanos a 0 indican distribuciones más parecidas en este dataset; no demuestran invariancia causal ni garantizan predicción útil.", 12, NAVY)
    p.text(88, 730, "OSNR no es comparable directamente entre las bases, y las condiciones de adquisición podrían explicar parte del efecto de fuente.", 11, MID)
    return p.svg()


def render_page5(importance) -> str:
    p = Page(5, "Interpretabilidad del modelo XGBoost", "SHAP y permutation importance calculados sobre folds externos retenidos")
    shap_rows = sorted(importance, key=lambda r: fnum(r, "shap_mean_abs_mean"), reverse=True)[:10]
    perm_rows = sorted(importance, key=lambda r: fnum(r, "permutation_f1_drop_mean"), reverse=True)[:10]
    panels = [(64, shap_rows, "SHAP · |valor medio absoluto|", GREEN, "shap_mean_abs_mean"),
              (585, perm_rows, "Permutation · caída media de F1", ORANGE, "permutation_f1_drop_mean")]
    for left, rows, title, color, metric in panels:
        title_block(p, left, 205, title, "Promedio de importancia a través de los folds.")
        values = [fnum(r, metric) for r in rows]
        maxv = max(values) if values and max(values) > 0 else 1
        bx, bw, y0, step = left + 305, 154, 278, 34
        for i, (row, value) in enumerate(zip(rows, values)):
            y = y0 + i * step
            name = row["feature"].replace("statistical__", "stat·").replace("temporal__", "temp·").replace("spectral__", "spec·")
            if len(name) > 41: name = name[:38] + "…"
            p.text(left, y + 15, name, 10, NAVY)
            p.rect(bx, y, bw, 17, PALE, rx=4)
            p.rect(bx, y, max(1, bw * max(0, value) / maxv), 17, color, rx=4)
            p.text(bx + bw + 7, y + 14, f"{value:.3g}", 10, MID)
    p.rect(65, 666, 985, 67, PALE, rx=10)
    p.text(83, 690, "Interpretación", 12, GREEN, bold=True)
    p.text(83, 711, "SHAP resume cuánto aporta cada característica a las predicciones de XGBoost; permutation mide cuánto cae F1 al alterar una característica.", 11, NAVY)
    p.text(83, 728, "Ambas importancias son globales; SHAP absoluto no indica dirección. Se calcularon sobre los folds de prueba, no sobre el entrenamiento.", 10, MID)
    return p.svg()


def render_page6_windows(summary) -> str:
    p = Page(6, "Sensibilidad al tamaño de ventana", "Comparación con folds y grupos constantes; modelos con parámetros fijos para aislar el efecto de N")
    source = [r for r in summary if r["tarea"] == "clasificacion_fuente"]
    source_models = ["KNN", "DT", "SVM", "MLP", "XGBoost"]
    colors = {"KNN": TEAL, "DT": MID, "SVM": GREEN, "MLP": "#8773B5", "XGBoost": ORANGE}
    directions = [r for r in summary if r["tarea"] == "transferencia_distancia"
                  and r["modelo"] == "XGBoost"]
    for panel, left in enumerate([65, 585]):
        if panel == 0:
            title_block(p, left, 203, "Fuente DFB / USPL", "F1 macro medio por modelo")
            rows = source
            series = [(m, [r for r in rows if r["modelo"] == m], colors[m]) for m in source_models]
            metric, ymax = "f1_macro_mean", 1.0
        else:
            title_block(p, left, 203, "Transferencia de distancia · XGBoost", "F1 macro medio · todo vs. invariantes")
            series = []
            for train, test, kind, color in [
                ("DFB", "USPL", "todas", TEAL), ("DFB", "USPL", "invariantes", GREEN),
                ("USPL", "DFB", "todas", ORANGE), ("USPL", "DFB", "invariantes", "#8773B5")]:
                matched = [r for r in directions if r.get("origen_entrenamiento") == train
                           and r.get("origen_prueba") == test and r.get("conjunto_features") == kind]
                series.append((f"{train}→{test} {kind}", matched, color))
            metric, ymax = "f1_macro_mean", .65
        bx, by, bw, bh = left + 45, 635, 435, 350
        for tick in ([0, .2, .4, .6, .8, 1.0] if panel == 0 else [0, .1, .2, .3, .4, .5, .6]):
            y = by - tick / ymax * bh
            p.line(bx, y, bx + bw, y, GRID, 1)
            p.text(bx - 9, y + 4, f"{tick:.1f}", 10, MID, anchor="end")
        if panel == 1:
            p.line(bx, by - .25 / ymax * bh, bx + bw, by - .25 / ymax * bh, RED, 1.5, "7 5")
        sizes = sorted({int(fnum(r, "window_samples")) for _, rows, _ in series for r in rows})
        if not sizes:
            continue
        xs = {n: bx + 25 + i * (bw - 50) / max(1, len(sizes)-1) for i, n in enumerate(sizes)}
        for name, rows, color in series:
            rows = sorted(rows, key=lambda r: int(fnum(r, "window_samples")))
            points = []
            for row in rows:
                x = xs[int(fnum(row, "window_samples"))]
                value = fnum(row, metric)
                y = by - value / ymax * bh
                points.append((x, y))
                p.circle(x, y, 4, color)
            if len(points) > 1:
                coords = " ".join(f"{x},{y}" for x,y in points)
                p.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for n in sizes:
                p.text(xs[n], by + 20, str(n), 9, NAVY, anchor="middle")
        p.text(bx + bw/2, by + 42, "Muestras por ventana", 10, MID, anchor="middle")
        # Compact legend beneath each panel.
        legend_y = 698
        if panel == 0:
            entries = [(m, colors[m]) for m in source_models]
        else:
            entries = [("DFB→USPL todas", TEAL), ("DFB→USPL inv.", GREEN),
                       ("USPL→DFB todas", ORANGE), ("USPL→DFB inv.", "#8773B5")]
        for i, (label, color) in enumerate(entries):
            col, row = i % 3, i // 3
            xx, yy = left + col * 158, legend_y + row * 19
            p.line(xx, yy, xx + 18, yy, color, 3)
            p.text(xx + 24, yy + 4, label, 9, MID)
    p.rect(66, 727, 989, 20, PALE, rx=5)
    p.text(78, 741, "En este barrido no se vuelve a optimizar cada tamaño: así se observa la sensibilidad con una configuración fija.", 10, NAVY)
    return p.svg()


def render_page7_jaccard(jaccard) -> str:
    p = Page(7, "Concordancia entre SHAP y permutation", "Índice de Jaccard entre las k características mejor clasificadas por cada método")
    bx, by, bw, bh = 145, 642, 845, 390
    for tick in [0, .2, .4, .6, .8, 1.0]:
        y = by - tick * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 14, y + 5, f"{tick:.1f}", 12, MID, anchor="end")
    rows = sorted(jaccard, key=lambda r: int(fnum(r, "k")))
    xs = {int(fnum(r,"k")): bx + 30 + i * (bw - 60) / max(1, len(rows)-1) for i,r in enumerate(rows)}
    points = []
    for row in rows:
        k, value, err = int(fnum(row,"k")), fnum(row,"jaccard_mean"), fnum(row,"jaccard_std")
        x, y = xs[k], by - value * bh
        points.append((x,y))
        p.circle(x, y, 6, GREEN)
        hi, lo = min(1,value+err), max(0,value-err)
        p.line(x,y - (hi-value)*bh,x,y + (value-lo)*bh,NAVY,1.5)
        p.text(x, by + 27, f"k={k}", 12, NAVY, anchor="middle")
        p.text(x, y - 13, f"{value:.2f}", 11, NAVY, bold=True, anchor="middle")
    if len(points)>1:
        coords = " ".join(f"{x},{y}" for x,y in points)
        p.parts.append(f'<polyline points="{coords}" fill="none" stroke="{GREEN}" stroke-width="3"/>')
    p.rect(67, 696, 987, 48, PALE, rx=8)
    p.text(83, 718, "J = |A ∩ B| / |A ∪ B|", 13, GREEN, bold=True)
    p.text(280, 718, "0 = sin coincidencia; 1 = mismo top‑k. La media y desviación se calculan entre folds externos.", 11, NAVY)
    p.text(83, 737, "El top‑k se ordena por |SHAP| medio y por caída media de F1 bajo permutación.", 10, MID)
    return p.svg()


def standalone(title: str, subtitle: str, number: int) -> Page:
    return Page(number, title, subtitle, total_pages=13)


def plot_counts(features) -> str:
    p = standalone("Capturas por distancia", "Número de capturas NPZ procesadas · una fila por captura", 1)
    counts = Counter((r["fuente"], str(int(float(r["distancia_km"])))) for r in features)
    distances, max_count = ["0", "2", "20", "40"], 120
    bx, by, bw, bh = 153, 647, 840, 390
    for tick in range(0, max_count + 1, 20):
        y = by - tick / max_count * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 14, y + 5, str(tick), 13, MID, anchor="end")
    group_w = bw / 4
    for i, distance in enumerate(distances):
        center = bx + group_w * (i + .5)
        for j, source in enumerate(["DFB", "USPL"]):
            value = counts[(source, distance)]
            height = value / max_count * bh
            x = center + (j - .5) * 68
            color = GREEN if source == "DFB" else ORANGE
            p.rect(x, by - height, 54, height, color, rx=5)
            p.text(x + 27, by - height - 10, str(value), 13, NAVY, bold=True, anchor="middle")
        p.text(center, by + 28, f"{distance} km", 14, NAVY, anchor="middle")
    p.rect(432, 704, 16, 16, GREEN, rx=3); p.text(456, 718, "DFB", 13, MID)
    p.rect(528, 704, 16, 16, ORANGE, rx=3); p.text(552, 718, "USPL", 13, MID)
    return p.svg()


def plot_source_f1(source_summary) -> str:
    p = standalone("Clasificación de la fuente", "F1 macro medio ± desviación estándar · validación anidada agrupada", 2)
    bx, by, bw, bh = 135, 644, 865, 420
    for tick in [0, .2, .4, .6, .8, 1.0]:
        y = by - tick * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 14, y + 5, f"{tick:.1f}", 13, MID, anchor="end")
    models = ["KNN", "DT", "SVM", "MLP", "XGBoost"]
    colors = {"KNN": TEAL, "DT": MID, "SVM": GREEN, "MLP": "#8773B5", "XGBoost": ORANGE}
    gap = bw / len(models)
    for i, name in enumerate(models):
        row = next(r for r in source_summary if r["modelo"] == name)
        value, err = fnum(row, "f1_macro_mean"), fnum(row, "f1_macro_std")
        x = bx + gap * (i + .5) - 35
        height = value * bh
        p.rect(x, by - height, 70, height, colors[name], rx=5)
        hi, lo = min(1, value + err), max(0, value - err)
        p.line(x + 35, by - hi * bh, x + 35, by - lo * bh, NAVY, 2)
        p.line(x + 26, by - hi * bh, x + 44, by - hi * bh, NAVY, 2)
        p.line(x + 26, by - lo * bh, x + 44, by - lo * bh, NAVY, 2)
        p.text(x + 35, by - height - 14, f"{value:.2f}", 14, NAVY, bold=True, anchor="middle")
        p.text(x + 35, by + 28, name, 13, NAVY, anchor="middle")
    return p.svg()


def plot_confusion(predictions) -> str:
    p = standalone("Matriz de confusión · SVM", "Predicciones out-of-fold combinadas · porcentajes normalizados por clase real", 3)
    subset = [r for r in predictions if r["modelo"] == "SVM"]
    labels = ["DFB", "USPL"]
    matrix = Counter((r["fuente_real"], r["fuente_predicha"]) for r in subset)
    row_n = {label: sum(matrix[(label, pred)] for pred in labels) for label in labels}
    x0, y0, cell = 331, 283, 224
    p.text(x0 + cell, y0 - 37, "Predicha", 15, MID, bold=True, anchor="middle")
    p.text(x0 - 93, y0 + cell + 10, "Real", 15, MID, bold=True, anchor="middle")
    for j, label in enumerate(labels): p.text(x0 + (j + .5) * cell, y0 - 7, label, 16, NAVY, bold=True, anchor="middle")
    for i, actual in enumerate(labels):
        p.text(x0 - 22, y0 + (i + .5) * cell + 5, actual, 16, NAVY, bold=True, anchor="end")
        for j, predicted in enumerate(labels):
            n = matrix[(actual, predicted)]
            ratio = n / row_n[actual] if row_n[actual] else 0
            fill = GREEN if i == j else RED
            opacity = .18 + .70 * ratio
            p.parts.append(f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="{cell-8}" height="{cell-8}" rx="14" fill="{fill}" fill-opacity="{opacity:.2f}"/>')
            p.text(x0 + (j + .5) * cell - 4, y0 + (i + .5) * cell - 7, f"{ratio:.1%}", 34, NAVY, bold=True, anchor="middle")
            p.text(x0 + (j + .5) * cell - 4, y0 + (i + .5) * cell + 31, f"n = {n}", 15, MID, anchor="middle")
    return p.svg()


def plot_source_by_distance(per_distance) -> str:
    p = standalone("Clasificación de fuente por distancia", "F1 macro del SVM en predicciones retenidas", 4)
    rows = {r["distancia_km"]: r for r in per_distance if r["modelo"] == "SVM"}
    bx, by, bw, bh = 135, 644, 865, 420
    for tick in [0, .2, .4, .6, .8, 1.0]:
        y = by - tick * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 14, y + 5, f"{tick:.1f}", 13, MID, anchor="end")
    for i, distance in enumerate(["0", "2", "20", "40"]):
        value = fnum(rows.get(distance, {}), "f1_macro")
        x = bx + 70 + i * 195
        height = value * bh
        p.rect(x, by - height, 90, height, GREEN, rx=6)
        p.text(x + 45, by - height - 13, f"{value:.2f}", 15, NAVY, bold=True, anchor="middle")
        p.text(x + 45, by + 28, f"{distance} km", 14, NAVY, anchor="middle")
    return p.svg()


def plot_transfer_direction(transfer, train: str, test: str, number: int) -> str:
    p = standalone(f"Transferencia de distancia · {train} → {test}", "F1 macro medio ± desviación estándar · cinco folds agrupados", number)
    rows = [r for r in transfer if r["origen_entrenamiento"] == train and r["origen_prueba"] == test]
    bx, by, bw, bh, ymax = 135, 644, 865, 420, .65
    for tick in [0, .1, .2, .3, .4, .5, .6]:
        y = by - tick / ymax * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 14, y + 5, f"{tick:.1f}", 13, MID, anchor="end")
    p.line(bx, by - .25 / ymax * bh, bx + bw, by - .25 / ymax * bh, RED, 2, "8 6")
    models = ["KNN", "DT", "SVM", "MLP", "XGBoost"]
    group_w = bw / len(models)
    for i, model in enumerate(models):
        for j, kind in enumerate(["todas", "invariantes"]):
            row = next(r for r in rows if r["modelo"] == model and r["conjunto_features"] == kind)
            value, err = fnum(row, "f1_macro_mean"), fnum(row, "f1_macro_std")
            x, barw = bx + i * group_w + 24 + j * 43, 34
            p.rect(x, by - value / ymax * bh, barw, value / ymax * bh, TEAL if kind == "todas" else ORANGE, rx=4)
            hi, lo = min(ymax, value + err), max(0, value - err)
            p.line(x + barw/2, by - hi/ymax*bh, x + barw/2, by - lo/ymax*bh, NAVY, 2)
            p.line(x + barw/2 - 5, by - hi/ymax*bh, x + barw/2 + 5, by - hi/ymax*bh, NAVY, 2)
            p.line(x + barw/2 - 5, by - lo/ymax*bh, x + barw/2 + 5, by - lo/ymax*bh, NAVY, 2)
        p.text(bx + i * group_w + group_w/2, by + 28, model, 12, NAVY, anchor="middle")
    p.rect(350, 704, 15, 15, TEAL, rx=3); p.text(374, 717, "Todas", 13, MID)
    p.rect(455, 704, 15, 15, ORANGE, rx=3); p.text(479, 717, "Invariantes", 13, MID)
    p.line(610, 712, 638, 712, RED, 2, "8 6"); p.text(648, 717, "Azar (4 clases = 0,25)", 13, MID)
    return p.svg()


def plot_feature_rank(ranking, most_invariant: bool, number: int) -> str:
    label = "Menor" if most_invariant else "Mayor"
    title = f"Features con {label.lower()} dependencia observada de la fuente"
    p = standalone(title, "Mediana de la diferencia estandarizada DFB–USPL, condicionada por distancia", number)
    clean = [r for r in ranking if r.get("efecto_fuente_abs_estandarizado_mediana") not in (None, "")]
    clean.sort(key=lambda r: float(r["efecto_fuente_abs_estandarizado_mediana"]), reverse=not most_invariant)
    rows = clean[:16]
    values = [float(r["efecto_fuente_abs_estandarizado_mediana"]) for r in rows]
    maxv = max(values) if max(values) > 0 else 1
    left, label_w, bx, bw, y0, step = 70, 510, 600, 350, 249, 27
    color = GREEN if most_invariant else ORANGE
    for i, (row, value) in enumerate(zip(rows, values)):
        y = y0 + i * step
        name = row["feature"]
        if len(name) > 75:
            name = name[:72] + "…"
        p.text(left, y + 15, name, 12, NAVY)
        p.rect(bx, y, bw, 16, PALE, rx=4)
        p.rect(bx, y, max(1, bw * value / maxv), 16, color, rx=4)
        p.text(bx + bw + 12, y + 14, f"{value:.3g}", 12, MID)
    return p.svg()


def plot_shap_permutation(importance, metric: str, title: str, number: int) -> str:
    is_shap = metric == "shap_mean_abs_mean"
    subtitle = ("Media de |SHAP| en los folds externos · magnitud, sin dirección" if is_shap
                else "Caída media de F1 macro al permutar la característica en los folds externos")
    p = standalone(title, subtitle, number)
    rows = sorted(importance, key=lambda r: fnum(r, metric), reverse=True)[:18]
    values = [fnum(r, metric) for r in rows]
    maxv = max(values) if values and max(values) > 0 else 1
    left, bx, bw, y0, step = 65, 600, 360, 235, 26
    color = GREEN if is_shap else ORANGE
    for i, (row, value) in enumerate(zip(rows, values)):
        y = y0 + i * step
        name = row["feature"]
        if len(name) > 75: name = name[:72] + "…"
        p.text(left, y + 15, name, 11, NAVY)
        p.rect(bx, y, bw, 16, PALE, rx=4)
        p.rect(bx, y, max(1, bw * max(0, value) / maxv), 16, color, rx=4)
        p.text(bx + bw + 10, y + 13, f"{value:.3g}", 11, MID)
    return p.svg()


def plot_source_window_sensitivity(summary) -> str:
    p = standalone("F1 de clasificación según ventana", "Comparación de tamaños con los mismos folds · parámetros de modelos fijos", 11)
    rows = [r for r in summary if r["tarea"] == "clasificacion_fuente"]
    models = ["KNN", "DT", "SVM", "MLP", "XGBoost"]
    colors = {"KNN": TEAL, "DT": MID, "SVM": GREEN, "MLP": "#8773B5", "XGBoost": ORANGE}
    sizes = sorted({int(fnum(r, "window_samples")) for r in rows})
    bx, by, bw, bh = 135, 642, 865, 390
    for tick in [0, .2, .4, .6, .8, 1.0]:
        y = by - tick * bh
        p.line(bx, y, bx + bw, y, GRID, 1)
        p.text(bx - 12, y + 4, f"{tick:.1f}", 11, MID, anchor="end")
    xs = {n: bx + 25 + i * (bw - 50) / max(1, len(sizes)-1) for i,n in enumerate(sizes)}
    for model in models:
        model_rows = sorted([r for r in rows if r["modelo"] == model], key=lambda r: int(fnum(r,"window_samples")))
        points=[]
        for row in model_rows:
            x,y=xs[int(fnum(row,"window_samples"))],by-fnum(row,"f1_macro_mean")*bh
            points.append((x,y)); p.circle(x,y,5,colors[model])
            err=fnum(row,"f1_macro_std")
            p.line(x,y-err*bh,x,y+err*bh,colors[model],1.2)
        if len(points)>1:
            coords=" ".join(f"{x},{y}" for x,y in points)
            p.parts.append(f'<polyline points="{coords}" fill="none" stroke="{colors[model]}" stroke-width="2.5"/>')
    for n,x in xs.items(): p.text(x,by+22,str(n),11,NAVY,anchor="middle")
    p.text(bx+bw/2,by+43,"Muestras por ventana",11,MID,anchor="middle")
    for i,model in enumerate(models):
        xx,yy=220+(i%3)*190,704+(i//3)*20
        p.line(xx,yy,xx+21,yy,colors[model],3);p.text(xx+27,yy+4,model,10,MID)
    return p.svg()


def plot_transfer_window_sensitivity(summary) -> str:
    p = standalone("Transferencia según ventana · XGBoost", "F1 macro para predicción de distancia · parámetros fijos", 12)
    rows = [r for r in summary if r["tarea"] == "transferencia_distancia" and r["modelo"] == "XGBoost"]
    configs=[("DFB","USPL","todas","#34889A"),("DFB","USPL","invariantes",GREEN),
             ("USPL","DFB","todas",ORANGE),("USPL","DFB","invariantes","#8773B5")]
    sizes=sorted({int(fnum(r,"window_samples")) for r in rows})
    bx,by,bw,bh,ymax=135,642,865,390,.65
    for tick in [0,.1,.2,.3,.4,.5,.6]:
        y=by-tick/ymax*bh;p.line(bx,y,bx+bw,y,GRID,1);p.text(bx-12,y+4,f"{tick:.1f}",11,MID,anchor="end")
    p.line(bx,by-.25/ymax*bh,bx+bw,by-.25/ymax*bh,RED,1.5,"8 6")
    xs={n:bx+25+i*(bw-50)/max(1,len(sizes)-1) for i,n in enumerate(sizes)}
    for train,test,kind,color in configs:
        series=sorted([r for r in rows if r.get("origen_entrenamiento")==train and r.get("origen_prueba")==test and r["conjunto_features"]==kind],key=lambda r:int(fnum(r,"window_samples")))
        points=[]
        for row in series:
            x,y=xs[int(fnum(row,"window_samples"))],by-fnum(row,"f1_macro_mean")/ymax*bh
            points.append((x,y));p.circle(x,y,5,color)
            err=fnum(row,"f1_macro_std")
            p.line(x,y-min(err/ymax*bh,y),x,y+err/ymax*bh,color,1.2)
        if len(points)>1:
            coords=" ".join(f"{x},{y}" for x,y in points)
            p.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for n,x in xs.items():p.text(x,by+22,str(n),11,NAVY,anchor="middle")
    p.text(bx+bw/2,by+43,"Muestras por ventana",11,MID,anchor="middle")
    entries=[("DFB→USPL todas","#34889A"),("DFB→USPL invariantes",GREEN),("USPL→DFB todas",ORANGE),("USPL→DFB invariantes","#8773B5")]
    for i,(label,color) in enumerate(entries):
        xx,yy=200+(i%2)*310,697+(i//2)*21
        p.line(xx,yy,xx+20,yy,color,3);p.text(xx+26,yy+4,label,10,MID)
    p.line(805,706,829,706,RED,1.5,"8 6");p.text(836,710,"azar = 0,25",9,MID)
    return p.svg()


def plot_jaccard(jaccard) -> str:
    p = standalone("Jaccard · coincidencia de rankings", "Intersección entre los top‑k de SHAP y permutation importance, fold a fold", 13)
    rows=sorted(jaccard,key=lambda r:int(fnum(r,"k")))
    bx,by,bw,bh=145,642,845,390
    for tick in [0,.2,.4,.6,.8,1.0]:
        y=by-tick*bh;p.line(bx,y,bx+bw,y,GRID,1);p.text(bx-12,y+4,f"{tick:.1f}",11,MID,anchor="end")
    xs={int(fnum(r,"k")):bx+30+i*(bw-60)/max(1,len(rows)-1) for i,r in enumerate(rows)}
    points=[]
    for row in rows:
        k=int(fnum(row,"k"));v=fnum(row,"jaccard_mean");err=fnum(row,"jaccard_std")
        x,y=xs[k],by-v*bh;points.append((x,y));p.circle(x,y,6,GREEN)
        p.line(x,y-min(err*bh,y),x,y+min(err*bh,by-y),NAVY,1.5)
        p.text(x,y-13,f"{v:.2f}",11,NAVY,bold=True,anchor="middle")
        p.text(x,by+24,f"k={k}",11,NAVY,anchor="middle")
    if len(points)>1:
        coords=" ".join(f"{x},{y}" for x,y in points)
        p.parts.append(f'<polyline points="{coords}" fill="none" stroke="{GREEN}" stroke-width="3"/>')
    p.rect(73,697,978,47,PALE,rx=8)
    p.text(89,718,"J = |A∩B| / |A∪B|",13,GREEN,bold=True)
    p.text(254,718,"0 = sin coincidencia; 1 = mismos elementos en los dos top‑k.",12,NAVY)
    p.text(89,737,"Se promedian los folds externos; las desviaciones se guardan en jaccard_shap_permutation_resumen.csv.",10,MID)
    return p.svg()


def save_individual_images(pages: list[str]) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    names = ["01_capturas_por_distancia", "02_f1_clasificacion_fuente",
             "03_matriz_confusion_svm", "04_f1_fuente_por_distancia_svm",
             "05_transferencia_dfb_a_uspl", "06_transferencia_uspl_a_dfb",
             "07_features_menos_dependientes", "08_features_mas_dependientes",
             "09_importancia_shap_xgboost", "10_permutation_importance_xgboost",
             "11_f1_por_tamano_ventana", "12_transferencia_por_tamano_ventana",
             "13_jaccard_shap_permutation"]
    for name, svg in zip(names, pages):
        svg_path, png_path = IMAGE_DIR / f"{name}.svg", IMAGE_DIR / f"{name}.png"
        svg_path.write_text(svg, encoding="utf-8")
        subprocess.run(["rsvg-convert", "-w", "1600", "-h", "1132", "-o", str(png_path), str(svg_path)], check=True)
    paper_figures = HERE.parents[1] / "TEX" / "figures"
    paper_figures.mkdir(parents=True, exist_ok=True)
    for name in ("01_capturas_por_distancia", "03_matriz_confusion_svm"):
        svg_path = IMAGE_DIR / f"{name}.svg"
        shutil.copyfile(svg_path, paper_figures / f"{name}.svg")
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o",
             str(paper_figures / f"{name}.pdf"), str(svg_path)],
            check=True,
        )


def main() -> None:
    for command in ("rsvg-convert", "pdfunite"):
        if not shutil.which(command):
            raise RuntimeError(f"Se requiere el ejecutable del sistema '{command}'.")
    features = read_csv("features.csv")
    source_summary = read_csv("clasificacion_fuente_resumen.csv")
    predictions = read_csv("clasificacion_fuente_predicciones.csv")
    per_distance = read_csv("clasificacion_fuente_por_distancia.csv")
    transfer = read_csv("transferencia_distancia_resumen.csv")
    ranking = read_csv("ranking_invariancia_descriptivo.csv")
    importance = read_csv("importancia_xgboost_shap_permutation.csv")
    jaccard = read_csv("jaccard_shap_permutation_resumen.csv")
    window_summary = read_csv("ventanas/resultados_ventanas_resumen.csv")
    counts = Counter((r["fuente"], str(int(float(r["distancia_km"])))) for r in features)
    pages = [
        render_page1(counts, source_summary, transfer),
        render_page2(predictions, per_distance),
        render_page3(transfer),
        render_page4(ranking),
        render_page5(importance),
        render_page6_windows(window_summary),
        render_page7_jaccard(jaccard),
    ]
    individual_pages = [
        plot_counts(features), plot_source_f1(source_summary),
        plot_confusion(predictions), plot_source_by_distance(per_distance),
        plot_transfer_direction(transfer, "DFB", "USPL", 5),
        plot_transfer_direction(transfer, "USPL", "DFB", 6),
        plot_feature_rank(ranking, True, 7), plot_feature_rank(ranking, False, 8),
        plot_shap_permutation(importance, "shap_mean_abs_mean", "Importancia SHAP · XGBoost", 9),
        plot_shap_permutation(importance, "permutation_f1_drop_mean", "Permutation importance · XGBoost", 10),
        plot_source_window_sensitivity(window_summary),
        plot_transfer_window_sensitivity(window_summary),
        plot_jaccard(jaccard),
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_individual_images(individual_pages)
    with tempfile.TemporaryDirectory(prefix="p9_pdf_") as tmp:
        tmp_path = Path(tmp)
        pdf_pages = []
        for i, svg in enumerate(pages, start=1):
            svg_path, pdf_path = tmp_path / f"page_{i}.svg", tmp_path / f"page_{i}.pdf"
            svg_path.write_text(svg, encoding="utf-8")
            subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
            pdf_pages.append(str(pdf_path))
        subprocess.run(["pdfunite", *pdf_pages, str(OUTPUT)], check=True)
    print(f"PDF creado: {OUTPUT}")
    print(f"{len(individual_pages)} PNG y sus SVG vectoriales guardados en: {IMAGE_DIR}")


if __name__ == "__main__":
    main()
