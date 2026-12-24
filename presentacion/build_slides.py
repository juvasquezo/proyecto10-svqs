"""Genera presentacion/presentacion.pptx (10 min)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
EQ = os.path.join(HERE, "eq")
os.makedirs(EQ, exist_ok=True)

INK = RGBColor(0x1B, 0x1F, 0x3B)      # índigo profundo (dominante)
TEAL = RGBColor(0x0E, 0x9F, 0x9A)     # acento principal
AMBER = RGBColor(0xE0, 0xA1, 0x00)    # acento (estados aleatorios)
CORAL = RGBColor(0xD6, 0x45, 0x3D)    # alerta
MUTED = RGBColor(0x5B, 0x61, 0x7A)
LIGHT = RGBColor(0xEE, 0xF1, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def eq_png(name, tex, size=26, color="#1B1F3B"):
    path = os.path.join(EQ, name + ".png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=size, color=color)
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str o lista de párrafos; cada párrafo str o lista de (texto, dict)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(8)
        segs = p if isinstance(p, list) else [(p, {})]
        for t, o in segs:
            r = para.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=17, color=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    for i, it in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(10)
        segs = it if isinstance(it, list) else [(it, {})]
        first = True
        for t, o in segs:
            r = para.add_run()
            r.text = ("•  " if first else "") + t
            first = False
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.name = BODY
            r.font.color.rgb = o.get("color", color)
    return tb


def title(slide, t, color=INK, sub=None):
    text(slide, 0.6, 0.38, W - 1.2, 0.8, t, size=32, color=color, font=HEAD, bold=True,
         name="Título")
    if sub:
        text(slide, 0.6, 1.08, W - 1.2, 0.5, sub, size=16, color=MUTED, name="Subtítulo")


def image(slide, path, x, y, w, h, align="center"):
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    px = x + (w - pw) / 2 if align == "center" else x
    return slide.shapes.add_picture(path, Inches(px), Inches(y + (h - ph) / 2),
                                    Inches(pw), Inches(ph))


def card(slide, x, y, w, h, big, label, color=TEAL, fill=LIGHT, big_size=40):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    text(slide, x + 0.25, y + 0.18, w - 0.5, h * 0.5, big, size=big_size, color=color,
         font=HEAD, bold=True)
    text(slide, x + 0.25, y + h * 0.55, w - 0.5, h * 0.42, label, size=14, color=INK)
    return shp


def pill(slide, x, y, w, h, t, fill=TEAL, color=WHITE, size=15):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = 0.5
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = Inches(0.1)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = t
    r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
    r.font.color.rgb = color
    return shp


def footer(slide, n=None, dark=False):
    n = list(prs.slides).index(slide) + 1  # número real de la diapositiva
    text(slide, W - 1.4, H - 0.5, 0.9, 0.3, str(n), size=11,
         color=(LIGHT if dark else MUTED), align=PP_ALIGN.RIGHT)
    text(slide, 0.6, H - 0.5, 8, 0.3, "Proyecto 10 · Park et al., arXiv:2509.06360",
         size=11, color=(LIGHT if dark else MUTED))




f4 = json.load(open(os.path.join(ROOT, "results", "fig4_fig8_2q.json")))
f7 = json.load(open(os.path.join(ROOT, "results", "fig7_10q.json")))

eq_cost = eq_png("cost", r"$C_m=1-\frac{1}{2d-1}\left(\sum_{i}|\langle\Psi_i(\phi_m)|\,T\,|\Psi_i(\bar\phi_{m-1})\rangle|^2+\sum_{i\geq 1}|\langle\Psi^+_i(\phi_m)|\,T\,|\Psi^+_i(\bar\phi_{m-1})\rangle|^2\right)$", 24)
eq_prop = eq_png("prop1", r"$F_i(m)\;\geq\;\cos^2\!\left(\min\left[\sum_{j=1}^{m}\arccos\sqrt{f_{i,j}},\ \frac{\pi}{2}\right]\right)$", 28)
eq_ham = eq_png("ham", r"$H=-J\sum_j X_jX_{j+1}-g\sum_j Z_j-h\sum_j X_j$", 26)
eq_trot = eq_png("trot", r"$e^{-iHt}\approx T(\delta t)^n\ \ \longrightarrow\ \ U(\phi_m)$", 30, "#FFFFFF")
eq_hoef = eq_png("hoef", r"$\hat f_{i,j}\ \longrightarrow\ \hat f_{i,j}-\sqrt{\ln(K/\delta)\,/\,(2S)}$", 26)

# ----------------------------------------------------------------- 1. portada
s = prs.slides.add_slide(BLANK)
bg(s, INK)
text(s, 0.8, 1.5, 11.5, 2.2, "Simulación variacional en subespacio con cotas de fidelidad",
     size=44, color=WHITE, font=HEAD, bold=True)
text(s, 0.8, 3.55, 11.5, 0.6, "Replicación de Park et al. (arXiv:2509.06360) y validez de la cota al cambiar el Hamiltoniano",
     size=20, color=RGBColor(0xB8, 0xE6, 0xE3))
image(s, eq_trot, 0.8, 4.5, 6.0, 0.8, align="left")
text(s, 0.8, 6.1, 11, 0.4, "NOMBRE DEL ESTUDIANTE  ·  Computación Cuántica  ·  Proyecto 10",
     size=16, color=LIGHT)

# ----------------------------------------------------------------- 2. problema
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "El problema: Trotter es demasiado profundo")
card(s, 0.6, 1.6, 3.9, 2.1, "∝ n", "Profundidad del circuito de Trotter: crece con el tiempo simulado", CORAL)
card(s, 4.75, 1.6, 3.9, 2.1, "fija", "Profundidad de un circuito parametrizado U(φ) que lo imita", TEAL)
card(s, 8.9, 1.6, 3.85, 2.1, "1 → d", "Estados iniciales cubiertos por un solo entrenamiento", AMBER)
bullets(s, 0.6, 4.15, 12, 2.6, [
    [("Métodos anteriores: ", {"bold": True}), ("comprimen Trotter en un PQC, pero para ", {}),
     ("un solo estado inicial", {"bold": True}), (". Otro estado ⇒ reentrenar.", {})],
    [("Este paper: ", {"bold": True}), ("entrena sobre un ", {}), ("subespacio", {"bold": True}),
     (" generado por d estados ⇒ sirve para cualquier combinación lineal.", {})],
    [("Y certifica el entrenamiento: ", {"bold": True}),
     ("una cota inferior de fidelidad calculada con datos que el algoritmo ya mide.", {})],
])
footer(s, 2)

# ----------------------------------------------------------------- 3. algoritmo
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "El algoritmo: un costo con 2d − 1 estados",
      sub="Paso m: se parte del óptimo del paso anterior y se agrega un paso de Trotter")
image(s, eq_cost, 0.6, 1.75, 12.1, 1.0)
bullets(s, 0.6, 3.2, 6.6, 3.5, [
    [("Base ", {"bold": True}), ("|Ψᵢ⟩: cada estado evoluciona bien.", {})],
    [("Superposiciones ", {"bold": True}), ("|Ψᵢ⁺⟩ = (|Ψ₀⟩ + |Ψᵢ⟩)/√2: fijan las ", {}),
     ("fases relativas", {"bold": True}), (", que la fidelidad no ve.", {})],
    [("Optimizador: ", {"bold": True}),
     ("secuencial NFT (2 qubits) y SGD lr = 0.1 (10 qubits), como en el paper.", {})],
    [("Mi implementación: ", {"bold": True}),
     ("simulador propio en JAX + SDP en CVXPY, semilla fija.", {})],
], size=16)
image(s, eq_ham, 7.6, 3.3, 5.1, 0.7)
pill(s, 7.6, 4.3, 2.4, 0.5, "J = g = h = 1")
pill(s, 10.2, 4.3, 2.5, 0.5, "δt = 0.1, t = 1", fill=INK)
pill(s, 7.6, 5.05, 2.4, 0.5, "Trotter 2.º orden", fill=INK)
pill(s, 10.2, 5.05, 2.5, 0.5, "span{|00⟩, |11⟩}", size=14)
footer(s, 3)

# ----------------------------------------------------------------- 4. circuitos (ansatz)
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Los circuitos que se entrenan (ansatz)",
      sub="Compuertas fijas + rotaciones cuyos ángulos φ ajusta el optimizador")
text(s, 0.6, 1.62, 3.6, 0.4, "SU(4) · 2 qubits", size=17, bold=True)
pill(s, 3.75, 1.62, 3.6, 0.4, "15 parám. · 3 CNOT · universal", size=13)
image(s, os.path.join(FIG, "circuito_su4.png"), 0.6, 2.1, 6.9, 1.45)
text(s, 0.6, 3.75, 3.6, 0.4, "ZXZ + CNOT · 2 qubits", size=17, bold=True)
pill(s, 3.75, 3.75, 3.6, 0.4, "12 parám. · 2 CNOT · no universal", fill=CORAL, size=13)
image(s, os.path.join(FIG, "circuito_zxz.png"), 0.6, 4.23, 6.9, 1.45)
bullets(s, 0.6, 5.85, 6.9, 1.1, [
    [("Verde", {"bold": True, "color": TEAL}), (" = rotación entrenable; ", {}),
     ("gris", {"bold": True, "color": MUTED}), (" = fija. La CNOT crea entrelazamiento.", {})],
    [("Se empieza en ángulos que dan U = I (el circuito no hace nada).", {})],
], size=14)
text(s, 7.95, 1.62, 4.9, 0.4, "Escalera de SU(4) · 10 qubits (Fig. 7)", size=17, bold=True)
image(s, os.path.join(FIG, "circuito_escalera.png"), 7.95, 2.1, 4.8, 3.5)
text(s, 7.95, 5.65, 4.8, 0.35, "bloque = SU(4) en dos vecinos · pastillas: parám. · CNOT", size=13, color=MUTED,
     align=PP_ALIGN.CENTER)
pill(s, 7.95, 6.1, 2.35, 0.45, "1 capa: 135 · 27", size=13)
pill(s, 10.45, 6.1, 2.35, 0.45, "2 capas: 270 · 54", fill=AMBER, color=INK, size=13)
footer(s)

# ----------------------------------------------------------------- 4b. cotas + fig2
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Dos cotas: triangular y SDP", sub="Replicación de la Fig. 2: coincide en 3 cifras")
image(s, eq_prop, 0.6, 1.75, 6.0, 0.95, align="left")
bullets(s, 0.6, 2.95, 5.9, 3.8, [
    [("Prop. 1: ", {"bold": True}),
     ("desigualdad triangular del ángulo arccos|⟨ψ|ψ′⟩|. Usa las fᵢ,ⱼ del entrenamiento: es gratis.", {})],
    [("Teorema 1: ", {"bold": True}),
     ("peor caso para cualquier estado del subespacio → QCQP (NP-difícil) → relajación SDP.", {})],
    [("Mínimos (φ = π/4, π/2, π): ", {"bold": True}),
     ("paper ≈ 0.85, 0.73, 0.63 · obtenido 0.844, 0.729, 0.632", {"color": TEAL, "bold": True})],
], size=16)
image(s, os.path.join(FIG, "fig2_sdp.png"), 6.8, 1.55, 6.0, 5.3)
footer(s, 4)

# ----------------------------------------------------------------- 5. fig4
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "2 qubits: el criterio de parada decide el resultado")
image(s, os.path.join(FIG, "fig4_tolerancias.png"), 0.5, 1.3, 6.6, 5.7)
su = [f4[f"su4_ideal_{t}"]["min_fid_train_all_t"] for t in ("1e-3", "1e-4", "1e-6")]
zx = [f4[f"zxz_ideal_{t}"]["min_fid_train_all_t"] for t in ("1e-3", "1e-4", "1e-6")]
text(s, 7.5, 1.45, 5.3, 0.4, "Fidelidad mínima (3 estados, todo t)", size=15, color=MUTED, bold=True)
rows = [("tolerancia", "SU(4)", "ZXZ+CNOT")] + [
    (t, f"{a:.4f}" if a > 0.999 else f"{a:.3f}", f"{b:.3f}") for t, a, b in zip(("10⁻³ (paper)", "10⁻⁴", "10⁻⁶"), su, zx)] + [
    ("paper (hardware)", "> 0.94", "> 0.86")]
tbl = s.shapes.add_table(len(rows), 3, Inches(7.5), Inches(1.9), Inches(5.3), Inches(2.2)).table
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j)
        c.text = v
        p = c.text_frame.paragraphs[0]
        p.font.size, p.font.name = Pt(15), BODY
        p.font.bold = i == 0 or i == len(rows) - 1
        p.font.color.rgb = WHITE if i == 0 else INK
        c.fill.solid()
        c.fill.fore_color.rgb = INK if i == 0 else (LIGHT if i % 2 else WHITE)
bullets(s, 7.5, 4.4, 5.3, 2.6, [
    [("Con la tolerancia del paper quedo por debajo; con 10⁻⁴ lo supero.", {})],
    [("En hardware el ruido retrasa el criterio de parada ⇒ más barridos.", {})],
    [("Cotas: ", {"bold": True}), ("0 violaciones en 330 + 22 000 verificaciones.", {"bold": True, "color": TEAL})],
], size=15)
footer(s, 5)

# ----------------------------------------------------------------- 6. fig8
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "¿Hace falta |+⟩? Sí: sin él la fase relativa se pierde")
image(s, os.path.join(FIG, "fig8_ablation.png"), 0.5, 1.3, 8.3, 5.7)
card(s, 9.2, 1.5, 3.6, 1.9, f"{f4['fig8_su4_0_1']['fid_final']['+1']:.2f}",
     "F(|+⟩) en t = 1 entrenando solo con |00⟩, |11⟩ (SU(4))", CORAL)
bullets(s, 9.2, 3.75, 3.6, 3.2, [
    "Los estados entrenados se reproducen; sus superposiciones no.",
    [("Detalle nuevo: ", {"bold": True}),
     ("sin ruido de disparos la fase casi no deriva (F = 0.996). Es el ruido estadístico el que la mueve.", {})],
], size=15)
footer(s, 6)

# ----------------------------------------------------------------- 7. fig7
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "10 qubits: más capas, más tiempo simulable")
image(s, os.path.join(FIG, "fig7_10q.png"), 0.5, 1.4, 8.3, 4.6)
card(s, 9.2, 1.5, 3.6, 1.6, f"{f7['layers_1']['min_fid_train_all_t']:.3f}",
     "1 capa (135 parám.) · paper ≈ 0.78", AMBER)
card(s, 9.2, 3.3, 3.6, 1.6, f"{f7['layers_2']['min_fid_train_all_t']:.3f}",
     "2 capas (270 parám.) · paper > 0.99", TEAL)
bullets(s, 0.6, 6.05, 12, 0.9, [
    [("SGD lr = 0.1 converge lento: necesité hasta 20 000 iteraciones por paso (el paper no lo reporta). ", {}),
     ("0 violaciones de las cotas.", {"bold": True, "color": TEAL})]], size=15)
footer(s, 7)

# ----------------------------------------------------------------- 8. tabla
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Resumen de la replicación")
rows = [("Figura", "Paper", "Este trabajo", ""),
        ("Fig. 2 — cotas SDP", "0.85 / 0.73 / 0.63", "0.844 / 0.729 / 0.632", "✓"),
        ("Fig. 4 — SU(4), 2 qubits", "> 0.94", "0.881 → 0.955 → 0.9999", "≈"),
        ("Fig. 4 — ZXZ+CNOT", "> 0.86", "0.780 → 0.870", "≈"),
        ("Fig. 8 — sin |+⟩ (SU(4))", "≈ 0.25", "0.111", "✓"),
        ("Fig. 7 — 10 q, 1 capa", "≈ 0.78", "0.759", "✓"),
        ("Fig. 7 — 10 q, 2 capas", "> 0.99", "0.989", "✓")]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.5), Inches(8.4), Inches(4.4)).table
for j, wd in enumerate((3.1, 2.0, 2.7, 0.6)):
    tbl.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j)
        c.text = v
        p = c.text_frame.paragraphs[0]
        p.font.size, p.font.name = Pt(16), BODY
        p.font.bold = i == 0 or j == 3
        p.font.color.rgb = WHITE if i == 0 else (TEAL if j == 3 else INK)
        c.fill.solid()
        c.fill.fore_color.rgb = INK if i == 0 else (LIGHT if i % 2 else WHITE)
text(s, 0.6, 6.1, 8.4, 0.6, "Las flechas indican tolerancias 10⁻³ → 10⁻⁴ → 10⁻⁶.", size=13, color=MUTED)
card(s, 9.5, 1.5, 3.3, 2.4, "0", "violaciones de las cotas en 49 126 verificaciones (22 entrenamientos)", TEAL, big_size=60)
card(s, 9.5, 4.15, 3.3, 1.75, "3 cifras", "de acuerdo en la Fig. 2 (cálculo determinista)", INK, big_size=32)
footer(s, 8)

# ----------------------------------------------------------------- 9. aporte divisor
s = prs.slides.add_slide(BLANK)
bg(s, INK)
text(s, 0.8, 2.2, 11.7, 1.2, "Aporte: ¿sigue valiendo la cota al cambiar el Hamiltoniano?",
     size=38, color=WHITE, font=HEAD, bold=True)
text(s, 0.8, 3.9, 11.5, 2.0, [
    [("Sí, matemáticamente. ", {"bold": True, "color": RGBColor(0xB8, 0xE6, 0xE3)}),
     ("Pero ¿qué garantiza exactamente? Probé tres cosas:", {"color": LIGHT})],
    [("A · cinco Hamiltonianos      B · Trotter frente a la evolución exacta      C · fidelidades con disparos finitos",
      {"color": LIGHT, "size": 18})]], size=22)
footer(s, 9, dark=True)

# ----------------------------------------------------------------- 10. aporte A+B
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "A y B: válida siempre… respecto a Trotter")
image(s, os.path.join(FIG, "aporte_hamiltonianos.png"), 0.4, 1.3, 12.5, 4.7)
card(s, 0.6, 5.95, 4.0, 0.95, "0 violaciones", "", TEAL, big_size=22)
text(s, 0.85, 6.5, 3.6, 0.5, "5 Hamiltonianos × 2 ansatz, vs Trotter", size=13)
card(s, 4.85, 5.95, 4.0, 0.95, "hasta 14 de 33", "", CORAL, big_size=22)
text(s, 5.1, 6.5, 3.6, 0.5, "violan vs evolución exacta (máx. 0.0024)", size=13)
text(s, 9.1, 6.05, 3.7, 0.95, "La cota no incluye el error de Trotter: crece con ‖H‖δt.",
     size=14, color=INK, bold=True)
footer(s, 10)

# ----------------------------------------------------------------- 11. aporte C
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "C: con disparos finitos la cota deja de ser garantía")
image(s, os.path.join(FIG, "aporte_disparos.png"), 0.4, 1.3, 12.5, 3.6)
bullets(s, 0.6, 5.1, 6.6, 2.0, [
    [("f estimadas directamente: ", {"bold": True}),
     ("la cota falla en el 90–100 % de las repeticiones, con violación ∝ 1/√S.", {})],
    [("Corrección propuesta (Hoeffding + cota de la unión): ", {"bold": True}),
     ("0 violaciones, válida con probabilidad ≥ 1 − δ.", {"bold": True, "color": TEAL})],
], size=15)
image(s, eq_hoef, 7.6, 5.2, 5.2, 0.75)
text(s, 7.6, 6.1, 5.2, 0.6, "Costo: la cota se afloja ~ 1/√S por paso.", size=14, color=MUTED)
footer(s, 11)

# ----------------------------------------------------------------- 12. conclusiones
s = prs.slides.add_slide(BLANK)
bg(s, INK)
text(s, 0.8, 0.6, 11.5, 0.9, "Conclusiones", size=40, color=WHITE, font=HEAD, bold=True)
items = [("Replicado", "Fig. 2 exacta; Figs. 4, 7 y 8 cualitativamente, con diferencias atribuibles al optimizador."),
         ("Hallazgo", "La tolerancia de parada y el número de iteraciones pesan tanto como el ansatz."),
         ("Aporte", "La cota vale para cualquier H, pero respecto a Trotter y con f exactas."),
         ("Propuesta", "Corrección de Hoeffding para usarla con datos experimentales.")]
for i, (k, v) in enumerate(items):
    y = 1.85 + i * 1.2
    pill(s, 0.8, y, 2.2, 0.55, k, fill=TEAL)
    text(s, 3.3, y + 0.02, 9.3, 1.0, v, size=19, color=LIGHT)
text(s, 0.8, 6.55, 11.5, 0.4, "Código: bash run_all.sh · semilla 1234 · ¡Gracias! ¿Preguntas?",
     size=16, color=RGBColor(0xB8, 0xE6, 0xE3))

out = os.path.join(HERE, "presentacion.pptx")
prs.save(out)
print(out)
