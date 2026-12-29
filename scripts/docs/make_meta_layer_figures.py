"""Generate the meta-layer explainer figures as SVG.

Writes five figures used by docs/system_design/meta_layer_architecture.md and
docs/meta_layer/methods/00_model_variants_m1_m4.md: the overview, the nine
evidence channels, the network, the blend and the role of junction reads.
Bar heights and curves are computed here so the drawings match the numbers.

Usage:
    python scripts/docs/make_meta_layer_figures.py docs/images

Check the result in a browser at the SVG's native size (860 px wide);
thumbnail previews can crop the right-hand edge.
"""
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
FONT = ("ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, "
        "'Helvetica Neue', sans-serif")
INK, MID, MUTE, LINE, RULE, PALE = "#0f172a", "#475569", "#64748b", "#94a3b8", "#e2e8f0", "#f1f5f9"
BLUE, BLUE_D, RED, RED_D, RED_BG, YEL_BG, YEL = "#3572a5", "#2a5a85", "#e74c3c", "#b3291b", "#fde9e6", "#fef9c3", "#eab308"


def t(x, y, s, size=11, fill=MID, weight=400, anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{s}</text>')


def rect(x, y, w, h, fill="#ffffff", stroke=None, sw=1.3, rx=4, extra=""):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st} {extra}/>'


def line(x1, y1, x2, y2, stroke=LINE, sw=1.4, extra=""):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


def arrow(points, stroke=LINE, sw=1.5, marker="a"):
    d = "M " + " L ".join(f"{x} {y}" for x, y in points)
    return f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="none" marker-end="url(#{marker})"/>'


DEFS = (f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
        f'orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker>'
        f'<marker id="b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
        f'orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{BLUE}"/></marker></defs>')


def svg(name, h, title, desc, header, body):
    doc = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {h}" width="860" height="{h}" '
           f'role="img" aria-labelledby="t d">\n<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n'
           f'<rect width="860" height="{h}" fill="#ffffff"/>\n{DEFS}\n<g font-family="{FONT}">\n'
           + t(24, 30, header, 11.5, MID, 700, extra='letter-spacing="1.1"') + "\n"
           + line(24, 40, 836, 40, RULE) + "\n" + "\n".join(body) + "\n</g>\n</svg>\n")
    (OUT / name).write_text(doc)
    print("wrote", name)


# ───────────────────────── 1. overview ─────────────────────────
P = {"p1": 380, "p2": 560, "p3": 740}
b = []
for key, lab1, lab2 in [("p1", "canonical site", "in the reference"),
                        ("p2", "real site", "outside the reference transcript"),
                        ("p3", "look-alike motif", "not a splice site")]:
    x = P[key]
    b += [t(x, 62, lab1, 11, INK, 700, "middle"), t(x, 76, lab2, 10, MUTE, 400, "middle"),
          line(x, 82, x, 372, RULE, 1.1, 'stroke-dasharray="3 4"')]
b += [t(24, 100, "DNA", 12.5, INK, 700), t(24, 115, "one stretch of a gene", 10.5, MUTE),
      line(300, 100, 820, 100, LINE, 1.6)]
for x in P.values():
    b.append(f'<circle cx="{x}" cy="100" r="4" fill="{LINE}"/>')


def bars(base_y, vals, color, dark):
    out = [line(300, base_y, 820, base_y, LINE, 1.2)]
    for key, v in vals.items():
        h = max(2.0, v * 42)
        out += [rect(P[key] - 9, round(base_y - h, 1), 18, round(h, 1), color, rx=2),
                t(P[key] + 16, base_y - max(h, 6) + 4, f"{v:.2f}", 11, dark, 700)]
    return out


b += [t(24, 150, "Base model", 12.5, INK, 700), t(24, 165, "frozen; reads sequence only", 10.5, MUTE)]
b += bars(176, {"p1": 0.97, "p2": 0.05, "p3": 0.40}, LINE, MID)

b += [rect(292, 196, 536, 92, "#f8fafc", rx=5), t(24, 222, "Measured evidence", 12.5, INK, 700),
      t(24, 237, "at every nucleotide", 10.5, MUTE)]
ev = [("conservation", (1, 1, 0)), ("chromatin state", (1, 1, 1)),
      ("RNA-seq junction reads", (1, 1, 0)), ("protein binding", (1, 0, 0))]
for i, (name, on) in enumerate(ev):
    y = 218 + i * 20
    b.append(t(284, y, name, 10, MUTE, 400, "end"))
    for key, flag in zip(P, on):
        b.append(rect(P[key] - 6, y - 9, 12, 12, BLUE if flag else "#ffffff", None if flag else "#cbd5e1", 1.1, 2))

b += [t(24, 326, "Meta layer", 12.5, BLUE_D, 700), t(24, 341, "reads all three rows above", 10.5, MUTE)]
b += bars(352, {"p1": 0.99, "p2": 0.86, "p3": 0.03}, BLUE, BLUE_D)
b += [t(P["p2"] - 16, 322, "raised", 10.5, BLUE_D, 700, "end"), t(P["p3"] - 16, 338, "lowered", 10.5, BLUE_D, 700, "end")]
b += [t(24, 396, "The answer keeps the base model's format: a donor, acceptor and neither score for every nucleotide. Values are illustrative.", 10.5, MUTE)]
svg("meta-layer-overview.svg", 412,
    "The meta layer re-reads the base model's scores in the light of measured evidence",
    "One stretch of DNA with three positions: a canonical splice site, a real site that lies outside the reference "
    "transcript, and a look-alike motif that is not a site. The frozen base model, reading sequence only, scores them "
    "0.97, 0.05 and 0.40. Measured evidence is then shown at the same positions: conservation, chromatin state and "
    "RNA-seq junction reads support the first two, and little supports the third. The meta layer reads sequence, base "
    "scores and evidence together and returns 0.99, 0.86 and 0.03, raising the real site and lowering the look-alike. "
    "Values are illustrative.",
    "ONE STRETCH OF DNA, SCORED TWICE", b)

# ───────────────────────── 2. evidence channels ─────────────────────────
rng = np.random.default_rng(7)
X0, X1, SITE = 310, 820, 600
xs = np.linspace(X0, X1, 256)
g = lambda mu, sd, a=1.0: a * np.exp(-0.5 * ((xs - mu) / sd) ** 2)
exon = ((xs > 470) & (xs <= SITE)).astype(float)
tracks = [
    ("Conservation", "phylop_score", np.clip(0.18 + 0.62 * exon + rng.normal(0, 0.12, xs.size), 0, 1)),
    ("", "phastcons_score", np.clip(0.08 + 0.85 / (1 + np.exp(-(xs - 462) / 5)) * (1 / (1 + np.exp((xs - 612) / 5))), 0, 1)),
    ("Histone marks", "h3k36me3_max", 0.15 + g(600, 120, 0.7)),
    ("", "h3k4me3_max", 0.05 + g(350, 28, 0.9)),
    ("Accessibility", "atac_max", 0.05 + g(352, 20, 0.9) + g(585, 26, 0.25)),
    ("", "dnase_max", 0.05 + g(348, 24, 0.8) + g(590, 30, 0.2)),
    ("RNA-seq junction reads", "junction_log1p", None),
    ("", "junction_has_support", None),
    ("Protein binding", "rbp_n_bound", 0.06 + 0.5 * ((xs > 540) & (xs < 588)) + 0.3 * ((xs > 612) & (xs < 668))),
]
b = [rect(SITE - 8, 52, 16, 356, YEL_BG, rx=3), t(SITE, 64, "donor site", 10.5, "#8a6d1f", 700, "middle"),
     t(24, 92, "DNA window", 12, INK, 700), line(X0, 88, X1, 88, LINE, 1.5),
     rect(470, 78, SITE - 470, 20, RULE, LINE, 1.3, 3), t(535, 92, "exon", 10.5, MID, 600, "middle"),
     t(700, 82, "intron", 10.5, MUTE, 400, "middle")]
for i, (grp, name, ys) in enumerate(tracks):
    base = 144 + i * 31
    junction = name.startswith("junction")
    if grp:
        b.append(t(24, base - 6, grp, 11, RED_D if junction else INK, 700))
    b += [t(300, base - 6, name, 10, RED_D if junction else MUTE, 400, "end",
            'font-family="ui-monospace, SFMono-Regular, Menlo, monospace"'), line(X0, base, X1, base, RULE, 1.1)]
    if ys is not None:
        pts = " ".join(f"{x:.1f},{base - 22 * min(y, 1):.1f}" for x, y in zip(xs, ys))
        b.append(f'<polygon points="{X0},{base} {pts} {X1},{base}" fill="{BLUE}" fill-opacity="0.22" '
                 f'stroke="{BLUE}" stroke-width="1.2"/>')
    elif name == "junction_log1p":
        b.append(rect(SITE - 2, base - 22, 4, 22, RED, rx=1))
    else:
        b.append(rect(SITE - 5, base - 10, 10, 10, RED, rx=2))
b += [t(24, 432, "M1-S and M2-S read all nine. M3-S reads seven: the two junction rows, in red, are its training label, so it must not see them.", 10.5, MID),
      t(24, 450, "Junction reads mark a single base. Histone and accessibility signals spread over hundreds of bases. Shapes are schematic.", 10.5, MUTE)]
svg("meta-layer-evidence-channels.svg", 466,
    "The nine evidence channels, drawn as tracks over one window of DNA",
    "A window of DNA containing the end of an exon and the donor splice site where the intron begins. Nine tracks are "
    "aligned beneath it. Two conservation tracks are high across the exon. Two histone-mark tracks and two chromatin "
    "accessibility tracks form broad humps hundreds of bases wide. Two RNA-seq junction tracks, drawn in red, are "
    "empty except for a sharp mark at exactly the donor site. A protein-binding track shows blocks near the site. "
    "M1-S and M2-S read all nine; M3-S reads seven because the two junction tracks are its training label.",
    "WHAT THE META LAYER READS AT EVERY NUCLEOTIDE", b)

# ───────────────────────── 3. network ─────────────────────────
def box(x, y, w, h, l1, l2=None, l3=None, fill="#ffffff", stroke="#cbd5e1", ink=INK):
    out = [rect(x, y, w, h, fill, stroke, 1.3, 5)]
    n = 1 + (l2 is not None) + (l3 is not None)
    y0 = y + h / 2 - (n - 1) * 8 + 4
    out.append(t(x + w / 2, y0, l1, 11.5, ink, 700, "middle"))
    if l2:
        out.append(t(x + w / 2, y0 + 16, l2, 10, MUTE, 400, "middle"))
    if l3:
        out.append(t(x + w / 2, y0 + 31, l3, 10, MUTE, 400, "middle"))
    return out

b = [t(24, 66, "Inputs, one value per nucleotide", 11, MUTE), t(262, 66, "Two encoders", 11, MUTE),
     t(506, 66, "Combine, then blend", 11, MUTE)]
b += box(24, 82, 184, 48, "DNA sequence", "4 channels (A, C, G, T)")
b += box(24, 186, 184, 48, "Evidence channels", "9 channels (7 for M3-S)")
b += box(24, 246, 184, 48, "Base model scores", "3 channels", fill="#f8fafc")
b += box(262, 74, 190, 64, "Sequence encoder", "8 dilated convolution blocks", "sees 400 bases of context")
b += box(262, 200, 190, 80, "Signal encoder", "4 convolution blocks", "scores and evidence together")
b += box(506, 128, 150, 64, "Fusion", "4 convolution blocks", "3 numbers per position: z")
b += box(506, 256, 150, 64, "Blend", "learned weight &#945;", "learned temperature T", fill="#eef4fa", stroke=BLUE, ink=BLUE_D)
b += box(700, 256, 136, 64, "Refined scores", "donor, acceptor,", "neither", fill="#eef4fa", stroke=BLUE, ink=BLUE_D)
b += [arrow([(208, 106), (262, 106)]), arrow([(208, 210), (262, 226)]), arrow([(208, 270), (262, 256)]),
      arrow([(452, 106), (506, 148)]), arrow([(452, 240), (506, 174)]),
      arrow([(581, 192), (581, 256)]), arrow([(656, 288), (700, 288)], BLUE, 1.5, "b"),
      arrow([(116, 294), (116, 352), (581, 352), (581, 320)], BLUE, 1.5, "b"),
      t(348, 345, "the base model's scores also go straight to the blend, as a prior", 10.5, BLUE_D, 400, "middle"),
      t(24, 388, "About 367,000 parameters, hidden width 32, trained on windows of 5,001 bases. The base model itself is frozen and is not part of this network.", 10.5, MUTE)]
svg("meta-layer-network.svg", 404,
    "The meta-layer network: two encoders, a fusion stage and a blend with the base model's scores",
    "Three inputs arrive with one value per nucleotide: the DNA sequence, the evidence channels and the base model's "
    "scores. A sequence encoder of eight dilated convolution blocks reads the DNA with 400 bases of context. A signal "
    "encoder of four blocks reads the base scores and evidence channels together. A fusion stage of four blocks "
    "combines the two and produces three numbers per position. Those are blended with the base model's scores, which "
    "also reach the blend directly as a prior, using a learned weight and a learned temperature, to give refined "
    "donor, acceptor and neither scores.",
    "THE NETWORK, ONCE", b)

# ───────────────────────── 4. blend ─────────────────────────
b = [t(24, 68, "The donor score at one position, three ways", 13, INK, 700),
     t(24, 85, "using M2-S's learned blend: &#945; = 0.50 and its per-class temperatures", 11, MUTE)]
cols = [(110, 0.05, "Base model", "the prior", LINE, MID), (250, 0.97, "Network alone", "before blending", "#c7d7e8", MID),
        (390, 0.53, "After the blend", "what the model outputs", BLUE, BLUE_D)]
b += [line(70, 300, 470, 300, LINE, 1.3), line(70, 120, 70, 300, "#cbd5e1", 1.1)]
for yv, lab in [(300, "0.0"), (210, "0.5"), (120, "1.0")]:
    b.append(t(62, yv + 4, lab, 10, LINE, 400, "end"))
b.append(line(70, 210, 470, 210, PALE, 1.1))
for x, v, l1, l2, c, dk in cols:
    h = v * 180
    b += [rect(x - 34, round(300 - h, 1), 68, round(h, 1), c, rx=2), t(x, round(300 - h - 8, 1), f"{v:.2f}", 15, dk, 700, "middle"),
          t(x, 320, l1, 11.5, dk, 700 if c == BLUE else 600, "middle"), t(x, 335, l2, 10, MUTE, 400, "middle")]
b.append(line(500, 60, 500, 380, RULE, 1.4))
b += [t(528, 68, "How far each model trusts its own network", 13, INK, 700),
      t(528, 85, "the learned weight &#945;, read from the promoted checkpoints", 11, MUTE)]
for i, (m, a) in enumerate([("M1-S", 0.43), ("M2-S", 0.50), ("M3-S", 0.58)]):
    y = 122 + i * 46
    b += [t(528, y + 13, m, 11.5, INK, 700), rect(580, y, 230, 18, RULE, rx=3), rect(580, y, round(230 * a, 1), 18, BLUE, rx=3),
          t(580 + 230 * a + 8, y + 13, f"{a:.2f}", 11, BLUE_D, 700) if a < 0.8 else "",
          t(580, y + 32, "network", 9.5, BLUE_D), t(810, y + 32, "base model", 9.5, MUTE, 400, "end")]
b += [rect(528, 274, 308, 92, "#f8fafc", rx=5), t(542, 296, "Neither voice can decide alone", 11.5, INK, 700),
      t(542, 314, "The blend multiplies the two opinions rather than", 10.5, MID),
      t(542, 329, "averaging them, so a confident call needs both the", 10.5, MID),
      t(542, 344, "network and the base model to lean the same way.", 10.5, MID),
      t(24, 372, "Left panel: an illustrative position, computed with the real blend. Base 0.05, network 0.97, output 0.53.", 10.5, MUTE)]
svg("meta-layer-blend.svg", 392,
    "The blend, on one position, and how far each model trusts its own network",
    "On the left, the donor score at one position shown three ways: the base model gives 0.05, the network on its own "
    "would give 0.97, and after the blend with weight 0.50 and the learned temperatures the model outputs 0.53. On the "
    "right, the learned blend weight for each promoted model: 0.43 for M1-S, 0.50 for M2-S and 0.58 for M3-S, meaning "
    "M3-S leans most on its own network and M1-S most on the base model. The blend multiplies the two opinions rather "
    "than averaging them, so a confident call needs both to agree.",
    "THE BLEND, ON ONE POSITION", b)

# ───────────────────────── 5. junction role ─────────────────────────
def chip(x, y, s, hot=False, ghost=False):
    w = round(len(s) * 5.9 + 18)
    if ghost:
        return w, [rect(x, y, w, 22, "#ffffff", "#cbd5e1", 1.1, 11, 'stroke-dasharray="4 3"'), t(x + w / 2, y + 15, s, 10.5, LINE, 400, "middle")]
    return w, [rect(x, y, w, 22, RED_BG if hot else PALE, RED if hot else None, 1.2, 11),
               t(x + w / 2, y + 15, s, 10.5, RED_D if hot else MID, 700 if hot else 400, "middle")]

def panel(x0, title, sub, in_last, label_chip, label_hot):
    out = [t(x0, 68, title, 13, INK, 700), t(x0, 85, sub, 11, MUTE),
           rect(x0, 100, 380, 112, "#ffffff", "#cbd5e1", 1.3, 5), t(x0 + 14, 120, "INPUTS", 9.5, MUTE, 700, extra='letter-spacing="1"')]
    rows = [["DNA sequence", "base scores", "conservation"], ["histone marks", "accessibility", "protein binding"]]
    for r, names in enumerate(rows):
        x = x0 + 14
        for n in names:
            w, els = chip(x, 128 + r * 28, n)
            out += els
            x += w + 8
    out += in_last(x0 + 14, 184)[1]
    out += [arrow([(x0 + 190, 212), (x0 + 190, 244)]), t(x0 + 200, 232, "trained to predict", 10, MUTE),
            rect(x0, 246, 380, 58, "#ffffff", "#cbd5e1", 1.3, 5), t(x0 + 14, 266, "LABEL", 9.5, MUTE, 700, extra='letter-spacing="1"')]
    out += chip(x0 + 14, 273, label_chip, hot=label_hot)[1]
    return out

b = panel(24, "M1-S and M2-S", "junction reads are evidence", lambda x, y: chip(x, y, "RNA-seq junction reads", hot=True),
          "annotated splice sites (MANE, or Ensembl)", False)
b += panel(456, "M3-S", "junction reads are the answer", lambda x, y: chip(x, y, "junction reads: removed", ghost=True),
           "junction reads at positions no annotation lists", True)
b += [line(430, 60, 430, 312, RULE, 1.4),
      t(24, 334, "If M3-S could read junction reads it would simply copy its label. Moving them from input to label is a configuration change, not a new network.", 10.5, MID)]
svg("meta-layer-junction-role.svg", 350,
    "Junction reads are an input for M1-S and M2-S, and the training label for M3-S",
    "Two panels with the same layout. On the left, for M1-S and M2-S, the inputs are DNA sequence, base scores, "
    "conservation, histone marks, accessibility, protein binding and RNA-seq junction reads, and the model is trained "
    "to predict annotated splice sites. On the right, for M3-S, junction reads are removed from the inputs and become "
    "the label instead: junction reads at positions no annotation lists. If M3-S could read junction reads as input "
    "it would copy its own label.",
    "THE SAME EVIDENCE, TWO ROLES", b)

# ───────────────────────── 6. recognise, then look up (M3) ─────────────────────────
GREEN, GREEN_D, GREEN_BG = "#27ae60", "#1e7e45", "#f0f7f3"
MONO = 'font-family="ui-monospace, SFMono-Regular, Menlo, monospace"'


def pill(x, y, s, fill, ink, stroke=None, bold=False, dash=False):
    w = round(len(s) * 5.9 + 20)
    ex = 'stroke-dasharray="4 3"' if dash else ""
    return w, [rect(x, y, w, 22, fill, stroke, 1.2, 11, ex), t(x + w / 2, y + 15, s, 10.5, ink, 700 if bold else 400, "middle")]


b = [line(60, 118, 800, 118, LINE, 1.5)]
for x, name, sub in [(220, "Site A", "listed in the annotation"), (640, "Site B", "real, and in no annotation")]:
    b += [t(x, 66, name, 12.5, INK, 700, "middle"), t(x, 82, sub, 10.5, MUTE, 400, "middle"),
          rect(x - 62, 106, 124, 24, "#ffffff", LINE, 1.3, 4), t(x, 123, "CAG|GTAAGT", 11.5, MID, 600, "middle", MONO)]
b += [t(430, 100, "same motif, same surroundings", 10.5, MUTE, 400, "middle"),
      rect(24, 160, 392, 150, "#fef9f8", RED, 1.3, 5), t(40, 184, "Tempting: train a \"novel or not\" classifier", 12.5, RED_D, 700)]
x = 40
for s in ["Site A: label \"not novel\"", "Site B: label \"novel\""]:
    w, els = pill(x, 198, s, "#ffffff", MID, "#cbd5e1")
    b += els
    x += w + 8
b += [t(40, 250, "Two inputs the model cannot tell apart, with opposite labels.", 10.5, MID),
      t(40, 266, "The difference is a database lookup, which is not an input.", 10.5, MID),
      t(40, 292, "The model can only hedge.", 11, RED_D, 700),
      rect(444, 160, 392, 150, GREEN_BG, GREEN, 1.4, 5), t(460, 184, "M3: recognise first, look up afterwards", 12.5, GREEN_D, 700),
      t(460, 212, "1. Recognise", 10.5, MID, 700)]
x = 560
for s in ["A: splice site", "B: splice site"]:
    w, els = pill(x, 197, s, "#ffffff", GREEN_D, GREEN)
    b += els
    x += w + 8
b.append(t(460, 246, "2. Subtract", 10.5, MID, 700))
w, els = pill(560, 231, "A: in the annotation, removed", "#ffffff", LINE, "#cbd5e1", dash=True)
b += els
w, els = pill(560, 261, "B: reported as a novel site", GREEN, "#ffffff", bold=True)
b += els
b += [t(460, 298, "Step 1 is learned. Step 2 is an exact lookup.", 10.5, MID),
      t(24, 336, "\"Novel\" means absent from a database. It is a property of the model's output, decided after prediction, and never something the model is asked to learn.", 10.5, MUTE)]
svg("m3-recognise-then-look-up.svg", 352,
    "M3 recognises splice sites first and decides novelty afterwards by lookup",
    "Two donor sites in one gene share the same motif and surroundings. Site A is listed in the annotation and site B "
    "is real but in no annotation. A tempting design would train a classifier with site A labelled not novel and site "
    "B labelled novel, which gives the model two indistinguishable inputs with opposite labels, so it can only hedge. "
    "M3 instead recognises both as splice sites, then subtracts every site in the annotation, leaving site B as the "
    "novel call. The first step is learned and the second is an exact lookup.",
    "NOVELTY IS LOOKED UP, NOT LEARNED", b)

# ───────────────────────── 7. annotation tiers ─────────────────────────
tiers = [("Tier 0", "in MANE", "the curated reference", 366_751, BLUE, 1.0),
         ("Tier 1", "in Ensembl, not in MANE", "a broader catalogue also lists it", 253_593, BLUE, 0.6),
         ("Tier 2", "in GENCODE only", "listed by one catalogue alone", 136_858, BLUE, 0.3)]
b = [t(24, 66, "Distinct splice sites, by the most selective annotation that lists them", 13, INK, 700),
     t(24, 83, "the three annotations nest: almost every MANE site is in Ensembl, and every Ensembl site is in GENCODE", 11, MUTE)]
for i, (tier, where, why, n, col, op) in enumerate(tiers):
    y = 106 + i * 58
    w = round(430 * n / 366_751, 1)
    b += [t(24, y + 16, tier, 12, INK, 700), t(84, y + 16, where, 11.5, INK, 600), t(84, y + 33, why, 10.5, MUTE),
          rect(330, y, w, 38, col, rx=3, extra=f'fill-opacity="{op}"'), t(330 + w + 10, y + 24, f"{n:,}", 12.5, MID, 700)]
b += [t(24, 290, "Darker bars are more certain: more independent curation stands behind the site.", 10.5, MUTE),
      rect(24, 306, 812, 62, "#f8fafc", rx=5), t(40, 328, "What the built models do with this", 11.5, INK, 700),
      t(40, 346, "M2-S trains on Tiers 0 and 1 together and counts every site the same. Weighting by tier was proposed and not built.", 10.5, MID),
      t(40, 361, "The one graded label in use is in M3-S, where long-read-confirmed sites count double.", 10.5, MID)]
svg("annotation-tiers.svg", 384,
    "Splice sites grouped by the most selective annotation that lists them",
    "Three bars. Tier 0, sites in the curated MANE reference: 366,751. Tier 1, sites in Ensembl and not in MANE: "
    "253,593. Tier 2, sites listed by GENCODE alone: 136,858. Certainty falls from tier 0 to tier 2. The annotations "
    "nest, so almost every MANE site is in Ensembl and every Ensembl site is in GENCODE. M2-S trains on tiers 0 and 1 "
    "together with equal weight; weighting by tier was proposed and not built.",
    "NOT EVERY ANNOTATED SITE IS EQUALLY CERTAIN", b)

# ───────────────────────── 8. the label ladder ─────────────────────────
levels = [
    ("Level 0", "Which positions are splice sites?", "annotations", "abundant", BLUE, 1.0, None),
    ("Level 1", "Does this change affect splicing at all?", "variant databases: yes or no", "tens of thousands", BLUE, 0.6, "have"),
    ("Level 2", "A site gained or lost? Donor or acceptor?", "not recorded; guessed from model scores", "inferred, noisy", LINE, 0.5, None),
    ("Level 3", "At which position?", "almost never recorded", "nearly absent", LINE, 0.3, "want"),
    ("Level 3.5", "Which donor pairs with which acceptor?", "reads that span the junction", "needs RNA-seq", LINE, 0.3, "want"),
    ("Level 4", "By how much does usage change?", "read counts, treated against control", "needs paired RNA-seq", BLUE, 0.6, None),
]
b = [t(24, 62, "LEVEL", 10, MUTE, 700, extra='letter-spacing="1"'), t(104, 62, "THE QUESTION", 10, MUTE, 700, extra='letter-spacing="1"'),
     t(420, 62, "WHERE A LABEL COMES FROM", 10, MUTE, 700, extra='letter-spacing="1"'),
     t(690, 62, "HOW MUCH EXISTS", 10, MUTE, 700, extra='letter-spacing="1"')]
for i, (lv, q, src, amt, col, op, mark) in enumerate(levels):
    y = 74 + i * 44
    if mark == "have":
        b.append(rect(16, y, 828, 38, YEL_BG, rx=4))
    if mark == "want":
        b.append(rect(16, y, 828, 38, "#eef4fa", rx=4))
    b += [t(24, y + 24, lv, 11.5, INK, 700), t(104, y + 24, q, 11.5, INK, 400), t(420, y + 24, src, 10.5, MID),
          rect(690, y + 10, 18, 18, col, rx=3, extra=f'fill-opacity="{op}"'), t(716, y + 24, amt, 10.5, MID)]
b += [rect(24, 348, 14, 14, YEL_BG, YEL, 1.1, 3), t(46, 359, "the label that was available for variants", 10.5, MID),
      rect(330, 348, 14, 14, "#eef4fa", BLUE, 1.1, 3), t(352, 359, "what a useful prediction has to say", 10.5, MID),
      t(24, 386, "The gap between the yellow row and the blue rows is the whole difficulty: a yes-or-no label cannot say where, or which pair.", 10.5, MUTE)]
svg("label-ladder.svg", 402,
    "Six levels of question about a splicing change, and where a label for each could come from",
    "A ladder of six questions. Level 0, which positions are splice sites, is labelled abundantly by annotations. "
    "Level 1, does a change affect splicing at all, is labelled yes or no by variant databases. Level 2, the type of "
    "effect, is not recorded and can only be guessed from model scores. Level 3, at which position, is almost never "
    "recorded. Level 3.5, which donor pairs with which acceptor, needs reads that span the junction. Level 4, how much "
    "usage changes, needs read counts from treated and control samples. The label available for variants sits at "
    "level 1, while a useful prediction has to answer levels 3 and 3.5.",
    "WHAT WE CAN LABEL, AND WHAT WE WANT TO PREDICT", b)

# ───────────────────────── 9. the pairing ambiguity ─────────────────────────
XS = {150: 200, 200: 280, 3100: 620, 3200: 700}


def arc(y, d, a, color, sw=2.0, dash=False):
    x1, x2 = XS[d], XS[a]
    ex = ' stroke-dasharray="5 4"' if dash else ""
    return f'<path d="M {x1} {y} Q {(x1 + x2) / 2} {y - 34} {x2} {y}" stroke="{color}" stroke-width="{sw}" fill="none"{ex}/>'


def track(y, label, sub, pairs, color):
    out = [t(24, y - 6, label, 11.5, INK, 700), t(24, y + 9, sub, 10, MUTE), line(170, y, 800, y, RULE, 1.3)]
    for pos in XS:
        out.append(f'<circle cx="{XS[pos]}" cy="{y}" r="3.5" fill="#cbd5e1"/>')
    for d, a in pairs:
        out += [arc(y, d, a, color), f'<circle cx="{XS[d]}" cy="{y}" r="5" fill="{color}"/>',
                f'<circle cx="{XS[a]}" cy="{y}" r="5" fill="{color}"/>']
    return out

b = track(96, "Before", "one junction: 200 to 3200", [(200, 3200)], LINE)
for pos, txt, col in [(150, "+0.82", GREEN_D), (200, "&#8722;0.91", RED_D), (3100, "+0.75", GREEN_D), (3200, "&#8722;0.88", RED_D)]:
    kind = "donor" if pos < 1000 else "acceptor"
    b += [t(XS[pos], 126, str(pos), 10, MUTE, 400, "middle"), t(XS[pos], 142, txt, 11, col, 700, "middle"),
          t(XS[pos], 156, kind, 9.5, MUTE, 400, "middle")]
b += [t(24, 142, "After the variant", 11.5, INK, 700), t(24, 157, "change in each score", 10, MUTE),
      line(24, 176, 836, 176, RULE, 1.2), t(24, 198, "Three stories the same four numbers fit", 12.5, INK, 700)]
b += track(246, "Donor moved", "150 to 3200", [(150, 3200)], BLUE)
b += track(300, "Acceptor moved", "200 to 3100", [(200, 3100)], BLUE)
b += track(354, "Both moved", "150 to 3100", [(150, 3100)], BLUE)
b += [t(24, 392, "Each story gives a different transcript and possibly a different reading frame. Per-position scores cannot choose between them.", 10.5, MID),
      t(24, 408, "A sequencing read that spans the junction can: it shows one molecule joining one donor to one acceptor.", 10.5, MUTE)]
svg("junction-pairing-ambiguity.svg", 424,
    "Four score changes that fit three different junctions",
    "Before a variant, one junction joins a donor at position 200 to an acceptor at 3200. After it, the donor score "
    "rises by 0.82 at position 150 and falls by 0.91 at 200, and the acceptor score rises by 0.75 at 3100 and falls by "
    "0.88 at 3200. Three different outcomes fit those four numbers: the donor moved, giving a junction from 150 to "
    "3200; the acceptor moved, giving 200 to 3100; or both moved, giving 150 to 3100. Per-position scores cannot "
    "choose between them, while a read spanning the junction can.",
    "SCORES SAY WHERE, NOT WHICH PAIR", b)

# ───────────────────────── 10. the M2 options ─────────────────────────
def card(x, y, title, sub, state):
    if state == "taken":
        fill, stroke, ink, sub_ink, dash = BLUE, BLUE, "#ffffff", "#dbe7f3", ""
    elif state == "built":
        fill, stroke, ink, sub_ink, dash = "#eef4fa", BLUE, BLUE_D, MID, ""
    else:
        fill, stroke, ink, sub_ink, dash = "#ffffff", "#cbd5e1", MID, LINE, 'stroke-dasharray="5 4"'
    return [rect(x, y, 188, 58, fill, stroke, 1.3, 5, dash), t(x + 12, y + 23, title, 11.5, ink, 700),
            t(x + 12, y + 41, sub, 10, sub_ink)]

cols = [
    (24, "Where we look", "evaluation only", [("Ensembl minus MANE", "M2a &#183; built, measured", "built"),
                                              ("GENCODE minus MANE", "M2b &#183; built, not re-measured", "built")]),
    (232, "What it trains on", "labels and their weights", [("Ensembl labels, flat", "became M2-S", "taken"),
                                                            ("GENCODE, weighted by tier", "M2c &#183; not built", "no"),
                                                            ("weights from junction reads", "M2d &#183; not built", "no")]),
    (440, "What it reads", "an extra input", [("tissue as an input", "M2e &#183; not built", "no")]),
    (648, "How the loss counts", "unlisted positions", [("positive-unlabelled loss", "M2f &#183; not built", "no")]),
]
b = []
for x, head, sub, cards in cols:
    b += [t(x, 66, head, 12.5, INK, 700), t(x, 82, sub, 10.5, MUTE)]
    for i, (ti, su, st) in enumerate(cards):
        b += card(x, 96 + i * 68, ti, su, st)
b += [arrow([(24, 316), (836, 316)], LINE, 1.4), t(24, 336, "changes nothing in the model", 10.5, MUTE),
      t(836, 336, "changes more, costs more", 10.5, MUTE, 400, "end"),
      rect(24, 352, 14, 12, BLUE, rx=2), t(46, 362, "the option taken", 10.5, MID),
      rect(190, 352, 14, 12, "#eef4fa", BLUE, 1.1, 2), t(212, 362, "built", 10.5, MID),
      rect(280, 352, 14, 12, "#ffffff", "#cbd5e1", 1.1, 2, 'stroke-dasharray="3 2"'), t(302, 362, "proposed, not built", 10.5, MID)]
svg("m2-options.svg", 380,
    "The six candidate formulations of M2, grouped by what they change",
    "Four columns ordered from cheapest to most involved. Where we look, which changes only the evaluation: Ensembl "
    "minus MANE, built and measured, and GENCODE minus MANE, built and not re-measured. What the model trains on: "
    "Ensembl labels with equal weight, which became M2-S; GENCODE labels weighted by tier, not built; weights from "
    "junction reads, not built. What the model reads: tissue as an input, not built. How the loss counts unlisted "
    "positions: a positive-unlabelled loss, not built.",
    "SIX WAYS TO POSE M2, AND THE ONE THAT WAS TAKEN", b)

# ───────────────────────── 11. PR-AUC as a walk down the ranked list ─────────────────────────
truth = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
b = [t(24, 68, "Walk down the list, best score first", 13, INK, 700),
     t(24, 85, "ten positions, two of them real splice sites", 11, MUTE),
     t(40, 122, "highest score", 10, MUTE), t(378, 122, "lowest", 10, MUTE, 400, "end")]
for i, is_site in enumerate(truth):
    x = 40 + i * 34
    b += [rect(x, 132, 28, 28, RED if is_site else PALE, None if is_site else "#cbd5e1", 1.1, 4),
          t(x + 14, 151, "site" if is_site else "", 9.5, "#ffffff", 700, "middle"),
          t(x + 14, 176, str(i + 1), 10, MUTE, 400, "middle")]
for n, yb, txt in [(2, 196, "1 real among the first 2: precision 0.50"), (5, 236, "2 real among the first 5: precision 0.40")]:
    x2 = 40 + n * 34 - 6
    b += [f'<path d="M 40 {yb - 6} L 40 {yb} L {x2} {yb} L {x2} {yb - 6}" stroke="{BLUE}" stroke-width="1.4" fill="none"/>',
          t(40, yb + 16, txt, 10.5, BLUE_D, 600)]
b += [rect(24, 280, 380, 62, "#eef4fa", rx=5), t(40, 303, "PR-AUC = the average of those readings", 11.5, BLUE_D, 700),
      t(40, 322, "(0.50 + 0.40) / 2 = 0.45, one reading per real site", 10.5, MID),
      line(430, 60, 430, 380, RULE, 1.4),
      t(456, 68, "What random ranking would score", 13, INK, 700), t(456, 85, "precision as the walk goes deeper", 11, MUTE)]
X = lambda d: 500 + (d - 1) * 34
Y = lambda p: 300 - p * 170
prec = []
tp = 0
for i, s in enumerate(truth, 1):
    tp += s
    prec.append(tp / i)
b += [line(490, 300, 820, 300, LINE, 1.3), line(490, 130, 490, 300, "#cbd5e1", 1.1), t(482, 304, "0", 10, LINE, 400, "end"),
      t(482, 134, "1", 10, LINE, 400, "end"), t(655, 322, "positions called so far", 10, MUTE, 400, "middle"),
      line(490, Y(0.2), 820, Y(0.2), RED, 1.6, 'stroke-dasharray="6 4"'),
      f'<polyline points="{" ".join(f"{X(d)},{Y(p):.1f}" for d, p in enumerate(prec, 1))}" stroke="{BLUE}" stroke-width="2" fill="none"/>']
for d, p in enumerate(prec, 1):
    if truth[d - 1]:
        b.append(f'<circle cx="{X(d)}" cy="{Y(p):.1f}" r="4.5" fill="{BLUE}"/>')
b += [t(X(2) + 10, Y(0.5) - 8, "this model", 10.5, BLUE_D, 700), t(816, Y(0.2) + 16, "random ranking: 0.20", 10.5, RED_D, 700, "end"),
      t(456, 350, "A random order finds sites at the rate they occur, at any depth: 2 in 10 here.", 10.5, MID),
      t(456, 366, "For real splice sites that rate, and so the floor, is about 1 in 6,800.", 10.5, MUTE)]
svg("pr-auc-walk.svg", 392,
    "PR-AUC as the average precision at each real site, and the score random ranking would get",
    "Left: ten positions sorted by score, two of which are real splice sites, at ranks 2 and 5. At the first site, 1 "
    "of the 2 positions called so far is real, a precision of 0.50. At the second, 2 of 5 are real, a precision of "
    "0.40. PR-AUC is the average of those readings, 0.45. Right: precision plotted as the walk goes deeper. The "
    "model's line starts high and falls to 0.20; a random ordering sits at 0.20 throughout, because it finds sites at "
    "the rate they occur. For real splice sites that rate is about 1 in 6,800.",
    "HOW PR-AUC IS COMPUTED, ON TEN POSITIONS", b)

# ───────────────────────── 12. the base model is a slot ─────────────────────────
b = [t(24, 62, "Base models", 12.5, INK, 700), t(300, 62, "The contract", 12.5, INK, 700), t(640, 62, "What consumes it", 12.5, INK, 700)]
models = [("SpliceAI", "the original sequence model", "plain"),
          ("OpenSpliceAI", "used for the results in these pages", "used"),
          ("SpliceBERT-derived predictor", "a foundation model plus a classifier", "plain"),
          ("Your model", "anything that meets the contract", "open")]
for i, (name, sub_, kind) in enumerate(models):
    y = 76 + i * 54
    if kind == "used":
        b.append(rect(24, y, 216, 44, "#eef4fa", BLUE, 1.4, 5))
    elif kind == "open":
        b.append(rect(24, y, 216, 44, "#ffffff", "#cbd5e1", 1.3, 5, 'stroke-dasharray="5 4"'))
    else:
        b.append(rect(24, y, 216, 44, "#ffffff", "#cbd5e1", 1.3, 5))
    b += [t(36, y + 19, name, 11.5, BLUE_D if kind == "used" else (MID if kind == "open" else INK), 700),
          t(36, y + 35, sub_, 10, MUTE), arrow([(240, y + 22), (300, 150 + i * 16)])]
b += [rect(300, 76, 270, 206, "#fffbeb", YEL, 1.4, 6), t(316, 100, "For every nucleotide, three probabilities", 11.5, INK, 700),
      t(316, 116, "that add up to 1", 10.5, MUTE)]
seq = "CAGGTAAGT"
don = [0.00, 0.01, 0.01, 0.96, 0.01, 0.00, 0.00, 0.01, 0.00]
acc = [0.01, 0.00, 0.02, 0.00, 0.00, 0.01, 0.00, 0.00, 0.01]
for j, ch in enumerate(seq):
    x = 392 + j * 19
    if j == 3:
        b.append(rect(x - 9, 136, 18, 96, "#fde68a", rx=3))
    b.append(t(x, 150, ch, 11, INK, 700, "middle", MONO))
for r, (lab, vals) in enumerate([("donor", don), ("acceptor", acc), ("neither", [round(1 - d - a, 2) for d, a in zip(don, acc)])]):
    y = 174 + r * 22
    b.append(t(316, y, lab, 10.5, MID, 600))
    for j, v in enumerate(vals):
        strong = v > 0.5
        b.append(t(392 + j * 19, y, f"{v:.2f}"[1:] if v < 1 else "1.0", 9, BLUE_D if (strong and r == 0) else (MID if strong else LINE),
                   700 if strong else 400, "middle"))
b += [t(316, 254, "The highlighted position is a donor site.", 10, "#8a6d1f"),
      t(316, 270, "One table like this per gene, whatever the model.", 10, "#8a6d1f"),
      arrow([(570, 178), (640, 178)]), rect(640, 76, 196, 206, "#ffffff", "#cbd5e1", 1.3, 6)]
for i, s in enumerate(["the meta layer, M1 to M4", "evaluation", "variant scoring", "the Lab UI"]):
    b += [rect(654, 92 + i * 46, 168, 32, PALE, rx=5), t(738, 112 + i * 46, s, 11, MID, 600, "middle")]
b += [t(24, 312, "Adding a base model is a registration step. Nothing on the right has to change, because all of it reads the same table.", 10.5, MID),
      t(24, 329, "One caveat: a meta model learns from one base model's scores, so pairing it with a different base model means retraining it.", 10.5, MUTE)]
svg("base-model-slot.svg", 346,
    "The base model is a slot: any model that meets the output contract can fill it",
    "On the left, four base models: SpliceAI, OpenSpliceAI, which is used for the results in these pages, a predictor "
    "built on SpliceBERT embeddings, and a placeholder for any other model. Each feeds the same contract, shown in the "
    "middle: for every nucleotide, three probabilities for donor, acceptor and neither that add up to 1, illustrated "
    "on a nine-base sequence in which one position is a donor site. On the right are the consumers of that format: "
    "the meta layer, evaluation, variant scoring and the Lab UI. Adding a base model does not change anything "
    "downstream, though a meta model has to be retrained for a different base model.",
    "THE BASE MODEL IS A SLOT", b)

# ───────────────────────── 13. one position, three tissues ─────────────────────────
b = [t(24, 66, "M2-S today: one answer", 13, INK, 700), t(24, 83, "is this position a splice site, somewhere?", 11, MUTE),
     line(40, 132, 380, 132, LINE, 1.5), rect(40, 122, 90, 20, RULE, LINE, 1.3, 3), rect(210, 122, 60, 20, RULE, LINE, 1.3, 3),
     rect(320, 122, 60, 20, RULE, LINE, 1.3, 3), f'<circle cx="210" cy="132" r="6" fill="{RED}"/>',
     t(210, 112, "the position", 10, RED_D, 700, "middle"),
     rect(40, 176, 340, 54, "#eef4fa", BLUE, 1.3, 5), t(56, 199, "\"Yes, a splice site\"", 12.5, BLUE_D, 700),
     t(56, 217, "score 0.97, the same whichever tissue you had in mind", 10.5, MID),
     t(40, 258, "Correct, because the site is used in some tissue.", 10.5, MID),
     t(40, 274, "Silent on which, and on how much.", 10.5, MID),
     line(430, 56, 430, 300, RULE, 1.4),
     t(456, 66, "Conditional M2: one answer per tissue", 13, INK, 700), t(456, 83, "how much is it used, in this tissue?", 11, MUTE)]
for i, (tis, u) in enumerate([("liver", 0.80), ("muscle", 0.40), ("brain", 0.05)]):
    y = 116 + i * 52
    b += [t(456, y + 15, tis, 12, INK, 700), rect(540, y, 240, 22, PALE, rx=4), rect(540, y, max(3, round(240 * u, 1)), 22, BLUE, rx=4),
          t(792, y + 16, f"{u:.2f}", 12, BLUE_D, 700), t(540, y + 38, "share of molecules that splice here", 9.5, LINE)]
b.append(t(24, 322, "Values are illustrative. The pooled answer is right, and it hides the difference a tissue-specific question is about.", 10.5, MUTE))
svg("conditional-m2-one-position.svg", 340,
    "One position asked about in three tissues: a single pooled answer against one answer per tissue",
    "On the left, M2-S as built gives one answer for a position: yes, a splice site, with a score of 0.97 whichever "
    "tissue is meant. On the right, a tissue-conditional M2 gives the share of molecules that splice at the position "
    "in each tissue: 0.80 in liver, 0.40 in muscle and 0.05 in brain. The pooled answer is correct and hides the "
    "difference between tissues. Values are illustrative.",
    "ONE POSITION, ASKED ABOUT IN THREE TISSUES", b)

# ───────────────────────── 14. baseline and shift: who learns what ─────────────────────────
def cell(x, y, w, text1, text2, kind):
    style = {"learned": ("#eef4fa", BLUE, BLUE_D, ""), "measured": ("#fffbeb", YEL, "#8a6d1f", ""),
             "none": ("#ffffff", "#cbd5e1", LINE, 'stroke-dasharray="5 4"')}[kind]
    out = [rect(x, y, w, 44, style[0], style[1], 1.3, 5, style[3]), t(x + 12, y + (19 if text2 else 27), text1, 11, style[2], 700)]
    if text2:
        out.append(t(x + 12, y + 35, text2, 10, MUTE))
    return out

b = [t(210, 64, "The starting point", 12.5, INK, 700), t(210, 80, "how a position is used before anything is done", 10.5, MUTE),
     t(530, 64, "The shift", 12.5, INK, 700), t(530, 80, "how that changes under an intervention", 10.5, MUTE)]
rows = [("M2-S", "as built", ("learned, pooled over tissues", "a yes-or-no call", "learned"), ("not modelled", None, "none")),
        ("Conditional M2", "proposed", ("learned, for a stated tissue", "from a description of the tissue", "learned"), ("not modelled", None, "none")),
        ("M4K-S", "designed", ("measured in control cells", "supplied as an input", "measured"), ("learned, for a stated regulator", "from a description of the regulator", "learned")),
        ("The two together", "an idea", ("learned", "no control measurement needed", "learned"), ("learned", "any cell type, under an intervention", "learned"))]
for i, (name, state, c1, c2) in enumerate(rows):
    y = 96 + i * 56
    b += [t(24, y + 20, name, 12, INK, 700), t(24, y + 36, state, 10, MUTE)]
    b += cell(210, y, 296, *c1) + cell(530, y, 306, *c2)
b += [rect(24, 330, 812, 34, "#f8fafc", rx=5),
      t(40, 352, "usage under an intervention  =  &#963;( logit(starting point)  +  shift )", 12, INK, 700, extra=MONO),
      rect(24, 378, 14, 12, "#eef4fa", BLUE, 1.1, 2), t(46, 388, "learned by the model", 10.5, MID),
      rect(210, 378, 14, 12, "#fffbeb", YEL, 1.1, 2), t(232, 388, "measured and supplied", 10.5, MID),
      rect(400, 378, 14, 12, "#ffffff", "#cbd5e1", 1.1, 2, 'stroke-dasharray="3 2"'), t(422, 388, "outside the model's question", 10.5, MID)]
svg("conditional-baseline-and-shift.svg", 406,
    "Which model learns the starting point and which learns the shift",
    "A grid with four models as rows and two columns: the starting point, meaning how a position is used before "
    "anything is done, and the shift, meaning how that changes under an intervention. M2-S learns a starting point "
    "pooled over tissues and models no shift. A conditional M2 would learn the starting point for a stated tissue and "
    "models no shift. M4K-S takes the starting point as a measurement from control cells and learns the shift for a "
    "stated regulator. The two together would learn both, covering any cell type under an intervention. Usage under "
    "an intervention is the sigmoid of the log-odds of the starting point plus the shift.",
    "TWO PIECES OF ONE PREDICTION", b)

# ───────────────────────── 15. the same machine, two conditions ─────────────────────────
def machine(y0, title, sub_, cond1, cond2, start1, start2, out1, out2):
    out = [t(24, y0 + 4, title, 12.5, INK, 700), t(24, y0 + 20, sub_, 10.5, MUTE)]
    out += box(24, y0 + 34, 190, 42, "The condition", cond1, fill="#eef4fa", stroke=BLUE, ink=BLUE_D)
    out += box(24, y0 + 86, 190, 42, "The starting point", start1, fill="#fffbeb", stroke=YEL, ink="#8a6d1f")
    out += box(262, y0 + 34, 218, 42, "M2-S trunk, adjusted", cond2)
    out += box(528, y0 + 60, 126, 42, "Add in log-odds", "starting point + shift")
    out += box(700, y0 + 60, 136, 42, out1, out2, fill="#eef4fa", stroke=BLUE, ink=BLUE_D)
    out += [arrow([(214, y0 + 55), (262, y0 + 55)]), arrow([(480, y0 + 55), (528, y0 + 72)]),
            t(504, y0 + 50, "shift", 10, MUTE, 400, "middle"),
            arrow([(214, y0 + 107), (490, y0 + 107), (528, y0 + 92)]), arrow([(654, y0 + 81), (700, y0 + 81)], BLUE, 1.5, "b"),
            t(352, y0 + 122, start2, 10, MUTE, 400, "middle")]
    return out

b = machine(62, "M4K-S, as designed", "the condition is a change: one regulator removed",
            "which regulator was removed", "scale and shift per channel",
            "usage in control cells", "measured", "Usage after", "the knockdown")
b += [line(24, 208, 836, 208, RULE, 1.3)]
b += machine(228, "Conditional M2, written the same way", "the condition is a state: which tissue",
             "which tissue", "scale and shift per channel",
             "usage pooled over other tissues", "measured from reads", "Usage in", "that tissue")
b += [t(24, 386, "Same trunk, same adjustment, same way of adding a shift. What changes is what the condition describes and what the starting point is.", 10.5, MID)]
svg("conditional-same-machine.svg", 402,
    "M4K-S and a conditional M2 drawn as the same machine with different conditions",
    "Two rows with identical layout. In the first, M4K-S: the condition is which regulator was removed, it adjusts "
    "the M2-S trunk with a scale and shift per channel to produce a shift, the starting point is usage measured in "
    "control cells, and the two are added in log-odds to give usage after the knockdown. In the second, a "
    "conditional M2 written the same way: the condition is which tissue, the starting point is usage pooled over "
    "tissues, and the output is usage in that tissue. The trunk, the adjustment and the addition are the same.",
    "THE SAME MACHINE, TWO KINDS OF CONDITION", b)

# ───────────────────────── 16. system architecture (layered, decorative) ─────────────────────────
def system_architecture():
    W, H = 860, 668
    bands = [
        (60, 86, "WHAT GOES IN", ("#f8fafc", "#e9eef4", "#64748b"), None, [
            ("Genome sequence", ["windows of DNA"]),
            ("Annotations", ["MANE &#183; Ensembl &#183; GENCODE", "the training labels"]),
            ("Measured evidence", ["conservation &#183; chromatin", "RNA-seq reads &#183; protein binding"]),
            ("Perturbation experiments", ["treated and control RNA-seq", "the labels for M4"])]),
        (172, 86, "TWO READINGS OF EVERY NUCLEOTIDE, COMPUTED ONCE", ("#fffdf3", "#fdf1c9", "#d4a514"), None, [
            ("Base model (a slot)", ["SpliceAI &#183; OpenSpliceAI &#183; SpliceBERT-derived", "3 scores per nucleotide"]),
            ("Evidence extractor", ["aligns every track to the sequence", "9 channels per nucleotide"]),
            ("Gene cache", ["sequence, scores, channels and labels", "one file per gene, packed into shards"])]),
        (284, 100, "ONE NETWORK, FOUR QUESTIONS", ("#f3f8fd", "#d9e7f4", "#3572a5"),
         "two encoders &#183; fusion &#183; blend with the base scores", [
            ("M1 &#183; canonical", ["sites every reference lists", "labels: MANE"]),
            ("M2 &#183; alternative", ["sites outside the reference", "labels: Ensembl"]),
            ("M3 &#183; novel", ["sites in no annotation", "labels: junction reads"]),
            ("M4 &#183; change", ["sites a perturbation induces", "labels: paired experiments"])]),
        (410, 88, "HOW IT IS JUDGED", ("#f3faf6", "#d8eee1", "#27ae60"), None, [
            ("Every position counts", ["PR-AUC over all nucleotides"]),
            ("Own operating point", ["each model at its best-F1 threshold"]),
            ("Held-out genes", ["unseen chromosomes,", "close relatives removed"]),
            ("Independent truth", ["discovery scored on evidence", "the model never trained on"])]),
        (524, 88, "WHERE IT IS USED", ("#f8f4fc", "#e6dbf3", "#8e5bbf"), None, [
            ("Lab UI", ["genome view &#183; novel-site explorer", "metrics dashboard"]),
            ("Variant scoring", ["reference against altered sequence"]),
            ("Agentic layer", ["gathers outside evidence", "on candidate sites"])]),
    ]
    flows = [(146, None), (258, "sequence + 3 scores + 9 channels, per nucleotide"),
             (384, "refined scores, in the base model's format"), (498, "promoted models")]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">',
         '<title id="t">The meta-layer system, from inputs to use</title>',
         '<desc id="d">Five layers read top to bottom. What goes in: genome sequence, annotations that supply training labels, '
         'measured evidence, and perturbation experiments. Two readings of every nucleotide computed once: a pluggable base '
         'model giving three scores, an evidence extractor giving nine channels, and a per-gene cache. One network asked four '
         'questions: M1 canonical, M2 alternative, M3 novel and M4 change, whose output is a change in usage. How it is judged: every position '
         'counts, each model at its own threshold, held-out genes, and independent truth for discovery. Where it is used: the '
         'Lab UI, variant scoring and the agentic layer.</desc>',
         '<defs>']
    for i, (_, _, _, (c1, c2, _), _, _) in enumerate(bands):
        o.append(f'<linearGradient id="g{i}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient>')
    o += ['<linearGradient id="helix" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#64748b"/><stop offset="0.5" stop-color="#3572a5"/><stop offset="1" stop-color="#8e5bbf"/></linearGradient>',
          '<filter id="sh" x="-5%" y="-10%" width="110%" height="130%"><feDropShadow dx="0" dy="1.2" stdDeviation="1.6" flood-color="#0f172a" flood-opacity="0.13"/></filter>',
          f'<marker id="dn" viewBox="0 0 10 10" refX="5" refY="8" markerWidth="7" markerHeight="7" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker>',
          '</defs>', f'<rect width="{W}" height="{H}" fill="#ffffff"/>', f'<g font-family="{FONT}">',
          t(24, 30, "THE META-LAYER SYSTEM, FROM INPUTS TO USE", 11.5, MID, 700, extra='letter-spacing="1.1"'),
          line(24, 40, 836, 40, RULE)]
    # decorative double helix down the left margin
    ys = np.linspace(60, 612, 200)
    amp, cx, period = 13, 42, 66
    s1 = cx + amp * np.sin(2 * np.pi * (ys - 60) / period)
    s2 = cx - amp * np.sin(2 * np.pi * (ys - 60) / period)
    for k in range(0, len(ys), 5):
        o.append(f'<line x1="{s1[k]:.1f}" y1="{ys[k]:.1f}" x2="{s2[k]:.1f}" y2="{ys[k]:.1f}" stroke="#cbd5e1" stroke-width="1.1"/>')
    for sarr in (s1, s2):
        o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sarr, ys))}" fill="none" stroke="url(#helix)" stroke-width="2.2" stroke-opacity="0.75"/>')
    for i, (y, h, label, (_, _, acc), pill_text, cards) in enumerate(bands):
        o += [f'<rect x="78" y="{y}" width="758" height="{h}" rx="10" fill="url(#g{i})" stroke="{acc}" stroke-opacity="0.35" stroke-width="1"/>',
              f'<circle cx="78" cy="{y + h / 2}" r="13" fill="{acc}"/>', t(78, y + h / 2 + 4.5, str(i + 1), 12.5, "#ffffff", 700, "middle"),
              t(104, y + 19, label, 9.8, acc if i else MUTE, 700, extra='letter-spacing="1"')]
        if pill_text:
            o += [rect(540, y + 7, 284, 18, "#ffffff", acc, 1, 9, 'stroke-opacity="0.5"'), t(682, y + 20, pill_text, 9.6, acc, 600, "middle")]
        n = len(cards)
        cw = (720 - 12 * (n - 1)) / n
        for j, (title, subs) in enumerate(cards):
            x = 104 + j * (cw + 12)
            ch = h - 38
            dashed = title.startswith("M4")
            o.append(f'<rect x="{x:.1f}" y="{y + 28}" width="{cw:.1f}" height="{ch}" rx="7" fill="#ffffff" filter="url(#sh)"'
                     + (f' stroke="{acc}" stroke-width="1.2" stroke-dasharray="5 4"' if dashed else "") + '/>')
            ty = y + 28 + (ch - (15 + 12.5 * len(subs))) / 2 + 13
            o.append(t(x + cw / 2, ty, title, 11.5, INK, 700, "middle"))
            for k, sline in enumerate(subs):
                o.append(t(x + cw / 2, ty + 15 + k * 12.5, sline, 9.6, MUTE, 400, "middle"))
    for y, lab in flows:
        o.append(f'<line x1="457" y1="{y + 3}" x2="457" y2="{y + 23}" stroke="{LINE}" stroke-width="1.6" marker-end="url(#dn)"/>')
        if lab:
            wpx = len(lab.replace("&#183;", ".")) * 5.1 + 18
            o += [rect(470, y + 5, round(wpx), 16, "#ffffff", "#e2e8f0", 1, 8), t(470 + wpx / 2, y + 16.5, lab, 9.4, MUTE, 400, "middle")]
    o += [t(78, 638, "The base model is frozen and its scores are computed once. Everything in layers 3 to 5 reads the same three-score format,", 10.5, MID),
          t(78, 654, "so a base model can be swapped without changing their code. M4 is the one model whose output is a change, not a score.", 10.5, MUTE),
          '</g>', '</svg>']
    (OUT / "meta-layer-system-architecture.svg").write_text("\n".join(o) + "\n")
    print("wrote meta-layer-system-architecture.svg")


system_architecture()
