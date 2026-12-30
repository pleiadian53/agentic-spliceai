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
svg("meta-layer-overview.svg", 384,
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
svg("meta-layer-evidence-channels.svg", 424,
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
      t(348, 345, "the base model's scores also go straight to the blend, as a prior", 10.5, BLUE_D, 400, "middle")]
svg("meta-layer-network.svg", 372,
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
b.append(line(500, 60, 500, 366, RULE, 1.4))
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
      t(542, 344, "network and the base model to lean the same way.", 10.5, MID)]
svg("meta-layer-blend.svg", 382,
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
b += [line(430, 60, 430, 312, RULE, 1.4)]
svg("meta-layer-junction-role.svg", 326,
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
b += [t(460, 298, "Step 1 is learned. Step 2 is an exact lookup.", 10.5, MID)]
svg("m3-recognise-then-look-up.svg", 326,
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
b += [t(24, 290, "darker bar = more certain: more independent curation stands behind the site", 10.5, MUTE)]
svg("annotation-tiers.svg", 308,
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
      rect(330, 348, 14, 14, "#eef4fa", BLUE, 1.1, 3), t(352, 359, "what a useful prediction has to say", 10.5, MID)]
svg("label-ladder.svg", 378,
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
svg("junction-pairing-ambiguity.svg", 390,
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
      line(430, 60, 430, 344, RULE, 1.4),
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
b += [t(X(2) + 10, Y(0.5) - 8, "this model", 10.5, BLUE_D, 700), t(816, Y(0.2) + 16, "random ranking: 0.20", 10.5, RED_D, 700, "end")]
svg("pr-auc-walk.svg", 362,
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
svg("base-model-slot.svg", 302,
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
svg("conditional-m2-one-position.svg", 316,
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
svg("conditional-same-machine.svg", 372,
    "M4K-S and a conditional M2 drawn as the same machine with different conditions",
    "Two rows with identical layout. In the first, M4K-S: the condition is which regulator was removed, it adjusts "
    "the M2-S trunk with a scale and shift per channel to produce a shift, the starting point is usage measured in "
    "control cells, and the two are added in log-odds to give usage after the knockdown. In the second, a "
    "conditional M2 written the same way: the condition is which tissue, the starting point is usage pooled over "
    "tissues, and the output is usage in that tissue. The trunk, the adjustment and the addition are the same.",
    "THE SAME MACHINE, TWO KINDS OF CONDITION", b)

# ───────────────────────── 16. system architecture (layered, decorative) ─────────────────────────
def system_architecture():
    W, H = 860, 628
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
    o += ['</g>', '</svg>']
    (OUT / "meta-layer-system-architecture.svg").write_text("\n".join(o) + "\n")
    print("wrote meta-layer-system-architecture.svg")


system_architecture()

# ───────────────────────── 17. the workflow pipeline ─────────────────────────
def stage_card(x, y, num, title, writes, color, w=124, h=94):
    return [rect(x, y, w, h, "#ffffff", color, 1.4, 7), f'<circle cx="{x + 18}" cy="{y + 18}" r="11" fill="{color}"/>',
            t(x + 18, y + 22, num, 10.5 if len(num) > 1 else 11.5, "#ffffff", 700, "middle"),
            t(x + 36, y + 22, title[0], 11, INK, 700), t(x + 12, y + 40, title[1], 11, INK, 700) if title[1] else "",
            t(x + 12, y + 60, "writes", 8.6, LINE, 700, extra='letter-spacing="0.8"'),
            *[t(x + 12, y + 73 + 11 * k, w_, 8.8, MID, 400, extra=MONO) for k, w_ in enumerate(writes.split("|"))]]

main = [("1", ("Labels", ""), "splice_sites_|enhanced.tsv", "#64748b"),
        ("2", ("Base scores", ""), "predictions_{chrom}", "#d4a514"),
        ("3", ("Evidence", "and features"), "analysis_sequences", "#d4a514"),
        ("4-5", ("Training", "M1-S, M2-S"), "best.pt, config.pt", BLUE),
        ("6", ("Evaluation", ""), "eval_results.json", GREEN),
        ("7", ("Reporting", "and promotion"), "MANIFEST, registry", "#8e5bbf")]
b = [t(24, 62, "The main path: canonical and alternative sites", 12.5, INK, 700)]
for i, (num, title, writes, color) in enumerate(main):
    x = 24 + i * 138
    b += stage_card(x, 76, num, title, writes, color)
    if i < 5:
        b.append(arrow([(x + 124, 123), (x + 138, 123)]))
b += [t(24, 222, "The branch for novel sites", 12.5, INK, 700), t(24, 238, "reuses stages 1 to 3, then has", 10.5, MUTE),
      t(24, 252, "its own labels, training and test", 10.5, MUTE),
      arrow([(362, 170), (362, 216), (438, 216)], GREEN, 1.5, "a")]
for i, (num, title, writes) in enumerate([("9", ("Label curation", ""), "m3_labels/*.parquet"), ("10", ("Training", "M3"), "m3_v1/"),
                                          ("11", ("Evaluation", "independent truth"), "m3_eval_metrics.json")]):
    x = 438 + i * 138
    b += stage_card(x, 204, num, title, writes, GREEN)
    if i < 2:
        b.append(arrow([(x + 124, 251), (x + 138, 251)]))
b += [rect(300, 318, 536, 26, "#f8fafc", "#cbd5e1", 1.1, 6, 'stroke-dasharray="5 4"'),
      t(568, 335, "8  &#183;  optional: run the compute-heavy stages (3 to 6, and 9 to 11) on a GPU pod", 10.5, MID, 600, "middle")]
svg("workflow-pipeline.svg", 360,
    "The meta-layer workflow: seven stages on the main path and a three-stage branch for novel sites",
    "The main path runs left to right: stage 1 builds labels, stage 2 computes base scores, stage 3 builds evidence and "
    "features, stages 4 and 5 train M1-S and M2-S, stage 6 evaluates and stage 7 reports and promotes. A branch for "
    "novel sites leaves after stage 3 and has its own label curation, training and evaluation, stages 9 to 11. Stage 8 "
    "is optional: running the compute-heavy stages on a GPU pod.",
    "FROM AN ANNOTATION FILE TO A PROMOTED MODEL", b)

# ───────────────────────── 18. the gene split ─────────────────────────
TEST_CHROMS = {"1", "3", "5", "7", "9"}
b = [t(24, 64, "The 24 chromosomes", 12.5, INK, 700)]
for i, c in enumerate([str(k) for k in range(1, 23)] + ["X", "Y"]):
    x = 24 + i * 33.9
    hot = c in TEST_CHROMS
    b += [rect(x, 76, 29, 30, RED_BG if hot else "#eaf1f8", RED if hot else "#b6cbe0", 1.3, 5),
          t(x + 14.5, 96, c, 11, RED_D if hot else BLUE_D, 700, "middle")]
for x, title, color, lines_ in [
        (24, "Training", BLUE, ["Genes on the other 19 chromosomes.", "The model learns from these."]),
        (300, "Validation", "#8e5bbf", ["One gene in ten from the training", "chromosomes, set aside.", "Used to pick the best epoch."]),
        (576, "Test", RED, ["Every gene on chromosomes 1, 3, 5,", "7 and 9. Never used in training.", "Scored once, at Stage 6."])]:
    b += [rect(x, 126, 260, 82, "#ffffff", color, 1.4, 7), rect(x, 126, 6, 82, color, None, 0, 3),
          t(x + 20, 148, title, 12, INK, 700)]
    b += [t(x + 20, 166 + 14 * k, s, 10.5, MID) for k, s in enumerate(lines_)]
b += [rect(24, 224, 812, 44, YEL_BG, YEL, 1.2, 7),
      t(40, 243, "Close relatives are removed.", 11, INK, 700),
      t(206, 243, "A test gene whose sequence closely matches a training gene is dropped; a validation gene", 10.8, MID),
      t(40, 259, "like that is moved back into training. A near-copy of a gene the model has seen then cannot inflate a score.", 10.8, MID)]
svg("gene-split.svg", 286,
    "How genes are divided into training, validation and test sets",
    "The 24 chromosomes are shown as a row. Chromosomes 1, 3, 5, 7 and 9 are highlighted: every gene on them is test "
    "data. Genes on the other 19 chromosomes are training data, except one in ten, which is set aside for validation. "
    "A test gene that closely matches a training gene in sequence is dropped, and a validation gene like that is "
    "moved back into training.",
    "WHICH GENES TRAIN, WHICH VALIDATE, WHICH TEST", b)

# ───────────────────────── 19. one gene in the cache ─────────────────────────
GX0, GX1 = 250, 824
b = [t(24, 64, "One file per gene, four arrays, all the same length as the gene", 12.5, INK, 700)]
rows = [(84, 20, "sequence", "DNA sequence", "one letter per nucleotide"),
        (124, 30, "base_scores", "Base model scores", "donor, acceptor, neither"),
        (174, 54, "mm_features", "Evidence channels", "9 per nucleotide (7 for M3-S)"),
        (248, 20, "labels", "Labels", "donor, acceptor or neither")]
for y, h, arr, name, sub in rows:
    b += [t(24, y + 13, name, 11.5, INK, 700), t(24, y + 27, sub, 10, MUTE),
          t(GX0 - 12, y + 13, arr, 9.6, MID, 400, "end", MONO)]
# sequence letters
seq_s = "GCTAGGTAAGTCCTTGACCATTTCAGGATCCGTAAGCTTACGGATCTTTCCAGGTTACGATCGGTAAGACT"
b.append(rect(GX0, 84, GX1 - GX0, 20, "#f8fafc", "#cbd5e1", 1, 3))
b += [t(GX0 + 6 + k * 8.05, 98, ch, 9, MUTE, 400, "middle", MONO) for k, ch in enumerate(seq_s)]
# base scores: three thin rows with peaks at two sites
SITES = [(366, "d"), (452, "a"), (610, "d"), (706, "a")]
for k, (lab, col) in enumerate([("d", BLUE), ("a", RED), ("n", "#cbd5e1")]):
    yy = 124 + k * 10
    b.append(rect(GX0, yy, GX1 - GX0, 8, "#f8fafc", "#e2e8f0", 0.8, 2))
    if lab == "n":
        b.append(rect(GX0, yy, GX1 - GX0, 8, "#e2e8f0", None, 0, 2))
        b += [rect(sx - 4, yy, 8, 8, "#f8fafc", None, 0, 0) for sx, _ in SITES]
    else:
        b += [rect(sx - 3, yy, 6, 8, col, None, 0, 1) for sx, kind in SITES if kind == lab]
# evidence channels: 9 thin rows of soft blocks
import random as _r
_r.seed(7)
for k in range(9):
    yy = 174 + k * 6
    b.append(rect(GX0, yy, GX1 - GX0, 4.4, "#f1f5f9", None, 0, 1))
    xx = GX0 + _r.randint(0, 40)
    while xx < GX1 - 30:
        w_ = _r.randint(10, 46)
        b.append(rect(xx, yy, min(w_, GX1 - xx), 4.4, ["#f2d58a", "#c9b3e0", "#a9d9bd"][k // 3], None, 0, 1))
        xx += w_ + _r.randint(18, 90)
# labels
b.append(rect(GX0, 248, GX1 - GX0, 20, "#f8fafc", "#cbd5e1", 1, 3))
b += [rect(sx - 3, 248, 6, 20, BLUE if kind == "d" else RED, None, 0, 1) for sx, kind in SITES]
# window bracket
WX0, WX1 = 384, 520
b += [rect(WX0, 78, WX1 - WX0, 196, "none", INK, 1.5, 4, 'stroke-dasharray="5 4"'),
      t((WX0 + WX1) / 2, 292, "one training window", 11, INK, 700, "middle"),
      t((WX0 + WX1) / 2, 306, "5,001 nucleotides", 10.5, MUTE, 400, "middle"),
      rect(560, 282, 12, 10, BLUE, None, 0, 2), t(578, 291, "donor", 10.5, MID),
      rect(624, 282, 12, 10, RED, None, 0, 2), t(642, 291, "acceptor", 10.5, MID)]
svg("gene-cache-entry.svg", 322,
    "What the training cache holds for one gene",
    "Four aligned arrays for one gene: the DNA sequence, the base model's three scores per nucleotide, nine evidence "
    "channels per nucleotide (seven for M3-S), and a label per nucleotide. A dashed box marks one training window of "
    "5,001 nucleotides cut from the gene.",
    "WHAT THE CACHE HOLDS FOR ONE GENE", b)

# ───────────────────────── 20. the M3 label tables ─────────────────────────
def pool_row(y, src1, src2, fname, role1, role2, color):
    return [rect(24, y, 232, 40, "#f8fafc", "#cbd5e1", 1.2, 6), t(36, y + 17, src1, 11, INK, 700), t(36, y + 31, src2, 9.8, MUTE),
            arrow([(256, y + 20), (290, y + 20)]),
            rect(292, y, 214, 40, "#ffffff", color, 1.4, 6), t(304, y + 24, fname, 10.2, INK, 700, extra=MONO),
            t(522, y + 17, role1, 11, INK, 700), t(522, y + 31, role2, 9.8, MUTE)]

b = [rect(280, 54, 556, 164, "#f3f7fb", "#b6cbe0", 1.1, 8), t(824, 70, "USED IN TRAINING", 9.5, BLUE_D, 700, "end", 'letter-spacing="0.9"'),
     rect(280, 252, 556, 116, GREEN_BG, "#a9d9bd", 1.1, 8), t(824, 268, "HELD OUT AS TRUTH", 9.5, GREEN_D, 700, "end", 'letter-spacing="0.9"')]
b += pool_row(76, "Short-read junctions", "SpliceVault, plus GTEx junctions", "positives_pooled.parquet",
              "Positives for M3-S", "novel sites with read support", BLUE)
b += pool_row(122, "Existing annotation", "GENCODE and RefSeq, combined", "annotation_mask.parquet",
              "Known sites, set aside", "skipped in the loss; removed from calls", BLUE)
b += pool_row(168, "Feature tables from Stage 3", "positions the base model proposes", "candidate_labels.parquet",
              "Real or artifact, for M3-R", "negatives matched on base score", BLUE)
b += pool_row(274, "Long-read transcripts", "ENCODE, full-length reads", "longread_truth_novel.parquet",
              "Truth set D1", "novel junctions seen in long reads", GREEN)
b += pool_row(320, "Disease catalogs", "SF3B1, knockdowns, TDP-43", "disease_anchors.parquet",
              "Truth set D2", "cryptic sites from disease studies", GREEN)
b += [arrow([(399, 252), (399, 222)], RED, 1.6, "r"),
      t(412, 240, "a truth site is never used as a training negative", 10.8, RED_D, 700)]
DEFS_R = DEFS.replace("</defs>", f'<marker id="r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                      f'orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{RED}"/></marker></defs>')
_DEFS_KEEP, DEFS = DEFS, DEFS_R
svg("m3-label-tables.svg", 388,
    "The five tables built for M3, and which are used for training and which are held out",
    "Five rows, each a source, the table built from it and its role. Three tables are used in training: positives "
    "from short-read junctions, a mask of already-annotated sites, and candidate labels for M3-R. Two are held out as "
    "truth: novel junctions from long reads (D1) and cryptic sites from disease studies (D2). An arrow marks that "
    "a truth site is never used as a training negative.",
    "FIVE TABLES: THREE FOR TRAINING, TWO KEPT ASIDE AS TRUTH", b)
DEFS = _DEFS_KEEP

# ═════════════════════════ base-layer figures ═════════════════════════
# ───────────────────────── 21. one gene, two base models ─────────────────────────
G0, G1, PX0, PX1 = 18906320, 18912088, 70, 810
gx = lambda p: PX0 + (p - G0) / (G1 - G0) * (PX1 - PX0)
DG_EXONS = [(18906320, 18906484), (18906565, 18906725), (18910172, 18910272), (18910888, 18911028), (18911540, 18912088)]
DG_SITES = [(18906484, "d"), (18906565, "a"), (18906725, "d"), (18910172, "a"), (18910272, "d"), (18910888, "a"), (18911028, "d"), (18911540, "a")]
DG_SCORES = {"OpenSpliceAI": [0.998, 0.987, 0.980, 0.993, 0.983, 0.994, 0.994, 0.965],
             "SpliceBERT-derived predictor": [0.902, 0.665, 0.988, 0.970, 0.915, 0.959, 0.949, 0.912]}
b = [t(24, 64, "The gene DGCR6 on chromosome 22: five exons, eight splice sites", 12.5, INK, 700),
     line(PX0, 90, PX1, 90, LINE, 1.6)]
for k, (s, e) in enumerate(DG_EXONS):
    b += [rect(gx(s), 81, max(gx(e) - gx(s), 4), 18, "#e2e8f0", "#94a3b8", 1.1, 2),
          t((gx(s) + gx(e)) / 2, 114, str(k + 1), 9.8, MUTE, 400, "middle")]
b.append(t(PX1 + 6, 114, "exon", 9.8, MUTE))
for row, (name, scores) in enumerate(DG_SCORES.items()):
    base = 214 + row * 108
    b += [t(24, base - 78, name, 11.5, INK, 700), line(PX0, base, PX1, base, LINE, 1.3),
          line(PX0, base - 35, PX1, base - 35, RULE, 1, 'stroke-dasharray="3 4"'),
          t(PX0 - 8, base + 4, "0", 9.5, MUTE, 400, "end"), t(PX0 - 8, base - 31, "0.5", 9.5, MUTE, 400, "end"),
          t(PX0 - 8, base - 66, "1", 9.5, MUTE, 400, "end")]
    for (pos, kind), sc in zip(DG_SITES, scores):
        col = BLUE if kind == "d" else RED
        b += [line(gx(pos), base, gx(pos), base - 70 * sc, col, 2.2), f'<circle cx="{gx(pos):.1f}" cy="{base - 70 * sc:.1f}" r="3.4" fill="{col}"/>']
b += [rect(70, 338, 12, 10, BLUE, None, 0, 2), t(88, 347, "donor score", 10.5, MID),
      rect(170, 338, 12, 10, RED, None, 0, 2), t(188, 347, "acceptor score", 10.5, MID),
      t(300, 347, "each stem: the score at one annotated splice site", 10.5, MUTE)]
svg("base-layer-one-gene-two-models.svg", 366,
    "Two base models scoring the same gene",
    "The gene DGCR6 drawn with its five exons. Below it, two panels show the scores two base models give at the "
    "gene's eight annotated splice sites: OpenSpliceAI and a predictor built on SpliceBERT. In both panels all eight "
    "sites score well above 0.5, and no other position in the gene does.",
    "ONE GENE, TWO BASE MODELS, THE SAME KIND OF OUTPUT", b)

# ───────────────────────── 22. blocks with context ─────────────────────────
b = [t(24, 64, "1. The gene is cut into blocks of 5,000 nucleotides", 12.5, INK, 700)]
for k in range(3):
    x = 60 + k * 214
    b += [rect(x, 78, 210, 26, "#eaf1f8" if k != 1 else "#cfe0f1", BLUE if k == 1 else "#b6cbe0", 1.4 if k == 1 else 1.1, 4),
          t(x + 105, 95, f"block {k + 1}", 11, BLUE_D if k == 1 else MID, 700 if k == 1 else 400, "middle")]
b += [rect(702, 78, 100, 26, "#ffffff", "#cbd5e1", 1.1, 4, 'stroke-dasharray="4 3"'), t(752, 95, "blank fill", 10, MUTE, 400, "middle"),
      t(60, 122, "start of gene", 10, MUTE), t(700, 122, "end of gene", 10, MUTE, 400, "end"),
      t(24, 164, "2. Each block is shown to the model with its surroundings", 12.5, INK, 700),
      rect(60, 180, 214, 34, "#f8fafc", "#cbd5e1", 1.1, 4), t(167, 201, "5,000 before", 10.5, MUTE, 400, "middle"),
      rect(274, 180, 214, 34, "#cfe0f1", BLUE, 1.5, 4), t(381, 201, "block 2: 5,000 nucleotides", 11, BLUE_D, 700, "middle"),
      rect(488, 180, 214, 34, "#f8fafc", "#cbd5e1", 1.1, 4), t(595, 201, "5,000 after", 10.5, MUTE, 400, "middle"),
      t(716, 194, "15,000 in", 10.5, MID, 700), t(716, 208, "(context = 10,000)", 9.8, MUTE),
      arrow([(381, 214), (381, 246)], BLUE, 1.6, "b"),
      t(24, 240, "3. Scores come back", 12.5, INK, 700), t(24, 256, "for the block only", 12.5, INK, 700)]
for k, (lab, col) in enumerate([("donor", BLUE), ("acceptor", RED), ("neither", "#94a3b8")]):
    yy = 252 + k * 15
    b += [rect(274, yy, 214, 11, "#f8fafc", "#e2e8f0", 0.8, 2), t(498, yy + 9.5, lab, 10, MID)]
    if lab == "neither":
        b.append(rect(274, yy, 214, 11, "#e2e8f0", None, 0, 2))
        b += [rect(sx - 4, yy, 8, 11, "#f8fafc", None, 0, 0) for sx in (318, 402, 446)]
b += [rect(315, 252, 6, 11, BLUE, None, 0, 1), rect(443, 252, 6, 11, BLUE, None, 0, 1), rect(399, 267, 6, 11, RED, None, 0, 1),
      t(560, 262, "5,000 positions out,", 10.5, MID, 700), t(560, 276, "three probabilities each", 9.8, MUTE)]
svg("base-layer-blocks.svg", 308,
    "How a gene is cut into blocks and shown to the model with context",
    "A gene is cut into consecutive blocks of 5,000 nucleotides, with blank fill completing the last block. Each block "
    "is given to the model together with the 5,000 nucleotides before it and the 5,000 after it, 15,000 in all. The "
    "model returns three probabilities, donor, acceptor and neither, for each of the 5,000 positions of the block only.",
    "FROM A GENE TO PER-NUCLEOTIDE SCORES", b)

# ───────────────────────── 23. index to coordinate, by strand ─────────────────────────
def strand_panel(x0, title, sub, coords, color):
    out = [t(x0, 64, title, 12.5, INK, 700), t(x0, 80, sub, 10.5, MUTE),
           t(x0, 112, "what the model returns", 10, MUTE), t(x0, 196, "where it belongs on the genome", 10, MUTE)]
    for k in range(5):
        cx = x0 + 30 + k * 66
        out += [rect(cx - 22, 120, 44, 26, "#ffffff", color, 1.3, 4), t(cx, 137, f"index {k}", 9.6, INK, 700, "middle")]
        gx_ = x0 + 30 + (coords[k] - 100) * 66
        out += [arrow([(cx, 146), (gx_, 176)], color, 1.3, "b" if color == BLUE else "a")]
    for k in range(5):
        cx = x0 + 30 + k * 66
        out += [rect(cx - 22, 204, 44, 26, "#f8fafc", "#cbd5e1", 1.1, 4), t(cx, 221, str(100 + k), 10.5, MID, 400, "middle", MONO)]
    return out

b = strand_panel(40, "A gene on the forward strand", "The model reads it left to right.", [100, 101, 102, 103, 104], BLUE)
b += strand_panel(460, "A gene on the reverse strand", "The model reads it right to left.", [104, 103, 102, 101, 100], "#94a3b8")
b += [line(430, 56, 430, 236, RULE, 1.2)]
svg("base-layer-strand-map.svg", 250,
    "How a model's output positions map back to genome coordinates on each strand",
    "Two panels for a five-nucleotide gene at coordinates 100 to 104. On the forward strand, output index 0 maps to "
    "coordinate 100 and index 4 to 104. On the reverse strand the order is mirrored: index 0 maps to 104 and index 4 "
    "to 100, because the gene is read from its higher coordinate to its lower one.",
    "FROM THE MODEL'S OUTPUT ORDER BACK TO GENOME COORDINATES", b)

# ───────────────────────── 24. components ─────────────────────────
def comp(x, y, w, h, title, sub=None, color="#cbd5e1", fill="#ffffff", mono=False, dash=False):
    out = [rect(x, y, w, h, fill, color, 1.3, 6, 'stroke-dasharray="5 4"' if dash else "")]
    out.append(t(x + w / 2, y + (h / 2 + 4 if not sub else h / 2 - 3), title, 11, INK, 700, "middle", MONO if mono else ""))
    if sub:
        out.append(t(x + w / 2, y + h / 2 + 12, sub, 9.6, MUTE, 400, "middle"))
    return out

b = [t(24, 66, "You ask by name", 11, MUTE), t(24, 150, "The registry finds", 11, MUTE), t(24, 164, "the model", 11, MUTE),
     t(24, 246, "Shared steps turn", 11, MUTE), t(24, 260, "a gene into scores", 11, MUTE), t(24, 338, "Everything", 11, MUTE),
     t(24, 352, "downstream reads", 11, MUTE), t(24, 366, "one table", 11, MUTE)]
b += comp(170, 52, 300, 40, "agentic-spliceai-base predict", "the command line", "#94a3b8", "#f8fafc", True)
b += comp(500, 52, 300, 40, 'get_predictor("openspliceai")', "Python", "#94a3b8", "#f8fafc", True)
b += [arrow([(320, 92), (320, 126)]), arrow([(650, 92), (650, 126)])]
for k, (name, sub_, dash) in enumerate([("openspliceai", "PyTorch, 5 models", False), ("spliceai", "TensorFlow, 5 models", False),
                                        ("splicebert_classifier", "foundation model + head", False), ("your model", "one adapter", True)]):
    b += comp(170 + k * 160, 128, 150, 46, name, sub_, "#d4a514", "#fffbeb" if not dash else "#ffffff", True, dash)
b += [arrow([(485, 174), (485, 208)])]
for k, (title, sub_) in enumerate([("Gene sequences", "annotation + genome"), ("Windows with context", "sized for the model"),
                                   ("Run the model", "average the ensemble"), ("Map to coordinates", "by strand")]):
    b += comp(170 + k * 160, 210, 150, 46, title, sub_, BLUE, "#f3f7fb")
    if k < 3:
        b.append(arrow([(320 + k * 160, 233), (330 + k * 160, 233)], BLUE, 1.4, "b"))
b += [arrow([(485, 256), (485, 290)])]
b += comp(170, 292, 300, 58, "chrom, position, donor_prob, acceptor_prob", "one row per nucleotide", GREEN, GREEN_BG, True)
for k, name in enumerate(["the meta layer", "evaluation", "the Lab UI"]):
    b += comp(500 + k * 102, 302, 96, 38, name, None, "#cbd5e1", "#ffffff")
b += [arrow([(470, 321), (498, 321)], GREEN, 1.4, "a")]
svg("base-layer-components.svg", 372,
    "The parts of the base layer and how a request flows through them",
    "A request made on the command line or in Python names a predictor. The registry finds it among openspliceai, "
    "spliceai, splicebert_classifier or a model you add. Shared steps then extract gene sequences, cut them into "
    "windows with context, run the model and map the output to genome coordinates. The result is one table with a "
    "row per nucleotide, which the meta layer, evaluation and the Lab UI all read.",
    "THE BASE LAYER ON ONE PAGE", b)

# ───────────────────────── 25. two reasons for low recall ─────────────────────────
def recall_panel(x0, title, sites, peaks, extra, caption1, caption2):
    out = [t(x0, 64, title, 12.5, INK, 700), line(x0, 170, x0 + 360, 170, LINE, 1.5),
           t(x0, 196, "the answer key", 10, MUTE), t(x0, 96, "the model's scores", 10, MUTE)]
    for sx in sites:
        out.append(f'<circle cx="{x0 + sx}" cy="170" r="5.5" fill="{GREEN}"/>')
    for sx in extra:
        out.append(f'<circle cx="{x0 + sx}" cy="170" r="5.5" fill="#ffffff" stroke="{RED}" stroke-width="1.8"/>')
    for px in peaks:
        out += [line(x0 + px, 168, x0 + px, 112, BLUE, 2.4), f'<circle cx="{x0 + px}" cy="112" r="3.6" fill="{BLUE}"/>']
    out += [t(x0, 222, caption1, 10.8, MID), t(x0, 238, caption2, 10.8, MID)]
    return out

b = recall_panel(40, "More transcripts in the answer key", [40, 120, 230, 320], [40, 120, 230, 320], [80, 180, 275],
                 "The peaks sit exactly on the sites the model learned.", "The extra sites come from other transcripts and get no score.")
b += recall_panel(460, "A coordinate shift", [40, 120, 230, 320], [52, 132, 242, 332], [],
                  "Every peak misses its site by the same small distance.", "Often on one strand only.")
b += [line(430, 56, 430, 244, RULE, 1.2),
      f'<circle cx="46" cy="268" r="5.5" fill="{GREEN}"/>', t(58, 272, "site the model was trained on", 10.5, MID),
      f'<circle cx="246" cy="268" r="5.5" fill="#ffffff" stroke="{RED}" stroke-width="1.8"/>', t(258, 272, "site from another transcript", 10.5, MID),
      line(446, 274, 446, 260, BLUE, 2.4), t(456, 272, "a high score", 10.5, MID)]
svg("base-layer-low-recall.svg", 290,
    "Two different reasons a base model can appear to miss sites",
    "Left: the answer key lists more sites than the model was trained on. The model's peaks sit exactly on the sites "
    "it learned, and the extra sites from other transcripts get no score. Right: a coordinate shift. Every peak is "
    "displaced from its site by the same small distance.",
    "TWO REASONS A BASE MODEL CAN SEEM TO MISS SITES", b)

# ───────────────────────── 26. the base layer in the whole system ─────────────────────────
BASE_C, BASE_BG, AG_C, AG_BG = "#d4a514", "#fffbeb", "#8e5bbf", "#f6f0fb"
b = [rect(24, 96, 150, 96, "#f8fafc", "#cbd5e1", 1.2, 8), t(99, 124, "A stretch of DNA", 11.5, INK, 700, "middle"),
     t(99, 148, "…CAGGTAAGT…", 11, MID, 400, "middle", MONO), t(99, 172, "a gene, a region,", 9.8, MUTE, 400, "middle"),
     t(99, 185, "a whole genome", 9.8, MUTE, 400, "middle"), arrow([(174, 144), (206, 144)])]
for x, title, color, bg, lines_, tag in [
        (208, "Base layer", BASE_C, BASE_BG, ["Scores every nucleotide:", "donor, acceptor or neither.", "Reads DNA sequence only."], "THIS SECTION"),
        (424, "Meta layer", BLUE, "#f3f7fb", ["Improves those scores", "using measured evidence", "about each position."], None),
        (640, "Agentic layer", AG_C, AG_BG, ["Checks candidate sites", "against literature and", "data, and reports back."], None)]:
    hot = tag is not None
    b += [rect(x, 78, 196, 132, bg, color, 2.2 if hot else 1.3, 9), rect(x, 78, 196, 30, color, None, 0, 9), rect(x, 98, 196, 10, color, None, 0, 0),
          t(x + 14, 98, title, 12.5, "#ffffff", 700)]
    b += [t(x + 14, 132 + 16 * k, s, 10.8, MID) for k, s in enumerate(lines_)]
    if hot:
        b.append(t(x + 182, 98, tag, 8.6, "#ffffff", 700, "end", 'letter-spacing="0.8"'))
b += [arrow([(404, 144), (422, 144)], BASE_C, 1.6, "a"), arrow([(620, 144), (638, 144)], BLUE, 1.6, "b"),
      t(306, 232, "what it hands on", 10, MUTE, 400, "middle"), arrow([(306, 210), (306, 222)], BASE_C, 1.4, "a")]
for k, (lab, col) in enumerate([("donor", BLUE), ("acceptor", RED), ("neither", "#94a3b8")]):
    yy = 242 + k * 14
    b += [rect(208, yy, 150, 10, "#f8fafc", "#e2e8f0", 0.8, 2), t(366, yy + 9, lab, 9.8, MID)]
    if lab == "neither":
        b.append(rect(208, yy, 150, 10, "#e2e8f0", None, 0, 2))
        b += [rect(sx - 4, yy, 8, 10, "#f8fafc", None, 0, 0) for sx in (246, 302)]
b += [rect(243, 242, 6, 10, BLUE, None, 0, 1), rect(299, 256, 6, 10, RED, None, 0, 1),
      t(208, 300, "three probabilities for every nucleotide", 10.2, MUTE)]
b += [t(480, 244, "Also read directly by", 10.5, MUTE)]
for k, (name, sub_) in enumerate([("Variant analysis", "scores before and after a change"), ("The Lab UI", "draws the scores along a gene")]):
    b += [rect(480 + k * 180, 254, 170, 44, "#ffffff", "#cbd5e1", 1.2, 6), t(492 + k * 180, 272, name, 11, INK, 700),
          t(492 + k * 180, 287, sub_, 9.6, MUTE)]
b += [line(404, 276, 478, 276, BASE_C, 1.4, 'stroke-dasharray="4 3"')]
svg("base-layer-in-the-system.svg", 322,
    "Where the base layer sits in the whole system",
    "DNA enters the base layer, which scores every nucleotide as donor, acceptor or neither using sequence alone. The "
    "meta layer improves those scores with measured evidence, and the agentic layer checks candidate sites against "
    "literature and data. Variant analysis and the Lab UI also read the base layer's scores directly.",
    "WHERE THE BASE LAYER SITS", b)

# ───────────────────────── 27. swapping the base model ─────────────────────────
b = [rect(24, 104, 140, 84, "#f8fafc", "#cbd5e1", 1.2, 8), t(94, 130, "DNA sequence", 11.5, INK, 700, "middle"),
     t(94, 152, "…CAGGTAAGT…", 10.5, MID, 400, "middle", MONO), t(94, 174, "L nucleotides", 9.8, MUTE, 400, "middle"),
     arrow([(164, 146), (196, 146)]),
     rect(198, 56, 256, 232, "#ffffff", BASE_C, 1.6, 10, 'stroke-dasharray="6 4"'),
     t(326, 76, "THE BASE-MODEL SLOT", 9.6, "#8a6d0f", 700, "middle", 'letter-spacing="1"')]
for k, (name, sub_, state) in enumerate([("OpenSpliceAI", "a convolutional network", "in"), ("SpliceAI", "a convolutional network", "out"),
                                         ("SpliceBERT + classifier", "a foundation model with a head", "out"), ("Your model", "anything that keeps the promise", "new")]):
    yy = 88 + k * 48
    hot = state == "in"
    b += [rect(212, yy, 228, 40, BASE_BG if hot else "#ffffff", BASE_C if hot else "#cbd5e1", 1.8 if hot else 1.1, 6,
               'stroke-dasharray="4 3"' if state == "new" else ""),
          t(224, yy + 17, name, 11, INK if hot else MID, 700), t(224, yy + 31, sub_, 9.4, MUTE)]
    if hot:
        b += [rect(384, yy + 11, 46, 18, BASE_C, None, 0, 9), t(407, yy + 24, "in use", 9, "#ffffff", 700, "middle")]
b += [t(326, 304, "swap any of them in", 10.2, MUTE, 400, "middle"), arrow([(454, 146), (488, 146)], BASE_C, 1.7, "a"),
      t(490, 66, "What comes out, whichever model is in the slot", 11.5, INK, 700)]
COLS = [("position", 490, 84), ("donor", 578, 76), ("acceptor", 658, 82), ("neither", 744, 76)]
for name, cx, w_ in COLS:
    b += [rect(cx, 78, w_ - 4, 22, "#eef2f7", None, 0, 3), t(cx + (w_ - 4) / 2, 93, name, 10, INK, 700, "middle")]
ROWS_ = [("18906482", "0.00", "0.00", "1.00", None), ("18906483", "0.00", "0.00", "1.00", None), ("18906484", "1.00", "0.00", "0.00", "d"),
         ("18906485", "0.00", "0.00", "1.00", None), ("…", "…", "…", "…", None), ("18906565", "0.00", "0.99", "0.01", "a")]
for r, (pos, d_, a_, n_, hot) in enumerate(ROWS_):
    yy = 104 + r * 24
    if hot:
        b.append(rect(490, yy, 326, 21, "#eaf1f8" if hot == "d" else RED_BG, None, 0, 3))
    for (name, cx, w_), val in zip(COLS, (pos, d_, a_, n_)):
        bold = (hot == "d" and name == "donor") or (hot == "a" and name == "acceptor")
        col = BLUE_D if (bold and hot == "d") else (RED_D if bold else MID)
        b.append(t(cx + (w_ - 4) / 2, yy + 15, val, 10, col, 700 if bold else 400, "middle", MONO))
b += [line(490, 250, 816, 250, RULE, 1), t(490, 268, "L rows, one per nucleotide. Three probabilities per row, summing to 1.", 10.2, MID),
      t(490, 284, "The third class means the nucleotide is not a splice site.", 10.2, MUTE)]
svg("base-model-swap.svg", 322,
    "Swapping the base model without changing anything downstream",
    "A DNA sequence of L nucleotides enters a slot. Four models are shown for the slot: OpenSpliceAI, which is in use, "
    "SpliceAI, a SpliceBERT model with a classifier, and a model you add. Whichever is in the slot, the output is the "
    "same: L rows, one per nucleotide, each with a donor, acceptor and neither probability that sum to 1.",
    "ANY MODEL CAN FILL THE SLOT IF ITS OUTPUT HAS THIS SHAPE", b)

# ───────────────────────── 28. gene span and transcript span ─────────────────────────
X0, XA0, XA1, X1 = 250, 350, 700, 800          # gene span runs X0..X1, the reference transcript XA0..XA1
b = [rect(X0, 52, XA0 - X0, 178, "#fffbeb", None, 0, 0), rect(XA1, 52, X1 - XA1, 178, "#fffbeb", None, 0, 0),
     t((X0 + XA0) / 2, 68, "only in the", 9.6, "#8a6d0f", 400, "middle"), t((X0 + XA0) / 2, 81, "gene span", 9.6, "#8a6d0f", 400, "middle"),
     t((XA1 + X1) / 2, 68, "only in the", 9.6, "#8a6d0f", 400, "middle"), t((XA1 + X1) / 2, 81, "gene span", 9.6, "#8a6d0f", 400, "middle"),
     t(24, 68, "direction of transcription", 10, MUTE), arrow([(152, 64), (182, 64)])]


def transcript_row(y, exons, color, name, sub_):
    out = [t(24, y + 2, name, 11.5, INK if color == BLUE else MID, 700), t(24, y + 16, sub_, 9.8, MUTE),
           line(exons[0][0], y, exons[-1][1], y, color, 1.4)]
    out += [rect(x0, y - 8, x1 - x0, 16, color, None, 0, 2) for x0, x1 in exons]
    return out


b += transcript_row(110, [(XA0, 392), (455, 500), (560, 598), (648, XA1)], BLUE, "Reference transcript", "the one a curated set keeps")
b += transcript_row(152, [(X0, 286), (455, 500), (560, 598), (648, XA1)], "#94a3b8", "Another transcript", "starts further upstream")
b += transcript_row(194, [(XA0, 392), (455, 500), (648, 690), (764, X1)], "#94a3b8", "Another transcript", "ends further downstream")
for x in (X0, XA0, XA1, X1):
    b.append(line(x, 92, x, 282, "#cbd5e1", 1, 'stroke-dasharray="3 4"'))
b += [line(XA0, 250, XA1, 250, BLUE, 2.2), line(XA0, 244, XA0, 256, BLUE, 2.2), line(XA1, 244, XA1, 256, BLUE, 2.2),
      t(24, 254, "Transcript span", 11.5, BLUE_D, 700), t(132, 254, "one pre-mRNA", 9.8, MUTE),
      line(X0, 280, X1, 280, BASE_C, 2.2), line(X0, 274, X0, 286, BASE_C, 2.2), line(X1, 274, X1, 286, BASE_C, 2.2),
      t(24, 284, "Gene span", 11.5, "#8a6d0f", 700), t(98, 284, "all transcripts together", 9.8, MUTE)]
svg("gene-span-and-transcript-span.svg", 306,
    "The span of one transcript and the span of a gene",
    "Three transcripts of one gene are drawn on the same stretch of DNA. The reference transcript covers the middle. "
    "A second transcript starts further upstream and a third ends further downstream. The transcript span covers the "
    "reference transcript only. The gene span runs from the earliest start to the latest end of all three, so it "
    "includes a stretch on each side that the reference transcript does not.",
    "ONE GENE, SEVERAL TRANSCRIPTS, TWO SPANS", b)

# ───────────────────────── 29. what the model sees before a first donor ─────────────────────────
# mean first-donor score over the 38 sampled genes whose gene span extends upstream of the transcript
FIRST_DONOR = {"tx": 0.857, "gene": 0.701}
WX0, WXS, WXD, WX1, BX = 190, 400, 500, 610, 668
b = [t(WXS, 62, "transcript start", 9.8, MUTE, 400, "middle"), line(WXS, 68, WXS, 222, "#cbd5e1", 1, 'stroke-dasharray="3 4"'),
     t(WXD, 62, "first donor", 9.8, BLUE_D, 700, "middle"), t(BX, 62, "First-donor score, mean of 38 genes", 9.8, MUTE)]
for k, (key, name, sub_, kind) in enumerate([("tx", "Transcript span", "as the model was trained", "blank"),
                                             ("gene", "Gene span", "upstream letters included", "real")]):
    y = 86 + k * 74
    b += [t(24, y + 20, name, 11.5, INK, 700), t(24, y + 35, sub_, 9.8, MUTE)]
    if kind == "blank":
        b += [rect(WX0, y, WXS - WX0, 30, "#ffffff", "#cbd5e1", 1.1, 3, 'stroke-dasharray="4 3"'),
              t((WX0 + WXS) / 2, y + 19, "blank", 10.5, MUTE, 400, "middle"),
              t((WX0 + WXS) / 2, y + 46, "nothing before the transcript", 9.6, MUTE, 400, "middle")]
    else:
        b += [rect(WX0, y, WXS - WX0, 30, "#fffbeb", BASE_C, 1.1, 3),
              t((WX0 + WXS) / 2, y + 19, "…GCTTAGGCATTCCGATTGCA…", 10, "#8a6d0f", 400, "middle", MONO),
              t((WX0 + WXS) / 2, y + 46, "the genome before the transcript", 9.6, MUTE, 400, "middle")]
    b += [rect(WXS, y, WXD - WXS, 30, BLUE, None, 0, 2), t((WXS + WXD) / 2, y + 19, "exon 1", 10.5, "#ffffff", 700, "middle"),
          line(WXD, y + 15, WX1, y + 15, BLUE, 1.4), t(WX1 + 6, y + 19, "…", 11, MUTE),
          f'<path d="M {WXD - 6} {y - 9} L {WXD + 6} {y - 9} L {WXD} {y - 1} z" fill="{BLUE_D}"/>',
          t((WXD + WX1) / 2, y + 46, "intron", 9.6, MUTE, 400, "middle"),
          rect(BX, y + 8, 120, 14, "#f1f5f9", None, 0, 3), rect(BX, y + 8, round(120 * FIRST_DONOR[key], 1), 14, BLUE, None, 0, 3),
          t(BX + 128, y + 20, f"{FIRST_DONOR[key]:.2f}", 11.5, INK, 700)]
svg("first-donor-context.svg", 232,
    "What the model sees before a transcript's first donor",
    "Two rows show the input around the first donor of a transcript. In the first row the model is given the "
    "transcript span, so everything before the transcript start is blank, and the first-donor score averages 0.86. "
    "In the second row the model is given the gene span, so real letters from the genome precede the transcript, "
    "and the score averages 0.70.",
    "THE SAME FIRST DONOR, WITH AND WITHOUT LETTERS BEFORE THE TRANSCRIPT", b)

# ───────────────────────── 30. the pages of the Lab ─────────────────────────
b = []
for k, (name, path, q1, q2, q3) in enumerate([
        ("Genes", "/", "Which gene, and", "in which", "annotation?"),
        ("Genome", "/genome/{gene}", "Where does a model", "place this gene's", "splice sites?"),
        ("Novel Sites", "/novel/{gene}", "Which unannotated", "positions look", "like splice sites?"),
        ("Variant Effect", "/variant", "What does one", "changed letter do", "to splicing nearby?"),
        ("Metrics", "/metrics", "How do the models", "compare over all", "held-out genes?")]):
    x = 24 + k * 164
    b += [rect(x, 58, 156, 118, "#ffffff", "#cbd5e1", 1.2, 8), rect(x, 58, 156, 30, "#1e3a5f", None, 0, 8), rect(x, 78, 156, 10, "#1e3a5f", None, 0, 0),
          t(x + 12, 78, name, 12, "#ffffff", 700), t(x + 12, 106, path, 9.6, BLUE_D, 400, "start", MONO)]
    b += [t(x + 12, 128 + 15 * i, s, 10.6, MID) for i, s in enumerate((q1, q2, q3))]
b += [t(24, 200, "one gene at a time", 10, MUTE), line(24, 188, 672, 188, "#cbd5e1", 1.2), line(24, 184, 24, 192, "#cbd5e1", 1.2), line(672, 184, 672, 192, "#cbd5e1", 1.2),
      t(680, 200, "all held-out genes", 10, MUTE), line(680, 188, 836, 188, "#cbd5e1", 1.2), line(680, 184, 680, 192, "#cbd5e1", 1.2), line(836, 184, 836, 192, "#cbd5e1", 1.2)]
svg("lab-pages.svg", 214,
    "The five pages of the Lab and the question each one answers",
    "Five pages: Genes asks which gene and annotation; Genome asks where a model places a gene's splice sites; Novel "
    "Sites asks which unannotated positions look like splice sites; Variant Effect asks what one changed letter does to "
    "splicing nearby; Metrics asks how the models compare over all held-out genes. The first four look at one gene at a time.",
    "FIVE PAGES, FIVE QUESTIONS", b)

# ───────────────────────── 31. the same calls against two answer keys ─────────────────────────
# TARDBP, OpenSpliceAI with M2-S overlaid, threshold 0.9: (found, missed, false calls)
KEYS = [("Scored against MANE", "10 sites: one transcript", {"Base": (9, 1, 0), "Meta": (10, 0, 19)}),
        ("Scored against Ensembl", "32 sites: all transcripts", {"Base": (9, 23, 0), "Meta": (29, 3, 0)})]
GREEN, AMBER, UNIT = "#27ae60", "#f39c12", 8.5
b = []
for p, (title, sub_, rows) in enumerate(KEYS):
    x0 = 24 + p * 418
    b += [t(x0, 64, title, 12.5, INK, 700), t(x0, 80, sub_, 10, MUTE)]
    for r, (who, (tp, fn, fp)) in enumerate(rows.items()):
        y = 98 + r * 44
        b += [t(x0, y + 17, who, 11.5, INK, 700)]
        x = x0 + 46
        for val, col in ((tp, GREEN), (fn, AMBER), (fp, RED)):
            if val:
                w_ = val * UNIT
                b += [rect(x, y, w_, 24, col, None, 0, 2), t(x + w_ / 2, y + 16, str(val), 10.5, "#ffffff", 700, "middle")]
                x += w_ + 2
        b.append(t(x0 + 46, y + 37, f"{tp} found · {fn} missed · {fp} false", 9.6, MUTE))
b.append(line(430, 56, 430, 196, RULE, 1.2))
for k, (lab, col) in enumerate([("found", GREEN), ("missed", AMBER), ("counted as false", RED)]):
    b += [rect(24 + k * 110, 206, 12, 12, col, None, 0, 2), t(42 + k * 110, 216, lab, 10, MID)]
svg("lab-two-answer-keys.svg", 232,
    "The same calls scored against two answer keys",
    "For the gene TARDBP at threshold 0.9. Scored against MANE, the base model finds 9 of 10 sites and the meta model "
    "finds 10 but has 19 calls counted as false. Scored against Ensembl, the base model finds 9 of 32 and misses 23, "
    "while the meta model finds 29, misses 3 and has no false calls.",
    "THE SAME CALLS FOR ONE GENE, SCORED AGAINST TWO ANSWER KEYS", b)

# ───────────────────────── 32. modalities add columns to one table ─────────────────────────
VIOLET, AMBER_D = "#8e5bbf", "#d4a514"
MODS = [("base_scores", 43, BLUE, "the base model's scores, and their local shape"), ("annotation", 3, "#64748b", "the label: is this an annotated site?"),
        ("sequence", 3, "#64748b", "the letters around the position"), ("genomic", 4, "#64748b", "where in the gene, and GC content"),
        ("conservation", 9, "#27ae60", "how constrained in evolution"), ("epigenetic", 12, VIOLET, "histone marks"),
        ("junction", 12, BLUE, "RNA-seq reads spliced here"), ("rbp_eclip", 8, RED, "RNA-binding proteins bound"),
        ("chrom_access", 12, AMBER_D, "open chromatin")]
b = [rect(24, 62, 112, 300, "#f8fafc", "#cbd5e1", 1.2, 6), t(80, 82, "Each row", 11, INK, 700, "middle"), t(80, 97, "one position", 10, MUTE, 400, "middle")]
for k, s_ in enumerate(["chrom", "position", "strand", "gene_id", "donor_prob", "acceptor_prob", "neither_prob"]):
    b.append(t(80, 124 + k * 17, s_, 9.6, MID, 400, "middle", MONO))
b += [t(80, 262, "the base model's", 9.6, MUTE, 400, "middle"), t(80, 275, "output table", 9.6, MUTE, 400, "middle"), arrow([(136, 212), (166, 212)])]
x = 170
for k, (name, n, col, what) in enumerate(MODS):
    y = 62 + k * 33
    w_ = 22 + n * 5.2
    b += [rect(170, y, w_, 26, col, None, 0, 4), t(178, y + 17, f"+{n}", 10.5, "#ffffff", 700),
          t(170 + w_ + 10, y + 12, name, 10.5, INK, 700, "start", MONO), t(170 + w_ + 10, y + 25, what, 9.6, MUTE)]
b += [line(690, 62, 690, 356, RULE, 1.2), t(706, 100, "106", 30, INK, 700), t(706, 120, "feature columns", 10.5, MID),
      t(706, 160, "116", 22, MID, 700), t(706, 178, "columns on disk,", 10, MUTE), t(706, 192, "with keys and the", 10, MUTE), t(706, 206, "three raw scores", 10, MUTE),
      t(706, 250, "+8", 22, MID, 700), t(706, 268, "optional columns", 10, MUTE), t(706, 282, "from a foundation", 10, MUTE), t(706, 296, "model's embeddings", 10, MUTE)]
svg("feature-modalities-add-columns.svg", 376,
    "Each modality adds columns to one table",
    "The base model's output table has one row per position. Nine modalities each add columns to it: base scores 43, "
    "annotation 3, sequence 3, genomic 4, conservation 9, epigenetic 12, junction 12, RNA-binding proteins 8 and "
    "chromatin accessibility 12, for 106 feature columns. On disk the table has 116 columns. A tenth, optional modality "
    "adds 8 columns from a foundation model's embeddings.",
    "ONE TABLE, NINE GROUPS OF COLUMNS", b)

# ───────────────────────── 33. the same evidence in two forms ─────────────────────────
b = [rect(24, 58, 392, 214, "#ffffff", "#cbd5e1", 1.2, 8), t(40, 82, "A feature table", 12.5, INK, 700), t(40, 98, "chosen positions × about a hundred summaries", 10, MUTE),
     rect(444, 58, 392, 214, "#ffffff", "#cbd5e1", 1.2, 8), t(460, 82, "Dense channels", 12.5, INK, 700), t(460, 98, "every position of a gene × nine readings", 10, MUTE)]
for r in range(5):
    for c in range(9):
        hot = (r in (0, 3))
        b.append(rect(40 + c * 40, 112 + r * 20, 36, 16, "#eaf1f8" if hot else "#f1f5f9", None, 0, 2))
    b.append(t(40 + 9 * 40 + 2, 124 + r * 20, "…", 10, MUTE))
b += [t(40, 228, "A row is one position: every splice site, plus a sample", 10, MID), t(40, 242, "of the background. Columns summarise a neighbourhood", 10, MID),
      t(40, 256, "(mean, maximum, number of tissues).", 10, MID)]
for c, col in enumerate([GREEN, GREEN, VIOLET, VIOLET, AMBER_D, AMBER_D, BLUE, BLUE, RED]):
    for r in range(22):
        b.append(rect(460 + r * 16.4, 112 + c * 11.2, 14.6, 9.2, col, None, 0, 1.5, f'fill-opacity="{0.18 + 0.6 * ((r * 7 + c * 5) % 9) / 9:.2f}"'))
b += [t(460, 228, "One number per channel at every nucleotide, aligned with", 10, MID), t(460, 242, "the sequence. Nothing is sampled and nothing is", 10, MID),
      t(460, 256, "summarised over a neighbourhood: the network does that.", 10, MID),
      t(220, 292, "read by tabular models and by analysis", 10.5, BLUE_D, 700, "middle"), t(640, 292, "read by the sequence models (M1-S to M4)", 10.5, BLUE_D, 700, "middle")]
svg("feature-two-forms.svg", 308,
    "The same evidence in two forms",
    "Left: a feature table with one row per chosen position and about a hundred summary columns, read by tabular models "
    "and by analysis. Right: dense channels with one number per channel at every nucleotide of a gene, nine channels, "
    "read by the sequence models.",
    "THE SAME EVIDENCE, STORED IN TWO FORMS", b)

# ───────────────────────── 34. zooming in on the base model's scores ─────────────────────────
# Real OpenSpliceAI scores for TARDBP (chr1:11,012,654-11,025,491, + strand), read at every position.
ZOOM_SITES = [(89, "D", 0.830), (1062, "A", 0.983), (1311, "D", 0.999), (4190, "A", 0.998), (4353, "D", 0.998),
              (6079, "A", 0.999), (6219, "D", 0.999), (7775, "A", 0.997), (7945, "D", 0.998), (9470, "A", 0.950)]
ZOOM_LEN = 12838
ZOOM_PANELS = [  # title, coordinate, index in gene, letters at -2..+2, donor score at -2..+2, facts
    ("A strong donor", "chr1:11,013,965", 1311, "AGGTT", [3.5e-7, 2.8e-5, 0.9987, 3.5e-5, 1.3e-7],
     [("score", "0.999"), ("above its neighbours", "+0.999"), ("splice against neither", "+6.6"), ("uncertainty", "0.01")]),
    ("A weak look-alike", "chr1:11,013,012", 358, "CGGTA", [4.8e-7, 4.0e-6, 0.0546, 1.1e-6, 6.2e-6],
     [("score", "0.055"), ("above its neighbours", "+0.055"), ("splice against neither", "−2.9"), ("uncertainty", "0.21")]),
]
sx = lambda i: 40 + 780 * i / ZOOM_LEN
b = [t(40, 64, "TARDBP: the base model's score at every position of the gene", 10.5, MID),
     line(40, 112, 820, 112, LINE, 1.2)]
for i, kind, s in ZOOM_SITES:
    b.append(line(sx(i), 112, sx(i), 112 - 38 * s, BLUE if kind == "D" else RED, 2.2))
b += [line(sx(358), 112, sx(358), 112 - 38 * 0.0546, BLUE, 2.2),
      rect(680, 54, 10, 3, BLUE, None, 0, 1), t(694, 59, "donor", 9.5, MUTE), rect(740, 54, 10, 3, RED, None, 0, 1), t(754, 59, "acceptor", 9.5, MUTE)]
for k, (title, coord, idx, letters, scores, facts) in enumerate(ZOOM_PANELS):
    x0 = 24 + k * 412
    tag = "ab"[k]
    b += [rect(sx(idx) - 5, 72, 10, 44, "none", "#475569", 1, 2), t(sx(idx), 128, tag, 10.5, INK, 700, "middle"),
          rect(x0, 140, 400, 206, "#ffffff", "#cbd5e1", 1.2, 8),
          f'<circle cx="{x0 + 26}" cy="160" r="9" fill="{INK}"/>', t(x0 + 26, 164, tag, 10.5, "#ffffff", 700, "middle"),
          t(x0 + 42, 164, title, 12.5, INK, 700), t(x0 + 16, 184, coord + " and the two positions on each side", 10, MUTE),
          line(x0 + 20, 300, x0 + 236, 300, LINE, 1.1)]
    for j, (ch, s) in enumerate(zip(letters, scores)):
        bx = x0 + 28 + j * 42
        h = max(100 * s, 1.2)
        b += [rect(bx, 300 - h, 32, h, BLUE if j == 2 else "#b6c8da", None, 0, 2),
              t(bx + 16, 300 - h - 5, f"{s:.3f}" if s >= 0.001 else "&lt;0.001", 9.5, INK if j == 2 else MUTE, 700 if j == 2 else 400, "middle"),
              t(bx + 16, 316, ch, 12, INK if j == 2 else MID, 700 if j == 2 else 400, "middle", MONO),
              t(bx + 16, 332, ["−2", "−1", "here", "+1", "+2"][j], 9.5, MUTE, 400, "middle")]
    for j, (lab, val) in enumerate(facts):
        b += [t(x0 + 256, 212 + j * 30, lab, 9.5, MUTE), t(x0 + 256, 226 + j * 30, val, 12, INK, 700)]
GROUPS = [("the three scores", 3), ("scores of the neighbours", 4), ("the three scores compared", 7), ("the neighbourhood summarised", 3),
          ("shape of the donor peak", 11), ("shape of the acceptor peak", 11), ("donor against acceptor", 4)]
b.append(t(24, 376, "43 columns are computed from these numbers", 11, INK, 700))
for j, (lab, n) in enumerate(GROUPS):
    gx, gy = 24 + (j % 4) * 204, 388 + (j // 4) * 36
    b += [rect(gx, gy, 196, 28, BASE_BG, BASE_C, 1, 6), t(gx + 10, gy + 18, lab, 10, INK), t(gx + 186, gy + 18, str(n), 11, INK, 700, "end")]
svg("base-score-zoom.svg", 468,
    "Zooming in on the base model's scores",
    "Top: the base model's score along TARDBP, with ten tall spikes at the reference splice sites. Two positions are "
    "enlarged. A strong donor at chr1:11,013,965 scores 0.999 with neighbours below 0.001. A weak look-alike at "
    "chr1:11,013,012 scores 0.055, also with neighbours below 0.001. Below: the seven groups of columns computed from "
    "these numbers, 43 in total.",
    "ZOOMING IN ON ONE ROW: THE BASE MODEL'S SCORES", b)

# ───────────────────────── 35–37. reading the score-derived columns ─────────────────────────
# A made-up five-position example, small enough to check by hand (page 2a of the feature series).
TOY_ACC = [0.05, 0.10, 0.80, 0.20, 0.05]          # acceptor score at -2 .. +2
TOY_DON_HERE, TOY_NEITHER_HERE = 0.02, 0.18       # the other two scores at the position itself
TOY_MEAN = sum(TOY_ACC[:2] + TOY_ACC[3:]) / 4     # average of the four neighbours = 0.10
PALE_BAR = "#cbd5e1"


def toy_bars(x0, base, scale, centre_value, centre_fill, show_values=True):
    """Five bars: four grey neighbours and a coloured bar for the position itself."""
    out, xs = [line(x0 - 10, base, x0 + 5 * 62, base, LINE, 1.1)], []
    for j, v in enumerate(TOY_ACC):
        val = centre_value if j == 2 else v
        bx, h = x0 + j * 62, max(scale * val, 1.5)
        xs.append(bx)
        out += [rect(bx, base - h, 44, h, centre_fill if j == 2 else PALE_BAR, None, 0, 2),
                t(bx + 22, base + 16, ["−2", "−1", "here", "+1", "+2"][j], 10, INK if j == 2 else MUTE, 700 if j == 2 else 400, "middle")]
        if show_values:
            out.append(t(bx + 22, base + 31, f"{val:.2f}", 10.5, INK if j == 2 else MID, 700 if j == 2 else 400, "middle"))
    return out, xs


def updown(x, y1, y2, colour):
    """A vertical arrow from y1 to y2 with a head at y2."""
    d = 6 if y2 > y1 else -6
    return [line(x, y1, x, y2, colour, 1.8),
            f'<path d="M {x - 4.5} {y2 - d} L {x} {y2} L {x + 4.5} {y2 - d}" fill="none" stroke="{colour}" stroke-width="1.8"/>']


# 35. the shape of a peak
base, scale, x0 = 330, 250, 70
bars, xs = toy_bars(x0, base, scale, TOY_ACC[2], RED)
ym, ytop = base - scale * TOY_MEAN, base - scale * TOY_ACC[2]
b = [t(40, 68, "Acceptor score at a position and at the two positions on each side", 10.5, MID)] + bars
b += [line(x0 - 10, ym, x0 + 5 * 62, ym, INK, 1.2, 'stroke-dasharray="5 4"'),
      t(x0 + 5 * 62 + 8, ym - 2, "average of the", 10, INK), t(x0 + 5 * 62 + 8, ym + 11, "four neighbours: 0.10", 10, INK)]
b += updown(xs[2] + 53, ym, ytop, RED_D)
b += [t(xs[2] + 66, (ym + ytop) / 2 - 4, "signal strength", 10.5, RED_D, 700), t(xs[2] + 66, (ym + ytop) / 2 + 10, "0.80 − 0.10 = 0.70", 10.5, RED_D),
      line(xs[1] + 22, base - scale * 0.10 - 6, xs[1] + 22, ytop - 14, LINE, 1, 'stroke-dasharray="2 3"'), line(xs[3] + 22, base - scale * 0.20 - 6, xs[3] + 22, ytop - 14, LINE, 1, 'stroke-dasharray="2 3"'),
      line(xs[1] + 22, ytop - 14, xs[3] + 22, ytop - 14, LINE, 1), t(xs[2] + 22, ytop - 22, "higher than both next-door positions: local peak = 1", 10.5, INK, 700, "middle")]
for j, (name, how, val) in enumerate([("peak height ratio", "score ÷ neighbours' average", "8"), ("context diff ratio", "score ÷ highest neighbour", "4"),
                                      ("surge ratio", "score ÷ sum of the two next-door", "2.67"), ("second derivative", "2 × score − the two next-door", "1.30"),
                                      ("weighted context", "0.4 × here + 0.2 × next-door + 0.1 × outer", "0.39")]):
    y = 150 + j * 38
    b += [rect(560, y, 276, 32, PALE, None, 0, 6), t(572, y + 14, name, 10.5, INK, 700), t(572, y + 26, how, 9.5, MUTE), t(826, y + 21, val, 12, INK, 700, "end")]
b.append(t(560, 138, "The same five numbers, read other ways", 10.5, MID))
svg("score-features-peak-shape.svg", 380,
    "How the peak-shape columns read five scores",
    "Five bars: acceptor scores 0.05, 0.10, 0.80, 0.20 and 0.05 at a position and its two neighbours on each side. A dashed "
    "line marks the neighbours' average, 0.10. An arrow from that line to the top of the middle bar is the signal strength, "
    "0.70. The middle bar is higher than both next-door bars, so it is a local peak. Other readings of the same numbers: "
    "peak height ratio 8, context diff ratio 4, surge ratio 2.67, second derivative 1.30, weighted context 0.39.",
    "AROUND THE POSITION: THE SHAPE OF A PEAK", b)

# 36. donor against acceptor
b = []
for k, (title, sub, val, colour, dark) in enumerate([("The acceptor score here", "against the neighbours", TOY_ACC[2], RED, RED_D),
                                                    ("The donor score here", "against the same neighbours", TOY_DON_HERE, BLUE, BLUE_D)]):
    px = 24 + k * 412
    base, scale, x0 = 268, 190, px + 40
    bars, xs = toy_bars(x0, base, scale, val, colour)
    ym, ytop = base - scale * TOY_MEAN, base - scale * val
    b += [rect(px, 56, 400, 256, "#ffffff", "#cbd5e1", 1.2, 8), t(px + 16, 80, title, 12.5, INK, 700), t(px + 16, 96, sub, 10, MUTE)] + bars
    b += [line(x0 - 10, ym, x0 + 5 * 62, ym, INK, 1.2, 'stroke-dasharray="5 4"')]
    b += updown(xs[2] + 54, ym, ytop, dark)
    b += [t(px + 384, 150, "signal strength", 10, MUTE, 400, "end"), t(px + 384, 170, f"{val - TOY_MEAN:+.2f}".replace("-", "−"), 17, dark, 700, "end"),
          t(px + 384, 188, f"{val:.2f} − 0.10", 10, MUTE, 400, "end")]
b += [rect(24, 326, 812, 44, PALE, None, 0, 8), t(40, 353, "type signal difference", 11.5, INK, 700),
      t(196, 353, "donor signal strength − acceptor signal strength  =  (−0.08) − (+0.70)  =", 11, MID), t(660, 353, "−0.78", 14, INK, 700),
      t(820, 353, "acceptor-like", 11, RED_D, 700, "end")]
svg("score-features-donor-vs-acceptor.svg", 386,
    "Donor against acceptor at one position",
    "Two panels with the same four neighbour bars. Left: the acceptor score at the position, 0.80, stands 0.70 above the "
    "neighbours' average of 0.10. Right: the donor score at the same position, 0.02, lies 0.08 below it. The type signal "
    "difference is minus 0.08 minus 0.70, which is minus 0.78: the position is acceptor-like.",
    "BETWEEN THE TWO SITE TYPES: DONOR AGAINST ACCEPTOR", b)

# 37. the three probabilities at the position
CASES = [("A strong donor", "TARDBP, chr1:11,013,965", (0.9987, 0.0, 0.0013), "0.01", "+6.6"),
         ("A weak look-alike", "TARDBP, chr1:11,013,012", (0.0546, 0.0, 0.9454), "0.21", "−2.9"),
         ("The five-position example", "made up", (TOY_DON_HERE, TOY_ACC[2], TOY_NEITHER_HERE), "0.57", "+1.5"),
         ("A three-way tie", "made up", (1 / 3, 1 / 3, 1 / 3), "1.10", "+0.7")]
b = [t(250, 70, "how the probability is shared", 10, MUTE), t(672, 70, "uncertainty", 10, MUTE, 400, "middle"), t(672, 82, "(entropy)", 9.5, MUTE, 400, "middle"),
     t(782, 70, "splice against neither", 10, MUTE, 400, "middle"), t(782, 82, "(log-odds)", 9.5, MUTE, 400, "middle")]
for k, (name, where, probs, ent, lo) in enumerate(CASES):
    y, x = 100 + k * 50, 250
    b += [t(24, y + 14, name, 11.5, INK, 700), t(24, y + 28, where, 9.5, MUTE)]
    for p, colour, lab in zip(probs, (BLUE, RED, PALE_BAR), ("donor", "acceptor", "neither")):
        w = 360 * p
        if w > 0.5:
            b.append(rect(x, y, w, 30, colour, "#ffffff", 1, 2))
            if w > 54:
                shown = f"{p:.2f}" if p < 0.995 else f"{p:.3f}"
                b.append(t(x + w / 2, y + 19, f"{lab} {shown}", 10, INK if colour == PALE_BAR else "#ffffff", 700, "middle"))
        x += w
    b += [t(672, y + 20, ent, 13, INK, 700, "middle"), t(782, y + 20, lo, 13, INK, 700, "middle")]
svg("score-features-three-probabilities.svg", 306,
    "The three probabilities at a position",
    "Four positions, each shown as a bar divided among donor, acceptor and neither. A strong donor: nearly all donor, "
    "entropy 0.01, log-odds plus 6.6. A weak look-alike: nearly all neither, entropy 0.21, log-odds minus 2.9. The "
    "five-position example: acceptor 0.80, neither 0.18, donor 0.02, entropy 0.57, log-odds plus 1.5. A three-way tie: "
    "entropy 1.10, the largest possible, log-odds plus 0.7.",
    "AT THE POSITION: HOW THE THREE PROBABILITIES ARE SHARED", b)

# ───────────────────────── 38. the quick start at a glance ─────────────────────────
QS_TEAL, QS_TEAL_BG = "#0f766e", "#f0fdfa"
QS_STEPS = [
    ("1", "Predict one gene", "agentic-spliceai-predict --genes TP53", "three scores for every position", "base layer", BASE_C, BASE_BG),
    ("2", "The same from Python", 'quick_predict(genes=["TP53"])', "a DataFrame to filter and join", "base layer", BASE_C, BASE_BG),
    ("3", "Score it against the annotation", "… --genes BRCA1 TP53 --evaluate", "precision and recall per site type", "base layer", BASE_C, BASE_BG),
    ("4", "A whole chromosome", "… --chromosomes 21 --chunk-size 500", "saved in chunks, resumes if stopped", "base layer", BASE_C, BASE_BG),
    ("5", "Look at a gene in the browser", "python -m server.bio.app", "scores drawn along the gene", "Lab UI", QS_TEAL, QS_TEAL_BG),
    ("6", "A literature report", 'nexus "…" --length brief', "a cited report on a splicing question", "research agent", AG_C, AG_BG),
]
b = []
for k, (num, title, cmd, gets, tag, colour, bg) in enumerate(QS_STEPS):
    x, y = 24 + (k % 3) * 274, 62 + (k // 3) * 132
    b += [rect(x, y, 264, 116, bg, colour, 1.3, 8),
          f'<circle cx="{x + 22}" cy="{y + 24}" r="12" fill="{colour}"/>',
          t(x + 22, y + 28.5, num, 12, "#ffffff", 700, "middle"),
          t(x + 42, y + 28.5, title, 12, INK, 700),
          rect(x + 12, y + 44, 240, 24, "#ffffff", "#e2e8f0", 1, 4),
          t(x + 20, y + 60, cmd, 9.6, INK, 400, "start", MONO),
          t(x + 12, y + 88, "you get", 9.5, MUTE),
          t(x + 12, y + 103, gets, 10.5, MID, 600),
          t(x + 252, y + 88, tag, 9.5, colour, 700, "end")]
svg("quickstart-path.svg", 330,
    "The quick start at a glance",
    "Six numbered steps, each with the command to type and what comes back. Steps 1 to 4 use the base layer: predict one "
    "gene, do the same from Python, score the predictions against the annotation, and run a whole chromosome in chunks. "
    "Step 5 starts the Lab UI and draws the scores along a gene. Step 6 asks the research agent for a cited literature report.",
    "THE QUICK START AT A GLANCE", b)

# ───────────────────────── 39. TP53: what step 1 writes ─────────────────────────
# Output of `agentic-spliceai-predict --genes TP53` (OpenSpliceAI, GRCh38): position, donor score, acceptor score.
# All twenty rows are annotated sites; the table keeps positions that score above 0.1.
TP53_START, TP53_END = 7668421, 7687490
TP53_EXONS = [(7668421, 7669690), (7670609, 7670715), (7673535, 7673608), (7673701, 7673837), (7674181, 7674290),
              (7674859, 7674971), (7675053, 7675236), (7675994, 7676272), (7676382, 7676403), (7676521, 7676622),
              (7687377, 7687490)]
TP53_ROWS = [(7669690, 0.0, 0.9023), (7670609, 0.8497, 0.0), (7670715, 0.0, 0.9979), (7673535, 0.9931, 0.0),
             (7673608, 0.0, 0.9987), (7673701, 0.9992, 0.0), (7673837, 0.0, 0.9781), (7674181, 0.997, 0.0),
             (7674290, 0.0, 0.9977), (7674859, 0.989, 0.0), (7674971, 0.0, 0.9866), (7675053, 0.9977, 0.0),
             (7675236, 0.0, 0.9953), (7675994, 0.892, 0.0), (7676272, 0.0, 0.9811), (7676382, 0.9974, 0.0),
             (7676403, 0.0, 0.9965), (7676521, 0.9956, 0.0), (7676622, 0.0, 0.989), (7687377, 0.72, 0.0)]
TP53_ANNOTATED = {p for e in TP53_EXONS for p in e} - {TP53_START, TP53_END}
X0, X1, MID_Y, BAR = 60, 820, 176, 84


def tp53_x(pos):
    return X0 + (pos - TP53_START) / (TP53_END - TP53_START) * (X1 - X0)


b = [t(24, 68, "donor score", 10.5, BLUE_D, 700), t(24, MID_Y + BAR + 22, "acceptor score", 10.5, RED_D, 700)]
for frac, lab in ((1.0, "1.0"), (0.5, "0.5")):
    for sign in (-1, 1):
        y = MID_Y + sign * (8 + BAR * frac)
        b += [line(X0, y, X1, y, RULE, 1, 'stroke-dasharray="3 4"'), t(X0 - 6, y + 3.5, lab, 9, MUTE, 400, "end")]
b.append(line(X0, MID_Y, X1, MID_Y, LINE, 1.4))
for k, (s, e) in enumerate(TP53_EXONS):
    w = max(tp53_x(e) - tp53_x(s), 2.4)
    b.append(rect(round(tp53_x(s), 1), MID_Y - 7, round(w, 1), 14, "#334155", None, 0, 1.5))
for pos, donor, acc in TP53_ROWS:
    x = round(tp53_x(pos), 1)
    known = pos in TP53_ANNOTATED
    if donor >= 0.02:
        b.append(line(x, MID_Y - 8, x, round(MID_Y - 8 - BAR * donor, 1), BLUE, 2.2 if known else 2, "" if known else 'opacity="0.42"'))
    if acc >= 0.02:
        b.append(line(x, MID_Y + 8, x, round(MID_Y + 8 + BAR * acc, 1), RED, 2.2 if known else 2, "" if known else 'opacity="0.42"'))
# two rows of the table, pointed out
b += [t(tp53_x(7687377) - 8, MID_Y - 8 - BAR * 0.72 + 4, "0.72", 10, BLUE_D, 700, "end"),
      t(tp53_x(7669690) - 8, MID_Y + 8 + BAR * 0.9023 + 2, "0.90", 10, RED_D, 700, "end"),
      t(tp53_x(7687433), MID_Y + 22, "exon 1", 9.5, MUTE, 400, "middle"), t(tp53_x(7669055), MID_Y - 13, "exon 11", 9.5, MUTE, 400, "middle"),
      t(tp53_x(7681900), MID_Y - 12, "intron 1", 9.5, MUTE, 400, "middle"),
      arrow([(tp53_x(7684300), MID_Y + 22), (tp53_x(7679500), MID_Y + 22)]),
      t(tp53_x(7681900), MID_Y + 38, "transcribed right to left (minus strand)", 9.5, MUTE, 400, "middle")]
for pos in (7670000, 7675000, 7680000, 7685000):
    x = round(tp53_x(pos), 1)
    b += [line(x, 300, x, 305, LINE, 1), t(x, 318, f"{pos:,}", 9.5, MUTE, 400, "middle")]
b += [line(X0, 300, X1, 300, RULE, 1), t(X1, 334, "position on chr17 (GRCh38)", 9.5, MUTE, 400, "end"),
      # legend
      rect(430, 79, 16, 10, "#334155", None, 0, 1.5), t(456, 88, "exon", 10, MID),
      line(438, 97, 438, 109, BLUE, 2.2), t(456, 107, "donor score at a position", 10, MID),
      line(438, 116, 438, 128, RED, 2.2), t(456, 126, "acceptor score at a position", 10, MID)]
svg("quickstart-tp53-scores.svg", 346,
    "TP53: the scores the first prediction writes, drawn along the gene",
    "The 19 kilobases of TP53 on chromosome 17, with its eleven exons as dark boxes on a line. Donor scores rise above the "
    "line as blue bars and acceptor scores hang below it as red bars, one bar for each of the twenty positions in the "
    "output table. Every bar stands at the edge of an exon, and these twenty positions are exactly the twenty splice sites "
    "of the annotated transcript. Most score above 0.97. The lowest is the donor of the first exon, at 0.72, and the "
    "acceptor of the last exon scores 0.90. The gene is on the minus strand, so it is transcribed from right to left.",
    "TP53: WHAT THE FIRST PREDICTION WRITES, DRAWN ALONG THE GENE", b)

# ───────────────────────── 40. how data moves between the layers ─────────────────────────
def flow_box(x, y, w, h, title, lines_, colour, bg, dashed=False):
    out = [rect(x, y, w, h, bg, colour, 1.4, 8, 'stroke-dasharray="5 4"' if dashed else ""),
           t(x + 12, y + 22, title, 12, INK, 700)]
    out += [t(x + 12, y + 40 + 14 * k, s, 10, MID) for k, s in enumerate(lines_)]
    return out


b = []
b += flow_box(24, 84, 150, 88, "Genomic resources", ["reference genome", "annotation", "model weights"], "#cbd5e1", "#f8fafc")
b += flow_box(214, 84, 170, 88, "Base layer", ["one registered model scores", "every nucleotide: donor,", "acceptor or neither"], BASE_C, BASE_BG)
b += flow_box(424, 84, 190, 88, "Meta layer", ["refines the scores with", "evidence; four model families,", "one per question about a site"], BLUE, "#f3f7fb")
b += flow_box(654, 84, 182, 88, "Agentic layer", ["checks candidates against", "literature and data", "(planned)"], AG_C, AG_BG, True)
b += flow_box(24, 216, 150, 74, "Measured tracks", ["conservation, chromatin,", "junction reads, RBP binding"], "#cbd5e1", "#f8fafc")
b += flow_box(214, 216, 170, 74, "Evidence", ["feature tables per position,", "channels along a sequence"], QS_TEAL, QS_TEAL_BG)
b += flow_box(654, 216, 182, 74, "Read directly by", ["the Lab UI, variant analysis,", "novel site ranking"], "#cbd5e1", "#f8fafc")
b += [arrow([(174, 128), (212, 128)]), arrow([(384, 128), (422, 128)]), arrow([(614, 128), (652, 128)]),
      arrow([(174, 253), (212, 253)]), arrow([(299, 172), (299, 214)]),
      arrow([(384, 253), (500, 253), (500, 174)]), arrow([(560, 172), (560, 253), (652, 253)]),
      t(305, 198, "scores", 9.5, MUTE), t(392, 246, "evidence", 9.5, MUTE), t(568, 246, "refined scores", 9.5, MUTE),
      f'<path d="M 745 84 L 745 62 L 519 62 L 519 82" stroke="{AG_C}" stroke-width="1.4" fill="none" stroke-dasharray="5 4" marker-end="url(#a)"/>',
      t(632, 56, "new evidence and retraining (planned)", 9.5, AG_C, 600, "middle")]
svg("architecture-data-flow.svg", 312,
    "How data moves between the layers",
    "Genomic resources feed the base layer, where one registered model scores every nucleotide as donor, acceptor or "
    "neither. Those scores go two ways: straight to the meta layer, and into the evidence step, which combines them with "
    "measured tracks (conservation, chromatin, junction reads, RBP binding) and produces feature tables and channels. The "
    "meta layer refines the scores with that evidence. Its refined scores are read directly by the Lab UI, variant "
    "analysis and novel site ranking, and are passed to the agentic layer, which is planned and drawn dashed, with a "
    "dashed arrow back to the meta layer for new evidence and retraining.",
    "HOW DATA MOVES BETWEEN THE LAYERS", b)

# ───────────────────────── 41. M1-P: errors by feature set, each at its own best threshold ─────────────────────────
M1P_SETS = [("Base scores only", "50 columns", 5185, 4515), ("+ conservation", "59 columns", 3873, 3448),
            ("Everything but junction reads", "91 columns", 3635, 3630), ("Full stack", "103 columns", 1588, 3133)]
FN_C, FP_C = "#f39c12", "#e74c3c"
b = [rect(560, 56, 12, 10, FN_C, None, 0, 2), t(578, 65, "splice sites missed", 10, MID),
     rect(700, 56, 12, 10, FP_C, None, 0, 2), t(718, 65, "false calls", 10, MID)]
for k, (name, cols, fn, fp) in enumerate(M1P_SETS):
    y = 92 + k * 56
    b += [t(24, y + 13, name, 11.5, INK, 700), t(24, y + 28, cols, 9.8, MUTE)]
    for j, (v, colour) in enumerate(((fn, FN_C), (fp, FP_C))):
        w = round(v / 5185 * 470, 1)
        b += [rect(240, y + j * 18, w, 14, colour, None, 0, 2), t(240 + w + 8, y + j * 18 + 11, f"{v:,}", 10.5, INK, 700)]
svg("m1p-errors-by-feature-set.svg", 324,
    "M1-P: errors made with four sets of evidence",
    "Four rows, one per set of input columns, each with two bars: splice sites missed and false calls, counted at that "
    "model's own best-F1 threshold. Base scores only: 5,185 missed and 4,515 false calls. Adding conservation: 3,873 and "
    "3,448. Everything except junction reads: 3,635 and 3,630. The full stack: 1,588 missed and 3,133 false calls.",
    "M1-P: ERRORS WITH FOUR SETS OF EVIDENCE, EACH MODEL AT ITS OWN BEST THRESHOLD", b)

# ───────────────────────── 42. M1-P: share of the decision by kind of evidence ─────────────────────────
SHAP_SHARE = [("base scores", 71.5, BASE_C), ("junction reads", 12.6, GREEN), ("gene position and GC", 5.0, "#64748b"),
              ("conservation", 4.4, BLUE), ("histone marks", 3.7, VIOLET), ("accessibility and RBP", 2.7, "#cbd5e1")]
b, x = [], 24.0
for k, (name, share, colour) in enumerate(SHAP_SHARE):
    w = share / 99.9 * 812
    b.append(rect(round(x, 1), 62, round(w, 1), 34, colour, "#ffffff", 1.2, 3))
    if share > 12:
        b.append(t(x + w / 2, 84, f"{name} {share}%", 11.5, "#ffffff" if colour != BASE_C else INK, 700, "middle"))
    x += w
for k, (name, share, colour) in enumerate(SHAP_SHARE[1:]):
    lx = 24 + k * 156
    b += [rect(lx, 118, 11, 11, colour, None, 0, 2), t(lx + 17, 128, f"{name} {share}%", 10.5, MID)]
svg("m1p-shap-share.svg", 150,
    "M1-P: how much of the decision each kind of evidence carries",
    "One bar divided by share of SHAP importance: base scores 71.5 percent, junction reads 12.6, gene position and GC content 5.0, "
    "conservation 4.4, histone marks 3.7, and chromatin accessibility with RBP binding 2.7.",
    "M1-P: SHARE OF THE DECISION CARRIED BY EACH KIND OF EVIDENCE", b)

# ───────────────────────── 43. scoring a variant: reference against alternate ─────────────────────────
VX, S1, S2 = 430, 380, 520          # variant, the site that weakens, the site that appears
b = [rect(VX - 150, 58, 300, 214, "#f8fafc", None, 0, 6), t(VX, 286, "the scoring window: 50 nucleotides either side of the variant", 10, MUTE, 400, "middle"),
     line(VX, 58, VX, 272, RED, 1.2, 'stroke-dasharray="4 4"'), t(VX, 52, "the variant", 10.5, RED_D, 700, "middle")]
for k, (label, bars) in enumerate((("reference", ((S1, 0.95),)), ("alternate", ((S1, 0.20), (S2, 0.60))))):
    y0 = 126 + k * 66
    b += [t(24, y0 - 20, label, 11.5, INK, 700), t(24, y0 - 6, "donor score along the sequence", 9.8, MUTE), line(200, y0, 836, y0, LINE, 1.2)]
    for x, v in bars:
        b += [line(x, y0, x, round(y0 - 50 * v, 1), BLUE, 5), t(x, round(y0 - 50 * v - 6, 1), f"{v:.2f}", 10, BLUE_D, 700, "middle")]
y0 = 246
b += [t(24, y0 - 14, "difference", 11.5, INK, 700), t(24, y0, "alternate minus reference", 9.8, MUTE), line(200, y0, 836, y0, LINE, 1.2),
      line(S1, y0, S1, y0 + 22, AMBER, 5), t(S1 - 10, y0 + 19, "−0.75  a site is lost", 10, INK, 700, "end"),
      line(S2, y0, S2, y0 - 18, GREEN, 5), t(S2 + 10, y0 - 8, "+0.60  a site is gained", 10, INK, 700),
      t(836, 76, "the variant's score: 0.75", 11, INK, 700, "end"), t(836, 91, "the largest change in the window", 9.8, MUTE, 400, "end")]
svg("variant-delta-scoring.svg", 300,
    "Scoring a variant: the model is run on the reference and on the alternate sequence",
    "Three rows along the same stretch of sequence. Reference: one donor site scoring 0.95. Alternate, with one nucleotide "
    "changed: that site drops to 0.20 and a new one appears nearby at 0.60. Difference: minus 0.75 at the first site, a "
    "loss, and plus 0.60 at the second, a gain. A shaded window of 50 nucleotides either side of the variant contains "
    "both, and the variant's score is the largest change inside it, 0.75.",
    "SCORING A VARIANT: REFERENCE AGAINST ALTERNATE", b)

# ───────────────────────── 44. variant benchmarks: the two results ─────────────────────────
ROWS = [("Base model", None, 0.7537, 52.3), ("M1-S", "evidence on", 0.7479, 49.3), ("M1-S", "evidence off", 0.7535, 79.6),
        ("M2-S", "evidence on", 0.7503, 71.7), ("M2-S", "evidence off", 0.7456, 68.3)]
b = [t(170, 70, "ClinVar: pathogenic ranked above benign", 11.5, INK, 700), t(170, 85, "ROC-AUC, 0.5 is chance", 9.8, MUTE),
     t(520, 70, "MutSpliceDB: consequence named correctly", 11.5, INK, 700), t(520, 85, "share of 442 variants", 9.8, MUTE)]
for k, (name, mode, auc, conc) in enumerate(ROWS):
    y = 104 + k * 34
    colour = "#94a3b8" if mode is None else (BLUE if mode.endswith("on") else "#9db8d2")
    b += [t(24, y + 14, name, 11.5, INK, 700)] + ([t(72, y + 14, mode, 9.8, MUTE)] if mode else [])
    w1 = round((auc - 0.5) / 0.3 * 270, 1)
    b += [rect(170, y, w1, 20, colour, None, 0, 2), t(170 + w1 + 8, y + 14, f"{auc:.3f}", 10.5, INK, 700)]
    w2 = round(conc / 100 * 270, 1)
    b += [rect(520, y, w2, 20, colour, None, 0, 2), t(520 + w2 + 8, y + 14, f"{conc:.0f}%", 10.5, INK, 700)]
for x0, ticks in ((170, (("0.5", 0), ("0.6", 90), ("0.7", 180), ("0.8", 270))), (520, (("0", 0), ("50%", 135), ("100%", 270)))):
    b.append(line(x0, 276, x0 + 270, 276, RULE, 1))
    b += [t(x0 + dx, 291, lab, 9.5, MUTE, 400, "middle") for lab, dx in ticks]
svg("variant-benchmark-results.svg", 304,
    "Variant benchmarks: ranking on ClinVar and naming the consequence on MutSpliceDB",
    "Two panels with five rows each: the base model, M1-S with its evidence channels on and off, and M2-S with them on "
    "and off. Left, ClinVar ROC-AUC: 0.754, 0.748, 0.754, 0.750 and 0.746, all within 0.008 of each other. Right, the "
    "share of MutSpliceDB variants whose splicing consequence is named correctly: base 52 percent, M1-S 49 percent with "
    "evidence on and 80 percent with it off, M2-S 72 percent with it on and 68 percent with it off.",
    "VARIANT BENCHMARKS: RANKING BY PATHOGENICITY, AND NAMING THE CONSEQUENCE", b)
