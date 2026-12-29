"""Draw the measured evidence along one gene as an SVG, from real data.

Reads a gene's cached arrays (the per-position base scores and the nine dense
evidence channels) and its exons from the annotation, and draws one row per
channel on a shared genomic axis.

Usage:
    python scripts/docs/make_evidence_track_figure.py \
        output/meta_layer/ui_cache/gene_cache/gene-TARDBP.npz \
        data/mane/GRCh38/MANE.GRCh38.v1.3.refseq_genomic.gtf TARDBP \
        docs/images/evidence-along-a-gene.svg
"""
import re
import sys
from pathlib import Path

import numpy as np

npz_path, gtf_path, gene, out_path = sys.argv[1:5]
FONT = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif"
INK, MID, MUTE, RULE = "#0f172a", "#475569", "#64748b", "#e2e8f0"
BLUE, RED, GREEN, VIOLET, AMBER = "#3572a5", "#e74c3c", "#27ae60", "#8e5bbf", "#d4a514"
X0, X1, ROW_H, GAP = 190, 836, 28, 9

exons, strand, chrom = [], "+", ""
for ln in open(gtf_path):
    if f'gene_name "{gene}"' not in ln:
        continue
    f = ln.rstrip("\n").split("\t")
    if f[2] == "exon":
        exons.append((int(f[3]), int(f[4]))); strand, chrom = f[6], f[0]
g0, g1 = min(a for a, _ in exons), max(b for _, b in exons)
z = np.load(npz_path, allow_pickle=True)
base, mm, labels = z["base_scores"], z["mm_features"], z["labels"]
L = len(labels)
if strand == "-":                                   # arrays run in transcript order; draw in genome order
    base, mm, labels = base[::-1], mm[::-1], labels[::-1]
assert abs(L - (g1 - g0 + 1)) <= 1, (L, g1 - g0 + 1)   # the cache may stop one base short of the last exon's end
NB = (X1 - X0) // 2
edges = np.linspace(0, L, NB + 1).astype(int)


def binned(v, how):
    fn = np.max if how == "max" else np.mean
    return np.array([fn(v[a:b]) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])


def xpos(i):
    return X0 + (X1 - X0) * i / NB


def area(v, y, color, vmax=None, opacity=0.85):
    vmax = vmax or max(float(v.max()), 1e-9)
    h = np.clip(v / vmax, 0, 1) * (ROW_H - 2)
    pts = [f"{xpos(0):.1f},{y + ROW_H:.1f}"]
    for i, hh in enumerate(h):
        pts += [f"{xpos(i):.1f},{y + ROW_H - hh:.1f}", f"{xpos(i + 1):.1f},{y + ROW_H - hh:.1f}"]
    pts.append(f"{xpos(NB):.1f},{y + ROW_H:.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="{color}" fill-opacity="{opacity}"/>'


def t(x, y, s, size=10.5, fill=MID, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


# base-score channel order in the cache is donor, acceptor, neither; fall back if not
d_col, a_col = (0, 1) if base[:, 2].mean() > 0.5 else (2, 1)
ROWS = [
    ("Base model", "donor and acceptor score", [(binned(base[:, d_col], "max"), BLUE, 1.0), (binned(base[:, a_col], "max"), RED, 1.0)]),
    ("Conservation", "phyloP, per base", [(binned(np.clip(mm[:, 0], 0, None), "max"), GREEN, None)]),
    ("Conservation", "phastCons, conserved element", [(binned(mm[:, 1], "mean"), GREEN, 1.0)]),
    ("Histone mark", "H3K36me3, transcribed gene body", [(binned(mm[:, 2], "mean"), VIOLET, None)]),
    ("Histone mark", "H3K4me3, active promoter", [(binned(mm[:, 3], "mean"), VIOLET, None)]),
    ("Open chromatin", "ATAC-seq", [(binned(mm[:, 4], "mean"), AMBER, None)]),
    ("Open chromatin", "DNase-seq", [(binned(mm[:, 5], "mean"), AMBER, None)]),
    ("Junction reads", "RNA-seq reads spliced here", [(binned(mm[:, 6], "max"), BLUE, None)]),
    ("RNA-binding proteins", "how many are bound", [(binned(mm[:, 8], "max"), RED, None)]),
]
b, y = [], 62
b += [t(24, y + 12, f"{gene}", 11.5, INK, 700), t(24, y + 26, "exons of the reference transcript", 9.4, MUTE),
      f'<line x1="{X0}" y1="{y + 14}" x2="{X1}" y2="{y + 14}" stroke="#94a3b8" stroke-width="1.4"/>']
for a_, b_ in exons:
    xa, xb = X0 + (X1 - X0) * (a_ - g0) / L, X0 + (X1 - X0) * (b_ - g0 + 1) / L
    b.append(f'<rect x="{xa:.1f}" y="{y + 5}" width="{max(xb - xa, 1.5):.1f}" height="18" rx="2" fill="#1e3a5f"/>')
site_x = [X0 + (X1 - X0) * (i + 0.5) / L for i in np.where(labels != 2)[0]]
y += 40
top = y
for name, sub_, series in ROWS:
    b += [t(24, y + 12, name, 11, INK, 700), t(24, y + 25, sub_, 9.2, MUTE),
          f'<line x1="{X0}" y1="{y + ROW_H}" x2="{X1}" y2="{y + ROW_H}" stroke="{RULE}" stroke-width="1"/>']
    b += [area(v, y, c, vmax, 0.8 if len(series) > 1 else 0.85) for v, c, vmax in series]
    y += ROW_H + GAP
guides = [f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{y - GAP}" stroke="#94a3b8" stroke-width="0.7" stroke-dasharray="2 3"/>' for x in site_x]
b += [t(X0, y + 12, f"{chrom}:{g0:,}", 9.6, MUTE), t(X1, y + 12, f"{g0 + L - 1:,}", 9.6, MUTE, 400, "end"),
      t((X0 + X1) / 2, y + 12, "dashed lines mark the annotated splice sites", 9.6, MUTE, 400, "middle")]
H = y + 26
doc = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {H}" width="860" height="{H}" role="img" aria-labelledby="t d">\n'
       f'<title id="t">Measured evidence along the gene {gene}</title>\n'
       f'<desc id="d">Nine rows on a shared genomic axis for the gene {gene}: the base model\'s donor and acceptor scores, two conservation '
       f'scores, two histone marks, two measures of open chromatin, RNA-seq junction reads and the number of bound RNA-binding proteins. '
       f'Dashed lines mark the annotated splice sites.</desc>\n<rect width="860" height="{H}" fill="#ffffff"/>\n<g font-family="{FONT}">\n'
       + f'<text x="24" y="30" font-size="11.5" fill="{MID}" font-weight="700" letter-spacing="1.1">MEASURED EVIDENCE ALONG ONE GENE</text>\n'
       + f'<line x1="24" y1="40" x2="836" y2="40" stroke="{RULE}" stroke-width="1.4"/>\n' + "\n".join(guides + b) + "\n</g>\n</svg>\n")
Path(out_path).write_text(doc)
print("wrote", out_path, "height", H, "| exons", len(exons), "| sites", len(site_x))
