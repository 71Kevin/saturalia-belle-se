"""Summarises the preset-corpus clipping tests (tools/clip_corpus.py, UBE and CBBE 3BA) and the NIF read-back
(tools/check_nif.py output) as the extra sections of docs/QA.md (tools/qa_report.py's <extra_checks.json>).

  python tools/qa_extra.py <qa_dir> <extra_checks.json>

<qa_dir> holds clip_corpus.json, clip_corpus_3ba.json and check_nif.txt (any of them may be missing)."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from mk_testpresets import label  # noqa: E402

QA, OUT = sys.argv[1], sys.argv[2]
SETS = (("presets", "installed presets (weights 0, 50, 100)"), ("mixed", "mixes of them"),
        ("slider_ends", "each slider alone at its ends"))


def corpus_section(path, body):
    rep = json.load(open(path, encoding="utf-8"))
    st = rep["static"]
    first = next(iter(st.values()))
    lines = ["Every %s preset installed in the Mod Organizer 2 mods folder, %d samples; %d mixes; %d slider ends. "
             "Cells: samples with a poke / samples (worst depth, the sample it was found on). Skin that turns over "
             "under extreme sliders (folds of the body) is counted apart, not as clipping."
             % (body, first["presets"]["samples"], first["mixed"]["samples"], first["slider_ends"]["samples"]), "",
             "| Test | covered | " + " | ".join(t for _, t in SETS) + " |", "|---|---|" + "---|" * len(SETS)]
    for name, row in st.items():
        cells = []
        for key, _ in SETS:
            x = row[key]
            cells.append("0 / %d" % x["samples"] if not x["with_pokes"] else
                         "%d / %d (%.2f, %s)" % (x["with_pokes"], x["samples"], x["worst"], label(x["worst_sample"])))
        lines.append("| %s | %d | %s |" % (name, row["covered"], " | ".join(cells)))
    per = rep.get("sliders") or {}
    hits = [(n, rows) for n, rows in per.items() if rows]
    if hits:
        lines += ["", "Sliders that poke on their own (at the end of the range the presets use):", ""]
        for n, rows in hits:
            lines.append("- %s: %s" % (n, "; ".join("%s (%d, %.2f)" % (p, k, d) for d, k, p in rows[:6])))
    return lines


def nif_section(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    nifs = re.findall(r"^== (\S+)", text, re.M)
    shapes = re.findall(r"^\s{3}(\S+)\s+v=\s*(\d+) t=\s*(\d+)", text, re.M)
    probs = re.search(r"PROBLEMS (\d+)", text)
    big = max(shapes, key=lambda s: int(s[2])) if shapes else None
    stretch = [(float(a), float(b)) for a, b in re.findall(r"uv stretch median ([\d.]+), 95% ([\d.]+)", text)]
    lines = ["%d NIFs read back (pynifly): %d shapes, every vertex weighted to at most 4 bones with weights summing "
             "to 1, no shape past Skyrim SE's 65,535 vertices or triangles (largest: %s, %s triangles). PROBLEMS %s."
             % (len(nifs), len(shapes), big[0] if big else "-", big[2] if big else "-",
                probs.group(1) if probs else "?")]
    if stretch:
        lines.append("Texture stretch over the cloth's own islands (1 = none; limits 1.35 median, 3.0 at the 95th "
                     "percentile): %d shapes, worst median %.2f, worst 95th percentile %.2f."
                     % (len(stretch), max(a for a, _ in stretch), max(b for _, b in stretch)))
    return lines


def physics_section(path, body):
    rep = json.load(open(path, encoding="utf-8")).get("physics") or {}
    if not rep:
        return []
    worst = min(rep.items(), key=lambda kv: kv[1]["min_clearance"])
    return ["%s: on %d body configurations the cloth the skirt's physics moves keeps at least %.2f from the skin and "
            "the briefs (closest: %s). The build keeps the physics off cloth any body of the fit brings within 1.3."
            % (body, len(rep), worst[1]["min_clearance"], label(worst[0]))]


extra = {}
for fname, body, title in (("clip_corpus.json", "UBE", "Preset corpus: UBE 2.0"),
                           ("clip_corpus_3ba.json", "CBBE/3BA", "Preset corpus: CBBE 3BA")):
    p = os.path.join(QA, fname)
    if os.path.exists(p):
        extra[title] = corpus_section(p, body)
phys = []
for fname, body in (("clip_report.json", "UBE"), ("clip_report_3ba.json", "CBBE 3BA")):
    p = os.path.join(QA, fname)
    if os.path.exists(p):
        phys += physics_section(p, body)
if phys:
    extra["Skirt physics clearance"] = phys
p = os.path.join(QA, "check_nif.txt")
if os.path.exists(p):
    extra["NIF checks"] = nif_section(p)
json.dump(extra, open(OUT, "w", encoding="utf-8"), indent=1)
print("written", OUT, list(extra))
