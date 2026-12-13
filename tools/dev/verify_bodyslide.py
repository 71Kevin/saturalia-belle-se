"""Compares BodySlide's output with the projects' ShapeData NIFs (runs inside Blender):
  blender -b --factory-startup --python tools/dev/verify_bodyslide.py -- [<shapedata_dir> <output_dir>]
Checks that every shape, vertex/triangle count, bone list, alpha and texture set and the root's strings (the pumps'
heel height for RaceMenu) survived, and prints how far each shape moves between the weight-0 and weight-100 builds
and from its source.
Default folders: the UBE projects of the installed mod and the UBE BodySlide output mod."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import mk_nif  # noqa: E402

MODS = r"C:\path\to\MO2\mods"
MAIN = os.path.join(MODS, "[NoDelete] Tinesh - Saturalia Belle (3BA + UBE)")
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
src_dir, out_dir = args[:2] if len(args) >= 2 else (
    os.path.join(MAIN, r"CalienteTools\BodySlide\ShapeData\Saturalia Belle"),
    os.path.join(MODS, r"[NoDelete] Tinesh - BodySlide Output UBE\meshes\!UBE\Tinesh\SaturaliaBelle"))
PROJECTS = ["Bodice", "Briefs", "Capelet", "Sleeves", "Stockings", "Choker"]
problems = []


def load(path):
    nif = mk_nif.NifFile(path)
    return nif, {s.name: mk_nif.read_shape(s) for s in nif.shapes}


def root_strings(nif):
    return [(ed.name, ed.string_data) for ed in nif.root.extra_data() if ed.blockname == "NiStringExtraData"]


for proj in PROJECTS:
    src_nif, src = load(os.path.join(src_dir, proj + ".nif"))
    outs = {k: load(os.path.join(out_dir, "%s_%d.nif" % (proj.lower(), k))) for k in (0, 1)}
    print("==", proj, "shapes src", len(src), "out", len(outs[0][1]), len(outs[1][1]))
    for k, (nif, sh) in outs.items():
        if set(sh) != set(src):
            problems.append("%s_%d shape set differs: %s" % (proj, k, sorted(set(sh) ^ set(src))))
        for name in set(sh) & set(src):
            s, r = sh[name], src[name]
            if len(s["v"]) != len(r["v"]) or len(s["t"]) != len(r["t"]):
                problems.append("%s_%d %s vertex/triangle count differs" % (proj, k, name))
            for field in ("bones", "alpha", "textures"):
                if s[field] != r[field]:
                    problems.append("%s_%d %s %s differ" % (proj, k, name, field))
        if root_strings(nif) != root_strings(src_nif):
            problems.append("%s_%d root strings differ" % (proj, k))
    for name in sorted(outs[1][1]):
        a, b = outs[0][1][name]["v"], outs[1][1][name]["v"]
        d01 = float(np.linalg.norm(a - b, axis=1).max()) if len(a) == len(b) else -1
        ds = (float(np.linalg.norm(b - src[name]["v"], axis=1).max())
              if name in src and len(b) == len(src[name]["v"]) else -1)
        print("   %-22s v=%6d  |w0-w100| max %.3f  |w100-src| max %.3f  alpha=%s"
              % (name, len(b), d01, ds, outs[1][1][name]["alpha"]))
    strings = root_strings(outs[1][0])
    if strings:
        print("   root strings", strings)
print("PROBLEMS", len(problems))
for p in problems:
    print("  ", p)
