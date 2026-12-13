"""Reads back built NIFs and reports what the game and BodySlide will see (runs inside Blender):
shapes, vertex/triangle counts, bones, partitions, shader type and textures, extra data, weight sanity.
  blender -b --factory-startup --python tools/check_nif.py -- <nif> [<nif> ...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import mk_nif  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
problems = 0
# texture stretch (the ratio of the two singular values of a triangle's 3D-to-uv map) over a shape's own texture
# islands: triangles whose texel density is near the shape's median (uniform material patches and rims are mapped at
# other scales and left out). The Capelet's first uvs, an arc length round each ring, sheared one half up to 70:1
STRETCH_LIMIT = (1.35, 3.0)      # median, 95th percentile
FUR_LIMIT = (1.5, 3.0)           # fur rolls: round a tight torus the two directions differ by nature
# the pumps' leather (StockingsShoe): a closed toe cup unwrapped whole (a seam would show on the glossy white as a line
# in its baked shading) differs by nature as well, and its texture is a plain colour (a 1.5% mottle): the fur's limits
CUP_LIMIT = FUR_LIMIT
# not checked: the body's own skin (UBE's and 3BA's uvs), Yulestar (its candy stripes and crystal are painted along
# its own mapping) and uniform patches (gold, satin, soles, linings). The pumps' leather (StockingsShoe) is checked:
# its island is the pump's own unwrap; the stiletto in it is a patch at another scale, left out by its density
NOT_CHECKED = ("BaseShape", "3BA", "3BA_Vagina", "3BA_Anus")


def uv_stretch(v, t, uv):
    if uv is None or len(uv) != len(v) or len(t) == 0:
        return None
    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    a = np.linalg.norm(e1, axis=1)
    x = e1 / np.maximum(a, 1e-12)[:, None]
    y = np.cross(np.cross(e1, e2), x)
    y /= np.maximum(np.linalg.norm(y, axis=1), 1e-12)[:, None]
    P = np.stack([np.stack([a, np.zeros(len(a))], 1), np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)], 1)
    U = np.stack([uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]], 1)
    ok = np.abs(np.linalg.det(P)) > 1e-8
    if ok.sum() < 8:
        return None
    s = np.linalg.svd(np.linalg.solve(P[ok], U[ok]), compute_uv=False)
    good = s[:, 1] > 1e-12
    s = s[good]
    dens = np.sqrt(s[:, 0] * s[:, 1])
    med = np.median(dens)
    isl = (dens > 0.6 * med) & (dens < 1.7 * med)
    if isl.sum() < 8:
        return None
    r = s[isl, 0] / s[isl, 1]
    return float(np.median(r)), float(np.percentile(r, 95)), int(isl.sum())
for path in argv:
    nif = mk_nif.NifFile(path)
    print("==", os.path.basename(path), "root", nif.rootName, "shapes", len(nif.shapes))
    for ed in nif.root.extra_data():
        print("   root extra", ed.blockname, getattr(ed, "name", ""), getattr(ed, "string_data", ""))
    for s in nif.shapes:
        sh = mk_nif.read_shape(s)
        w = sh["w"]
        wsum = w.sum(1) if w.size else np.ones(len(sh["v"]))
        maxb = (w > 0).sum(1).max() if w.size else 0
        bad = np.abs(wsum - 1) > 0.01 if w.size else np.zeros(len(sh["v"]), bool)
        print("   %-18s v=%6d t=%6d bones=%3d parts=%s shader=%d flags1=%s maxbones/vert=%d unweighted=%d"
              % (sh["name"], len(sh["v"]), len(sh["t"]), len(sh["bones"]), sh["partitions"],
                 int(sh["shader"].get("Shader_Type", -1)), hex(int(sh["shader"].get("Shader_Flags_1", 0))), maxb,
                 int(bad.sum())))
        print("      textures", {k: v for k, v in sh["textures"].items()})
        if sh["extras"]:
            print("      extras", [(n, (v[:60] + "...") if len(v) > 60 else v) for n, v in sh["extras"]])
        # Skyrim SE shapes hold at most 65,535 vertices and triangles (16-bit counts); a count of exactly 65,535 is
        # what a larger shape is cut down to on writing
        if bad.any() or len(sh["v"]) > 65535 or len(sh["t"]) >= 65535:
            problems += 1
            print("      PROBLEM: weights or counts (v=%d, t=%d)" % (len(sh["v"]), len(sh["t"])))
        # the cloth's own islands (velvet, lace, fur)
        name = sh["name"]
        if not (name.endswith(("Gold", "Satin", "Sole", "Lining")) or name.startswith(("Yulestar", "Scb"))
                or name in NOT_CHECKED):
            st = uv_stretch(sh["v"], sh["t"], sh.get("uv"))
            if st is not None:
                lim = FUR_LIMIT if "Fur" in name else CUP_LIMIT if name.endswith("Shoe") else STRETCH_LIMIT
                print("      uv stretch median %.2f, 95%% %.2f (%d triangles)" % st)
                if st[0] > lim[0] or st[1] > lim[1]:
                    problems += 1
                    print("      PROBLEM: texture stretched (limits %.2f / %.2f)" % lim)
print("PROBLEMS", problems)
