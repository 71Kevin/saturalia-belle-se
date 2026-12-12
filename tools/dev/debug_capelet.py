"""Debug: the capelet's outer surface orientation and its radius profile at the back (runs in Blender)."""
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import piece_capelet as PC  # noqa: E402

work = sys.argv[sys.argv.index("--") + 1]
ref = pickle.load(open(os.path.join(work, "ref", "body.pkl"), "rb"))
body = mk_fit.Body(ref)
proxy = pickle.load(open(os.path.join(work, "proxy.pkl"), "rb"))
proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
grid, th, tha, frac = PC.cape_grid(proxy)
rows, cols = grid.shape[:2]
c = 0      # back centre column
col = grid[:, c]
print("back column z:", np.round(col[::6, 2], 2))
print("back column y:", np.round(col[::6, 1], 2))
res = PC.build(body, proxy, print)
for p in res["parts"]:
    if p.name == "capelet":
        n = p.normals
        cen = p.v
        radial = np.c_[cen[:, 0], cen[:, 1] - np.median(cen[:, 1]), np.zeros(len(cen))]
        d = (n * radial).sum(1)
        print("outer verts", len(p.v), "normals facing inward:", (d < 0).sum())
        back = cen[:, 1] < -4
        zs = cen[back & (d < 0), 2]
        if len(zs):
            print("inward-facing back verts z range", zs.min(), zs.max())
    if p.name.startswith("throatbow_knot"):
        print("bow knot centre", p.v.mean(0).round(2))
    if p.name.startswith("tie"):
        print(p.name, "from", p.v[:8].mean(0).round(2), "to", p.v[-10:].mean(0).round(2))
