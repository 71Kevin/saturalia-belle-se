"""Debug: bodice surface edges and the body's nipple landmarks (runs in Blender)."""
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
import piece_bodice as PB  # noqa: E402

work = sys.argv[sys.argv.index("--") + 1]
ref = pickle.load(open(os.path.join(work, "ref", "body.pkl"), "rb"))
body = mk_fit.Body(ref)
proxy = pickle.load(open(os.path.join(work, "proxy.pkl"), "rb"))
proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
for s in body.slider_names:
    if s.startswith("NippleLength") or s.startswith("AreolaeSizeBig") or s.startswith("Navel"):
        mag = np.linalg.norm(body.D[:, body.slider_names.index(s)], axis=1)
        sel = mag > 0.3 * mag.max()
        for side in (-1, 1):
            m = sel & (np.sign(body.v[:, 0]) == side)
            if m.any():
                c = (body.v[m] * mag[m, None]).sum(0) / mag[m].sum()
                print(s, side, c.round(2))
top, bot = PB.edges()
for th in np.linspace(0, np.pi, 9):
    print("theta %.2f top %.2f bot %.2f" % (th, top(np.array([th]))[0], bot(np.array([th]))[0]))
bp = PB.bodice_proxy(proxy)
v, t, attrs = PB.surface(bp)
loops = mk_geom.boundary_loops(t)
print("loops", [len(l) for l in loops])
for lp in loops:
    P = v[lp]
    th = np.arctan2(-P[:, 0], P[:, 1] - PB.AXIS_Y)
    for lo in np.linspace(-np.pi, np.pi, 13)[:-1]:
        m = (th >= lo) & (th < lo + np.pi / 6)
        if m.any():
            print("  th %5.2f..%5.2f z %.2f..%.2f n=%d" % (lo, lo + np.pi / 6, P[m, 2].min(), P[m, 2].max(), m.sum()))
print("surface z", v[:, 2].min(), v[:, 2].max())
