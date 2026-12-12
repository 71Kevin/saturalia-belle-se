"""Debug: the sleeve's cut and boundary loops (runs in Blender)."""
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
import piece_sleeves as PS  # noqa: E402

work = sys.argv[sys.argv.index("--") + 1]
proxy = pickle.load(open(os.path.join(work, "proxy.pkl"), "rb"))
proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
skel = pickle.load(open(os.path.join(work, "ref", "skeleton.pkl"), "rb"))
side = -1
sv, st, used = PS.arm_skin(proxy, side, skel)
cen, se, sw = PS.axis(skel, side, sv)
grid, L, th, (tang, nrm, bnr) = PS.sleeve_grid(sv, cen, se, sw)
rows, cols = grid.shape[:2]
outer = np.cos(th) * (nrm[:, None, 0] * side) + np.sin(th) * (bnr[:, None, 0] * side)
print("rows", rows, "cols", cols)
for r in (rows - 12, rows - 6, rows - 1):
    print("row", r, "L %.2f" % L[r], "out", np.round(outer[r, ::7], 2))
# check frames continuity
dots = (nrm[1:] * nrm[:-1]).sum(1)
print("min frame continuity", dots.min(), "at", dots.argmin())
p = grid.reshape(-1, 3)
t = mk_geom.grid_tris(rows, cols, wrap=True)
print("grid boundary loops", [len(l) for l in mk_geom.boundary_loops(t)])
ring = np.linalg.norm(np.diff(np.concatenate([grid, grid[:, :1]], 1), axis=1), axis=2)
S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
rr, cc = np.divmod(np.arange(len(p)), cols)
attrs = {"S": S_, "s": L[rr], "out": outer.ravel()}
p2, t2, a2 = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, attrs, "S", np.cumsum(ring, 1)[:, -1])
print("after open: loops", [len(l) for l in mk_geom.boundary_loops(t2)])
wv, wt, first, inv = mk_fit.welded(p2, t2)
print("welded back: loops", [len(l) for l in mk_geom.boundary_loops(wt)], "verts", len(p2), "->", len(wv))
s_hem = sw + PS.HEM_PAST + PS.HEM_OUTER * np.clip(a2["out"], 0, 1) ** 1.5
f = np.minimum(a2["s"] - (L[0] + 0.6), s_hem - a2["s"])
v3, t3, a3 = mk_geom.iso_cut(p2, t2, f, a2)
print("cut: loops", [len(l) for l in mk_geom.boundary_loops(t3)])
wv, wt, first, inv = mk_fit.welded(v3, t3)
print("cut welded: loops", [len(l) for l in mk_geom.boundary_loops(wt)])
# flipped triangles (normal pointing at the axis) and where they are
fc = v3[t3].mean(1)
j = np.argmin(((fc[:, None, :] - cen[None]) ** 2).sum(2), 1)
radial = fc - cen[j]
fn = mk_geom.face_normals(v3, t3)
dots = (fn * radial).sum(1)
sign = np.sign(np.median(dots))
bad = np.nonzero(dots * sign < 0)[0]
print("triangles", len(t3), "flipped", len(bad))
if len(bad):
    th_b = np.arctan2(radial[bad] @ np.zeros(3) + (radial[bad] * bnr[j[bad]]).sum(1), (radial[bad] * nrm[j[bad]]).sum(1))
    print("flipped at s", np.round(np.unique(np.round(a3["s"][t3[bad][:, 0]], 1)), 1)[:20], "angles",
          np.round(np.unique(np.round(th_b, 1)), 1)[:20])
# edges longer than 1 unit (stretched across)
e = mk_geom.unique_edges(t3)
ln = np.linalg.norm(v3[e[:, 0]] - v3[e[:, 1]], axis=1)
print("long edges", (ln > 1.0).sum(), "max", ln.max())
# ring self-intersection: consecutive points' angle order
for r in (0, 2, rows // 2, rows - 1):
    g = grid[r] - cen[r]
    a = np.arctan2(g @ bnr[r], g @ nrm[r])
    da = np.diff(np.unwrap(a))
    print("row", r, "angle steps min %.3f max %.3f" % (da.min(), da.max()))
