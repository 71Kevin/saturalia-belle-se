"""Saturalia Belle Stockings (slot 37): thigh-high crimson velvet sock boots on gold stiletto heels, a white faux-fur
cuff at mid-thigh and two white pompoms hanging from it on emerald cords.

The stocking is the skin's own surface moved out a little: the body's legs from mid-thigh to the ankle and UBE's feet
in the high-heel pose (the feet slider set's "HiHeelz_CBBE" at 0.75, baked in), welded at the ankle seam, ending in a
pointed toe box past the toes. The feet are not part of the item (the velvet covers them). The shoe under it: a thin
dark sole under the whole foot (flat on the ground under the ball and the toes, over the arch to the heel seat, its
edge showing round the foot) and a gold stiletto under the heel seat, as wide as the seat at the top, tapering fast
to a slim tip with a dark top-lift. (First made with a sole under the forefoot only and a thin gold spike under the
heel: in game the foot read as a sock with a pin in it and the sole's ragged edge showed through.) RaceMenu lifts
the character by the heel's height (SDTA, as the Sun Dancer's sandals)."""
import os
import pickle

import numpy as np

import mk_blend
import mk_fit
import mk_geom
import piece_wrap as W
import sb_shapes as S
from mk_parts import Part, solid_parts

STEM = "Stockings"
OFF = 0.13              # the velvet off the skin
THICK = 0.07
SEAM = (10.6, 11.4)     # UBE: feet mesh below, body mesh above
HH_SLIDER = "HiHeelz_CBBE"
HH_AMOUNT = 0.75        # of the slider: at full it is a 12 cm platform-less stiletto (8.6 units); 0.75 ~ 9 cm
TOP = (51.6, 50.4)      # the cuff's height on the outer and on the inner side of the thigh
FUR_R = (0.58, 0.68)
SOLE_T = 0.16           # the sole under the ball and the toes, flat on the ground
SHANK_T = 0.11          # over the arch and under the heel seat
SOLE_EDGE = 0.07        # how far the sole stands out round the foot (its edge shows under the velvet)
SOLE_BAND = 0.32        # the foot's underside: the stocking within this of its lowest point at each station
SOLE_STATIONS = 64
SOLE_ACROSS = 13
HEEL_TOP = (0.72, 0.92)  # the stiletto's half width and half length at the top, under the heel seat (2 x 2.6 cm)
HEEL_TIP = (0.24, 0.27)  # at the tip (7 x 8 mm)
TOPLIFT = 0.16          # the dark top-lift at the tip
POM_R = 0.72


class Union:
    """Weights and slider data in the union of the body's and the feet's bones and sliders (piece_sandals.Union,
    without the feet's high-heels slider)."""

    def __init__(self, proxy, feet):
        self.bones = list(proxy.bones) + [b for b in feet.bones if b not in proxy.bones]
        fs = [s for s in feet.slider_names if s not in proxy.slider_names and not s.startswith("HiHeelz")]
        self.sliders = list(proxy.slider_names) + fs
        self.pb = [self.bones.index(b) for b in proxy.bones]
        self.fb = [self.bones.index(b) for b in feet.bones]
        self.ps = [self.sliders.index(s) for s in proxy.slider_names]
        self.fs_src = [k for k, s in enumerate(feet.slider_names) if s in self.sliders]
        self.fs = [self.sliders.index(feet.slider_names[k]) for k in self.fs_src]


def load_feet(work):
    fref = pickle.load(open(os.path.join(work, os.environ.get("MK_REF", "ref"), "feet.pkl"), "rb"))
    feet = mk_fit.Body(fref, shape_names=("Feet",))
    k = feet.slider_names.index(HH_SLIDER)
    hv = feet.v + HH_AMOUNT * feet.D[:, k].astype(np.float64)
    return feet, hv


def leg_submesh(proxy, side):
    """The proxy's triangles of one leg from 2 units above the cuff down to the ankle seam."""
    v, t = proxy.v, proxy.t
    legb = proxy.mask_bones(("Thigh", "Calf", "Foot", "Toe"))
    tv = v[t]
    keep = (tv[:, :, 2].max(1) < TOP[0] + 2.0) & (tv[:, :, 2].min(1) > SEAM[0] - 0.6) & \
           (np.sign(tv[:, :, 0]).sum(1) == 3 * side) & (legb[t].min(1) > 0.3)
    sv, st, _, used = mk_geom.compact(v, t[keep])
    e = mk_geom.unique_edges(st)
    lab = mk_geom.components(len(sv), e[:, 0], e[:, 1])
    big = np.bincount(lab[st[:, 0]]).argmax()
    sel = lab[st[:, 0]] == big
    sv, st, _, used2 = mk_geom.compact(sv, st[sel])
    return sv, st, used[used2]


def foot_submesh(feet, hv, side):
    t = feet.t
    keep = np.sign(hv[t][:, :, 0]).sum(1) == 3 * side
    sv, st, _, used = mk_geom.compact(hv, t[keep])
    return sv, st, used


def surface(proxy, feet, hv, side):
    """One stocking's skin surface (leg + high-heeled foot, welded at the seam), with the source of every vertex
    (0 = body proxy, 1 = feet) and its index there."""
    lv, lt, lidx = leg_submesh(proxy, side)
    fv, ft, fidx = foot_submesh(feet, hv, side)
    v = np.vstack([lv, fv])
    t = np.vstack([lt, ft + len(lv)])
    src = np.concatenate([np.zeros(len(lv), np.int64), np.ones(len(fv), np.int64)])
    sidx = np.concatenate([lidx, fidx])
    wv, wt, first, inv = mk_fit.welded(v, t, tol=2e-3)
    src, sidx = src[first], sidx[first]
    # the toenails are separate little meshes: only the largest piece stays
    e = mk_geom.unique_edges(wt)
    lab = mk_geom.components(len(wv), e[:, 0], e[:, 1])
    big = np.bincount(lab[wt[:, 0]]).argmax()
    wv, wt, _, used = mk_geom.compact(wv, wt[lab[wt[:, 0]] == big])
    src, sidx = src[used], sidx[used]
    # and the holes under them in the toes are closed (a fan from each hole's centre, taking its rim's first
    # vertex as its source); the top edge stays open
    extra_v, extra_src, extra_idx, fans = [], [], [], []
    for lp in mk_geom.boundary_loops(wt):
        lp = np.asarray(lp)
        if wv[lp, 2].mean() > 30.0:
            continue
        c = len(wv) + len(extra_v)
        extra_v.append(wv[lp].mean(0))
        extra_src.append(src[lp[0]])
        extra_idx.append(sidx[lp[0]])
        f = np.stack([lp, np.roll(lp, -1), np.full(len(lp), c)], 1)
        fans.append(f)
    if extra_v:
        wv = np.vstack([wv, np.array(extra_v)])
        nf = np.vstack(fans)
        # winding like the neighbouring skin
        fn = mk_geom.face_normals(wv, nf)
        out = wv[nf].mean(1) - wv[nf[:, 2]]
        wt = np.vstack([wt, nf])
        src = np.concatenate([src, extra_src])
        sidx = np.concatenate([sidx, extra_idx])
        del fn, out
    wt = _consistent(wv, wt)
    # outward: the signed volume round the surface's centre is positive (the open top is small)
    c = wv.mean(0)
    a, b, d = wv[wt[:, 0]] - c, wv[wt[:, 1]] - c, wv[wt[:, 2]] - c
    if (a * np.cross(b, d)).sum() < 0:
        wt = wt[:, ::-1].copy()
    loops = mk_geom.boundary_loops(wt)
    return wv, wt, src, sidx, loops


def _consistent(v, t):
    """Triangles wound like their neighbours (the hole fans were added with an arbitrary winding): flood fill over
    shared edges, then the whole surface turned outward."""
    from collections import defaultdict, deque
    edge_tris = defaultdict(list)
    for i, tri in enumerate(t):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_tris[(min(a, b), max(a, b))].append(i)
    t = t.copy()
    seen = np.zeros(len(t), bool)
    for s in range(len(t)):
        if seen[s]:
            continue
        seen[s] = True
        dq = deque([s])
        while dq:
            i = dq.popleft()
            tri = t[i]
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                for j in edge_tris[(min(a, b), max(a, b))]:
                    if seen[j]:
                        continue
                    o = t[j]
                    # a consistent neighbour has the shared edge the other way round
                    same = any((o[k] == a and o[(k + 1) % 3] == b) for k in range(3))
                    if same:
                        t[j] = o[::-1]
                    seen[j] = True
                    dq.append(j)
    return t


AXIS_STEP = 0.25        # rings along the stocking's axis
AXIS_COLS = 56          # points round each ring
TOE_LEN = 1.4           # the pointed toe box reaches this far past the toes (2 cm)
TOE_RINGS = 11


def axis_points(sv):
    """The stocking's axis through the skin: slab centroids down the leg (cuff to ankle), then slice centroids
    along the high-heeled foot (heel to toes), as a smooth polyline resampled every AXIS_STEP."""
    pts = []
    for z in (TOP[0] + 1.0, 46.0, 40.0, 34.0, 28.0, 22.0, 16.0, 12.5):
        m = np.abs(sv[:, 2] - z) < 0.6
        if m.sum() > 6:
            pts.append(sv[m].mean(0))
    foot = sv[sv[:, 2] < 10.0]
    y0, y1 = foot[:, 1].min(), foot[:, 1].max()
    L = y1 - y0
    for f in (0.32, 0.55, 0.74, 0.9):
        m = np.abs(foot[:, 1] - (y0 + f * L)) < 0.45
        if m.sum() > 4:
            c = foot[m].mean(0)
            pts.append(c)
    pts = np.array(pts)
    path = mk_geom.catmull_rom(pts, 10)
    total = S.arc_length(path)[-1]
    path = mk_geom.resample_polyline(path, int(total / AXIS_STEP) + 1)
    # a wide bend at the ankle: the rings on the inside of a tight bend crossed each other (a crease across the
    # front of the ankle)
    for _ in range(140):
        path[1:-1] = 0.5 * path[1:-1] + 0.25 * (path[:-2] + path[2:])
    path = mk_geom.resample_polyline(path, int(S.arc_length(path)[-1] / AXIS_STEP) + 1)
    # past the last centroid toward the tip of the toes (the cap closes the stocking there)
    tip_dir = mk_geom.normalize(path[-1] - path[-4])
    tip = foot[np.argmax(foot @ tip_dir)]
    reach = float((tip - path[-1]) @ tip_dir)
    ext = [path[-1] + tip_dir * d for d in np.arange(AXIS_STEP, max(reach - 0.05, AXIS_STEP), AXIS_STEP)]
    if ext:
        path = np.vstack([path, np.array(ext)])
    return path


def axis_grid(sv, side):
    """Rings round the axis: each skin vertex belongs to its nearest axis point; every ring takes the convex hull of
    its own and its neighbours' vertices (in the ring's plane) and lies OFF beyond it, so the cloth spans the hollows
    (back of the knee, between the toes) as stretched velvet does. The angles start at the back of the leg (pi from
    the front, under the foot on the foot) and the last rings round off the toe."""
    from sb_shapes import hull_radius
    path = axis_points(sv)
    tang, nrm, bnr = mk_geom.frames_along(path, up=(0, 1.0, 0))
    if np.dot(nrm[0], [0, 1.0, 0]) < 0:
        nrm, bnr = -nrm, -bnr
    m = len(path)
    near = np.empty(len(sv), np.int64)
    for a in range(0, len(sv), 2048):
        d = ((sv[a:a + 2048, None, :] - path[None]) ** 2).sum(2)
        near[a:a + 2048] = np.argmin(d, 1)
    th = np.pi + 2 * np.pi * np.arange(AXIS_COLS) / AXIS_COLS
    R = np.full((m, AXIS_COLS), np.nan)
    for j in range(m):
        sel = np.abs(near - j) <= 1
        if sel.sum() < 8:
            continue
        rel = sv[sel] - path[j]
        a = rel @ nrm[j]
        b = rel @ bnr[j]
        R[j] = hull_radius(b, a, np.arctan2(np.sin(th), np.cos(th)))     # (sin th, cos th) on (b, a)
    good = np.isfinite(R).all(1) & (R.min(1) > 0.05)
    last = int(np.nonzero(good)[0].max())
    for j in range(m):
        if not good[j]:
            k = np.nonzero(good)[0][np.argmin(np.abs(np.nonzero(good)[0] - j))]
            R[j] = R[k]
    # smooth along the axis (a slice's hull jumps with the vertices that fall in it) without shrinking under it
    hull = R.copy()
    for _ in range(4):
        R[1:-1] = np.maximum(hull[1:-1], 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:])
        R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
    R = np.maximum(R, hull)
    # the toe: the rings past the last full slice make the pointed toe box (below)
    rows = last + 1 + TOE_RINGS
    path = path[:rows] if rows <= m else np.vstack([path, path[-1] + tang[-1] * AXIS_STEP *
                                                    np.arange(1, rows - m + 1)[:, None]])
    if rows > m:
        nrm = np.vstack([nrm, np.repeat(nrm[-1:], rows - m, 0)])
        bnr = np.vstack([bnr, np.repeat(bnr[-1:], rows - m, 0)])
        R = np.vstack([R, np.repeat(R[-1:], rows - m, 0)])
        tang = np.vstack([tang, np.repeat(tang[-1:], rows - m, 0)])
    R = R[:rows] + OFF
    # the shoe's front, from the ball of the foot (the forefoot's widest ring, j0) to a point TOE_LEN past the toes:
    # every section a smooth rounded box (toe_box, underside level) whose width and height follow one smooth curve
    # down to the tip but never come inside the skin of their slab. (Following the toes' own hull made a toe sock, the
    # big toe a lobe; a vamp narrowing to the toes' width and then a toe box of constant size made a step and a crease
    # round the forefoot.) The rings behind the ball grow into the box over BOX_BLEND rings.
    tl, nl, bl = tang[last], nrm[last], bnr[last]
    reach = max(0.0, float(((sv - path[last]) @ tl).max()))
    total = reach + TOE_LEN
    centres = {j: path[j] for j in range(last + 1)}
    frames = {j: (tang[j], nrm[j], bnr[j]) for j in range(last + 1)}
    for k in range(TOE_RINGS):
        centres[last + 1 + k] = path[last] + tl * total * (k + 1) / (TOE_RINGS + 1.0)
        frames[last + 1 + k] = (tl, nl, bl)
    foot = [j for j in range(last + 1) if path[j, 2] < SEAM[0] - 1.0 and abs(tang[j][2]) < 0.8]
    own = {}
    for j in foot[len(foot) // 2:] + list(range(last + 1, rows)):
        tj, nj, bj = frames[j]
        rj = sv - centres[j]
        slab = np.abs(rj @ tj) < 0.25
        ring = R[j] if j <= last else np.full(len(th), 0.05)
        own[j] = np.array(toe_box(ring, th, tj, nj, bj, rj[slab])["shape"])
    j0 = max((j for j in own if j <= last), key=lambda j: own[j][2])
    js = list(range(j0, rows))
    O = np.array([own[j] for j in js])                         # sc, dc, W, H (d downward), each ring's own box
    cen = np.array([centres[j] for j in js])
    s_along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cen, axis=0), axis=1))])
    t_ = s_along / (s_along[-1] + total / (TOE_RINGS + 1.0))
    W = np.maximum(O[0, 2] * (1 - t_ ** 1.8) ** 0.6, O[:, 2])
    H = np.maximum(O[0, 3] * (1 - t_ ** 1.5) ** 0.75, O[:, 3])
    bottom = O[:, 1] + O[:, 3]
    bottom[len(js) - TOE_RINGS:] = bottom[len(js) - TOE_RINGS - 1]      # level under the point
    sc = O[:, 0].copy()
    sc[len(js) - TOE_RINGS:] = sc[len(js) - TOE_RINGS - 1]
    for _ in range(4):
        for a in (W, H, sc, bottom):
            a[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
        W[:] = np.maximum(W, O[:, 2])
        H[:] = np.maximum(H, O[:, 3])
        bottom[:] = np.maximum(bottom, O[:, 1] + O[:, 3])
        W[:] = np.maximum.accumulate(W[::-1])[::-1]               # never growing toward the point
        H[:] = np.maximum.accumulate(H[::-1])[::-1]
    shp = np.stack([sc, bottom - H, W, H], 1)
    radii = {}
    for i, j in enumerate(js):
        tj, nj, bj = frames[j]
        radii[j] = toe_box(None, th, tj, nj, bj, None, like={"shape": tuple(shp[i])})
    for j in range(j0, last + 1):
        R[j] = radii[j]
    for j in range(max(0, j0 - BOX_BLEND), j0):
        w = (j - (j0 - BOX_BLEND)) / float(BOX_BLEND)
        w = w * w * (3 - 2 * w)
        bj = toe_box(None, th, tang[j], nrm[j], bnr[j], None, like={"shape": tuple(shp[0])})
        R[j] = np.maximum(R[j], R[j] * (1 - w) + bj * w)
    grid = (path[:, None, :] + R[:, :, None] * (np.cos(th)[None, :, None] * nrm[:rows, None, :] +
                                                np.sin(th)[None, :, None] * bnr[:rows, None, :]))
    ud = np.cos(th)[:, None] * nl + np.sin(th)[:, None] * bl
    for k in range(TOE_RINGS):
        j = last + 1 + k
        grid[j] = centres[j] + radii[j][:, None] * ud
    phi = down_angle(tl, nl, bl)
    d_hat = np.cos(phi) * nl + np.sin(phi) * bl
    # the point: a little ahead of the last ring's middle (low on the line, it pinched the toe's end)
    tip = grid[rows - 1].mean(0) + tl * total / (TOE_RINGS + 1.0) * 0.6 + d_hat * 0.1
    return grid, rows, AXIS_COLS, tip


BOX_BLEND = 12          # forefoot rings over which the toe box's section comes in


def toe_box(r, th, tang, nrm, bnr, extra, like=None):
    """A smooth rounded box in a ring's plane (sideways s, down d: world down in the plane), enclosing the ring
    (radii r at angles th round nrm/bnr) and the points `extra` (offsets from the ring's centre, plus OFF): a
    superellipse, round on top (2.0, as the vamp it continues) and at the sides (2.2), level underneath (3.5: the
    sole runs under it), grown until
    nothing is outside. like: another box whose size and centre (relative to the ring's centre) are reused (the
    forefoot's rings take the toe box's own). Returns the box's radius along each ring direction (and its shape)."""
    phi = down_angle(tang, nrm, bnr)
    d_hat = np.cos(phi) * nrm + np.sin(phi) * bnr
    s_hat = np.cross(tang, d_hat)
    ud = np.cos(th)[:, None] * nrm + np.sin(th)[:, None] * bnr
    a, b = ud @ s_hat, ud @ d_hat

    def inside(s, d, sc, dc, W, H):
        n_d = np.where(d > dc, 3.5, 2.0)
        return np.abs((s - sc) / W) ** 2.2 + np.abs((d - dc) / H) ** n_d - 1.0

    if like is None:
        s = np.concatenate([r * a, extra @ s_hat])
        d = np.concatenate([r * b, extra @ d_hat])
        # a little room over the skin (at exactly OFF, push_out still pushed a band over the toes: a crease at its edge)
        pad = np.concatenate([np.zeros(len(r)), np.full(len(extra), OFF + 0.12)])
        lo_s, hi_s = (s - pad).min(), (s + pad).max()
        lo_d, hi_d = (d - pad).min(), (d + pad).max()
        sc, dc = 0.5 * (lo_s + hi_s), 0.5 * (lo_d + hi_d)
        W, H = 0.5 * (hi_s - lo_s), 0.5 * (hi_d - lo_d)
        for _ in range(60):
            if (inside(s, d, sc, dc, W, H) <= 1e-6).all():
                break
            W, H = W * 1.02, H * 1.02
    else:
        sc, dc, W, H = like["shape"]
    lo, hi = np.zeros(len(th)), np.full(len(th), 4.0 * max(W, H) + abs(sc) + abs(dc))
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        out = inside(mid * a, mid * b, sc, dc, W, H) > 0
        lo, hi = np.where(out, lo, mid), np.where(out, mid, hi)
    R = 0.5 * (lo + hi)
    return R if like is not None else {"R": R, "shape": (sc, dc, W, H)}


def down_angle(tang, nrm, bnr):
    """The angle (th, as the rings count it: cos th along nrm, sin th along bnr) of world down in a ring's plane."""
    d = np.array([0, 0, -1.0]) - tang * (-tang[2])
    return float(np.arctan2(d @ bnr, d @ nrm))


def top_field(v, side):
    """>= 0 below the cuff line: higher on the outer side of the thigh than on the inner."""
    # angle round the thigh from the outer side: the outer side is x*side > the thigh's middle
    cx = np.median(v[v[:, 2] > TOP[1] - 1.0, 0]) if (v[:, 2] > TOP[1] - 1.0).any() else side * 8.0
    outer = np.clip((v[:, 0] - cx) * side / 4.0, -1, 1)
    z_top = 0.5 * (TOP[0] + TOP[1]) + 0.5 * (TOP[0] - TOP[1]) * outer
    return z_top - v[:, 2]


def build(body, proxy, log=print, work=None):
    work = work or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "cache")
    feet, hv = load_feet(work)
    un = Union(proxy, feet)
    skel = pickle.load(open(os.path.join(work, "ref", "skeleton.pkl"), "rb"))
    parts = []
    lowest = []
    hh_moved = np.abs(hv - feet.v).max()
    log("stockings: high-heel pose moves the feet up to %.2f" % hh_moved)
    for side in (-1, 1):
        sv, st, src, sidx, loops = surface(proxy, feet, hv, side)
        log("stockings %d: skin %d verts, %d tris, %d boundary loop(s) %s" % (side, len(sv), len(st), len(loops),
                                                                              [len(l) for l in loops]))
        # weights and slider data from where each vertex came from
        n = len(sv)
        Wt = np.zeros((n, len(un.bones)))
        Dt = np.zeros((n, len(un.sliders), 3), dtype=np.float32)
        b = src == 0
        Wt[np.ix_(b, un.pb)] = proxy.w[sidx[b]]
        Dt[np.ix_(b, un.ps)] = proxy.D[sidx[b]]
        f = src == 1
        Wt[np.ix_(f, un.fb)] = feet.w[sidx[f]]
        Dt[np.ix_(np.nonzero(f)[0], un.fs)] = feet.D[sidx[f]][:, un.fs_src]
        skin = mk_fit.layer_body(sv, st, np.zeros((n, 1, 3), np.float32))
        # the stocking: a grid round a bent axis (cuff -> ankle -> toe), each ring on its slice's convex hull,
        # the texture seam down the back of the leg and under the foot
        tag = "L" if side < 0 else "R"
        grid, rows, cols, tip = axis_grid(sv, side)
        p = np.vstack([grid.reshape(-1, 3), tip[None]])
        t = mk_geom.grid_tris(rows, cols, wrap=True)
        last = (rows - 1) * cols
        # the cap over the toe: traverses the last ring's edges the other way round from the grid's triangles
        cap = np.array([[last + c, last + (c + 1) % cols, rows * cols] for c in range(cols)])
        t = np.vstack([t, cap])
        # outward winding
        if (mk_geom.face_normals(p, t) * (p[t].mean(1) - mk_blend.nearest(skin.tree, p[t].mean(1))[0])).sum() < 0:
            t = t[:, ::-1].copy()
        pairs = mk_geom.neighbor_pairs(t, len(p))
        p = mk_geom.taubin(p, pairs, iters=8)
        # the toe box and the cap smoothed harder (small wrinkles where the rings close), the smoothing growing ring
        # by ring from the forefoot to the point (a step in it left a crease round the foot)
        for back in range(TOE_RINGS + BOX_BLEND, TOE_RINGS // 2, -2):
            toe = np.zeros(len(p), bool)
            toe[(rows - back) * cols:] = True
            p = mk_geom.taubin(p, pairs, iters=3, fixed=~toe)
        p = mk_fit.push_out(p, skin, OFF, iters=3)
        # anything push_out still moved alone on the forefoot relaxed into its neighbours, and pushed again
        toe = np.zeros(len(p), bool)
        toe[(rows - TOE_RINGS - BOX_BLEND) * cols:] = True
        p = mk_fit.push_out(mk_geom.taubin(p, pairs, iters=6, fixed=~toe), skin, OFF, iters=3)
        ng = rows * cols
        rr, cc = np.divmod(np.arange(ng), cols)
        g = p[:ng].reshape(rows, cols, 3)
        ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
        # round the leg: the arc length from the front line, both ways to the seam down the back (the island's two
        # edges). Counted from the seam, the rings' growing and shrinking circumference slid the rows against each
        # other further and further round (stretch up to 3.7:1 at the front); from the middle, half that at most
        tot = ring.sum(1)
        S_ = (np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1) - 0.5 * tot[:, None]).ravel()
        Lrow = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1))])
        tipL = Lrow[-1] + float(np.linalg.norm(p[ng] - g[-1].mean(0)))
        attrs = {"S": np.append(S_, 0.0), "L": np.append(Lrow[rr], tipL),
                 "seam": np.append((cc == 0).astype(float), 0.0)}
        p, t, attrs = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, attrs, "S", 0.5 * tot)
        nrm_c = None
        fcut = top_field(p, side)
        v2, t2, a2 = mk_geom.iso_cut(p, t, fcut, attrs)
        v2 = S.smooth_boundary_welded(v2, t2, iters=6, lam=0.4)
        v2 = mk_fit.push_out(v2, skin, OFF, iters=2)
        v2, dropped = last_shape(v2, t2)
        log("stockings %d: underside levelled (the arch filled in by up to %.2f)" % (side, dropped))
        # weights and slider data: barycentric from the skin under every vertex
        loc, _, face, _ = mk_blend.nearest(skin.tree, v2)
        tri = st[face]
        bc = mk_blend.barycentric(loc, sv[tri[:, 0]], sv[tri[:, 1]], sv[tri[:, 2]])
        W2 = np.einsum("nk,nkb->nb", bc, Wt[tri])
        D2 = np.einsum("nk,nksd->nsd", bc, Dt[tri])
        W2 = mk_geom.smooth(W2, mk_geom.neighbor_pairs(t2, len(v2)), 2, 0.5)
        W2 /= np.maximum(W2.sum(1, keepdims=True), 1e-9)
        # normals of the closed surface for both sides of the texture seam
        wv_, wt_, first_, inv_ = mk_fit.welded(v2, t2)
        nrm2 = mk_geom.vertex_normals(wv_, wt_)[inv_]
        uv = np.stack([a2["S"], a2["L"]], 1)
        del nrm_c
        sp = solid_parts("stocking" + tag, STEM, v2, t2, uv, W2, D2, THICK, ("stocking", "patch:lining", "patch:edge"),
                         ("velvet", "lining", "edge"), rim_segments=2, normals=nrm2)
        for q in sp:
            q.bones = list(un.bones)
            q.sliders = list(un.sliders)
        parts += sp
        # fur cuff on the top edge
        wv2, wt2, first2, inv2 = mk_fit.welded(v2, t2)
        top_loop = max(mk_geom.boundary_loops(wt2), key=lambda l: wv2[l, 2].mean())
        P = wv2[top_loop]
        P = mk_geom.resample_polyline(P, max(40, int(S.arc_length(P, True)[-1] / 0.13)), closed=True)
        P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        loc, nn, _, _ = mk_blend.nearest(skin.tree, P)
        nn = nn * np.sign(((P - loc) * nn).sum(1, keepdims=True) + 1e-9)
        centre = loc + nn * (FUR_R[0] + 0.05) + np.array([0, 0, 0.12])
        treev = (mk_blend.bvh(v2, t2), t2)
        loc2, _, face2, _ = mk_blend.nearest(treev[0], centre)
        tri2 = t2[face2]
        bc2 = mk_blend.barycentric(loc2, v2[tri2[:, 0]], v2[tri2[:, 1]], v2[tri2[:, 2]])
        Wc = np.einsum("nk,nkb->nb", bc2, W2[tri2])
        Dc = np.einsum("nk,nksd->nsd", bc2, D2[tri2])
        for q, srcp in S.fur_trim("fur_cuff" + tag, STEM + "Fur", centre, nn, FUR_R[0], FUR_R[1], closed=True,
                                  island="fur_stocking"):
            q.w, q.D = Wc[srcp], Dc[srcp]
            q.bones = list(un.bones)
            q.sliders = list(un.sliders)
            parts.append(q)
        # two pompoms on emerald cords hanging from the outer side of the cuff
        outer_i = int(np.argmax(centre[:, 0] * side))
        oc, on = centre[outer_i], nn[outer_i]
        w0, D0 = Wc[outer_i], Dc[outer_i]
        for k, (dx, drop) in enumerate(((-0.45, 2.6), (0.5, 3.4))):
            down = np.array([0, 0, -1.0])
            across = mk_geom.normalize(np.cross(on, down))
            a0 = oc + on * (FUR_R[0] * 0.6) + across * dx * 0.4
            a1 = a0 + down * drop + across * dx * 0.5 + on * 0.25
            path = np.linspace(a0, a1, 12)
            path = mk_fit.push_out(path, skin, 0.4, iters=2)
            cv, ct, cuv = S.ribbon(path, np.repeat(on[None], len(path), 0), 0.2, 0.11, 6)
            parts.append(_rigid("pomcord%d%s" % (k, tag), STEM + "Satin", cv, ct, cuv, "satin_stocking", "satin",
                                w0, D0, un))
            for q in S.pompom("pompom%d%s" % (k, tag), STEM + "Fur", path[-1] + down * (POM_R * 0.8), POM_R,
                              island="fur_pompom"):
                q.w = np.repeat(w0[None], len(q.v), 0)
                q.D = np.repeat(D0[None], len(q.v), 0)
                q.bones, q.sliders = list(un.bones), list(un.sliders)
                q.shape = STEM + ("FurShell" if q.mat == "furshell" else "Fur")
                parts.append(q)
        # the sole under the whole foot and the gold stiletto under the heel seat
        footv = v2[v2[:, 2] < SEAM[1]]
        y0, y1 = footv[:, 1].min(), footv[:, 1].max()
        front = footv[footv[:, 1] > y0 + 0.55 * (y1 - y0)]
        ground = front[:, 2].min() - SOLE_T
        lowest.append(ground)
        sole, seat = sole_parts(v2, t2, W2, D2, ground, tag, un)
        parts += sole
        parts += heel_parts(seat, ground, W2, D2, v2, t2, tag, un)
        log("stockings %d: sole %d stations, %.2f..%.2f long; heel %.2f high" % (
            side, len(seat["y"]), seat["y"][0], seat["y"][-1], seat["heel_height"]))
    hh = round(max(0.0, -min(lowest)), 2)
    log("stockings: ground plane %.2f -> high-heels offset %.2f" % (min(lowest), hh))
    for p in parts:
        if p.mat in ("gold", "bellinside"):
            p.shape = STEM + "Gold"
        elif p.mat == "satin":
            p.shape = STEM + "Satin"
        elif p.mat == "fur":
            p.shape = STEM + "Fur"
        elif p.mat == "furshell":
            p.shape = STEM + "FurShell"
        elif p.name.endswith("_in"):
            p.shape = STEM + "Lining"
        elif p.mat == "sole":
            p.shape = STEM + "Sole"
        else:
            p.shape = STEM
    return {"parts": parts, "bones": un.bones, "ref_body": feet,
            "extras": {STEM: [("SDTA", '[{"name":"NPC","pos":[0,0,%.2f]}]' % hh)]}, "hh": hh}


def _rigid(name, shape, v, t, uv, island, mat, w0, D0, un):
    p = Part(name, shape, v, t, uv, island, mat, np.repeat(np.asarray(w0)[None], len(v), 0),
             np.repeat(np.asarray(D0)[None], len(v), 0))
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    return p


def _loft(rings):
    """A closed tube over a sequence of closed loops of the same size (rings x n x 3) with fan caps at both ends,
    wound outward."""
    R, n = rings.shape[:2]
    v = rings.reshape(-1, 3)
    t = []
    for i in range(R - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            t += [[a, b, b + n], [a, b + n, a + n]]
    c0, c1 = len(v), len(v) + 1
    v = np.vstack([v, rings[0].mean(0), rings[-1].mean(0)])
    t += [[c0, (j + 1) % n, j] for j in range(n)]
    base = (R - 1) * n
    t += [[c1, base + j, base + (j + 1) % n] for j in range(n)]
    t = np.array(t)
    c = v.mean(0)
    a, b, d = v[t[:, 0]] - c, v[t[:, 1]] - c, v[t[:, 2]] - c
    if (a * np.cross(b, d)).sum() < 0:
        t = t[:, ::-1].copy()
    return v, t


LAST_H = 2.4            # the foot's underside within this of the sole's level is brought down onto it (the arch)


def _smooth1d(x, iters):
    x = np.array(x, dtype=np.float64)
    for _ in range(iters):
        x[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return x


def foot_stations(v, t, band, y_from=0.05, n=72, tree=None):
    """Along the foot (y): the underside's level (its lowest point) and the span of x where the underside lies within
    `band` of it, next to the lowest point, from rays cast up through the stocking on a regular row of x (the
    stocking's own vertices are too sparse across the foot: strips without an underside vertex broke the span).
    Rows (y, x0, x1, level); stations from y_from past the heel's back to the toe's tip."""
    tree = tree or mk_blend.bvh(v, t)
    fv = v[v[:, 2] < SEAM[1]]
    ylo, yhi = fv[:, 1].min(), fv[:, 1].max()
    out = []
    for y in np.linspace(ylo + y_from, yhi - 0.05, n):
        s = fv[np.abs(fv[:, 1] - y) < 0.3]
        if len(s) < 3:
            continue
        xs = np.linspace(s[:, 0].min(), s[:, 0].max(), 48)
        z0 = s[:, 2].min() - 2.0
        o = np.stack([xs, np.full(len(xs), y), np.full(len(xs), z0)], 1)
        _, _, _, d = mk_blend.raycast(tree, o, np.tile([0, 0, 1.0], (len(xs), 1)), 30.0)
        z = np.where(np.isfinite(d), z0 + d, np.nan)
        if not np.isfinite(z).any():
            continue
        k0 = int(np.nanargmin(z))
        ok = np.isfinite(z) & (z < z[k0] + band)
        lo, hi = k0, k0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < len(xs) - 1 and ok[hi + 1]:
            hi += 1
        out.append((y, xs[lo], xs[hi], z[k0]))
    return np.array(out)


def last_shape(v, t):
    """The shoe's last under the velvet: the foot's underside brought down level across the foot onto its lowest line
    (the arch and the rounded sides of the sole filled in: a sock boot's velvet is stretched over a shoe, not over the
    bare foot), fading out toward the sides and up the foot. Points only move down, away from the skin above them.
    (Levelling the rings themselves did not reach the heel and the arch, where the rings still run round the upright
    leg, and the foot's own frames there are turned about the foot.)"""
    wv, wt, first, inv = mk_fit.welded(v, t)
    st = foot_stations(wv, wt, LAST_H)
    ys = st[:, 0]
    xl, xr, zb = _smooth1d(st[:, 1], 8), _smooth1d(st[:, 2], 8), _smooth1d(st[:, 3], 4)
    n = mk_geom.vertex_normals(wv, wt)
    h = wv[:, 2] - np.interp(wv[:, 1], ys, zb)
    inside = np.minimum(wv[:, 0] - np.interp(wv[:, 1], ys, xl), np.interp(wv[:, 1], ys, xr) - wv[:, 0])

    def ss(a, b, x):
        k = np.clip((x - a) / (b - a), 0, 1)
        return k * k * (3 - 2 * k)
    foot = (wv[:, 2] < SEAM[0]) & (wv[:, 1] > ys[0]) & (wv[:, 1] < ys[-1])
    w = ss(0.0, 0.7, inside) * ss(-0.1, -0.5, n[:, 2]) * ss(LAST_H, 0.6 * LAST_H, h) * foot
    dz = w * np.maximum(h, 0.0)
    pairs = mk_geom.neighbor_pairs(wt, len(wv))
    for _ in range(10):         # spread a little over the surface (no crease where it fades), never less than asked
        dz = np.maximum(dz, mk_geom.smooth(dz[:, None], pairs, 1, 0.5)[:, 0] * foot)
    wv = wv.copy()
    wv[:, 2] -= dz
    return wv[inv], float(dz.max())


def sole_parts(v, t, Wv, Dv, ground, tag, un):
    """The sole: a thin dark slab under the whole foot, from the toe box's tip over the arch to the heel seat, lofted
    station by station along the foot (y). At each station the stocking's (levelled) underside gives the sole's width;
    its top follows the underside a little inside the velvet (no gap shows), its bottom lies flat on the ground under
    the ball and the toes and SHANK_T under the rest; it stands SOLE_EDGE out round the foot (the toe included) with a
    slight bevel underneath. Weights and slider data: the stocking's over each point, so it bends with the toes.
    Returns the part and the stations (the heel seat for the stiletto)."""
    tree = mk_blend.bvh(v, t)
    # from where the heel's underside levels out (behind it the heel rounds up: the sole's end stood up there as a fin)
    st = foot_stations(v, t, SOLE_BAND, y_from=0.35, n=SOLE_STATIONS, tree=tree)
    st = np.array(st)
    ys = st[:, 0]
    mid = _smooth1d(0.5 * (st[:, 1] + st[:, 2]), 12)
    half = np.maximum(_smooth1d(0.5 * (st[:, 2] - st[:, 1]), 12) - 0.05, 0.14)
    # the heel seat's back rounded in plan (its square end stood up behind the stiletto as a notch)
    back = np.clip((ys - ys[0]) / 0.7, 0, 1)
    half = np.maximum(half * np.sqrt(1.0 - (1.0 - back) ** 2) ** 0.5, 0.14)
    zb = _smooth1d(st[:, 3], 3)
    flat = np.clip((0.55 - (zb - (ground + SOLE_T))) / 0.35, 0, 1)
    flat = flat * flat * (3 - 2 * flat)
    m = SOLE_ACROSS
    loops, refs, bottoms = [], [], []
    for i, y in enumerate(ys):
        xs = mid[i] + half[i] * np.linspace(-1, 1, m)
        o = np.stack([xs, np.full(m, y), np.full(m, zb[i] - 2.0)], 1)
        _, _, _, d = mk_blend.raycast(tree, o, np.tile([0, 0, 1.0], (m, 1)), 6.0)
        top = np.where(np.isfinite(d), zb[i] - 2.0 + d, np.nan)
        ok = np.isfinite(top)
        top = np.interp(np.arange(m), np.nonzero(ok)[0], top[ok]) if ok.any() else np.full(m, zb[i])
        top = top + 0.05                 # inside the velvet (no velvet showing through the sole)
        # an even thickness under the foot, level on the ground under the ball and the toes
        bot = np.maximum(top - (SOLE_T * flat[i] + SHANK_T * (1 - flat[i])), ground)
        bottoms.append(float(bot[m // 2]))
        ye = y + SOLE_EDGE if i == len(ys) - 1 else y
        e = SOLE_EDGE
        tl = [mid[i] - half[i] - e, ye, top[0] + 0.02]
        tr = [mid[i] + half[i] + e, ye, top[-1] + 0.02]
        bl = [mid[i] - half[i] - 0.45 * e, ye, bot[0] + 0.03]
        br = [mid[i] + half[i] + 0.45 * e, ye, bot[-1] + 0.03]
        loop = [tl] + [[x, ye, z] for x, z in zip(xs, top)] + [tr, br] + \
               [[x, ye, z] for x, z in zip(xs[::-1], bot[::-1])] + [bl]
        loops.append(loop)
        ref = [[xs[0], y, top[0]]] + [[x, y, z] for x, z in zip(xs, top)] + [[xs[-1], y, top[-1]]] * 2 + \
              [[x, y, z] for x, z in zip(xs[::-1], top[::-1])] + [[xs[0], y, top[0]]]
        refs.append(ref)
    rings = np.array(loops, dtype=np.float64)
    sv, stt = _loft(rings)
    ref = np.vstack([np.array(refs, dtype=np.float64).reshape(-1, 3), rings[0].mean(0), rings[-1].mean(0)])
    loc, _, face, _ = mk_blend.nearest(tree, ref)
    tri = t[face]
    bc = mk_blend.barycentric(loc, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    w = np.einsum("nk,nkb->nb", bc, Wv[tri])
    D = np.einsum("nk,nksd->nsd", bc, Dv[tri])
    p = Part("sole" + tag, STEM + "Sole", sv, stt, sv[:, :2] * 0.2, "patch:sole", "sole", w / np.maximum(
        w.sum(1, keepdims=True), 1e-9), D)
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    p.underside = float(sv[:, 2].min())
    seat = {"y": ys, "xl": mid - half, "xr": mid + half, "zb": zb, "bottom": np.array(bottoms)}
    return [p], seat


def heel_parts(seat, ground, Wv, Dv, v, t, tag, un):
    """The gold stiletto: under the heel seat, its top as wide as the seat (HEEL_TOP) and following the sole's
    underside, its back just in from the sole's end, tapering fast to a slim tip (HEEL_TIP) under the seat's middle
    with a concave front (the breast), and a dark top-lift on the ground. Rigid on the heel (the foot bone)."""
    ys, xl, xr = seat["y"], seat["xl"], seat["xr"]
    rear = ys < ys[0] + 2.6
    xc = float(np.mean(0.5 * (xl[rear] + xr[rear])))
    ax0 = min(HEEL_TOP[0], 0.40 * float(np.max(xr[rear] - xl[rear])))
    ay0 = HEEL_TOP[1]
    yback0 = ys[0] + 0.05            # its back just in from the sole's end
    yc0 = yback0 + ay0
    yct = yc0 + 0.08
    seg, n_r = 28, 24
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ex = 2.0 / 2.6
    sa = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** ex
    ca = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** ex

    def section(k):
        ax = HEEL_TIP[0] + (ax0 - HEEL_TIP[0]) * (1 - k) ** 2.2
        yb = yback0 + ((yct - HEEL_TIP[1]) - yback0) * k ** 0.8
        yf = (yct + HEEL_TIP[1]) + ((yc0 + ay0) - (yct + HEEL_TIP[1])) * (1 - k) ** 2.6
        return np.stack([xc + ax * sa, 0.5 * (yb + yf) + 0.5 * (yf - yb) * ca], 1)

    # its top a little into the sole, on the sole's underside along the foot (level across, as the underside is)
    xy0 = section(0.0)
    ztop = np.interp(xy0[:, 1], ys, seat["bottom"]) + 0.04
    zlift = ground + TOPLIFT
    rings = [np.c_[section(i / (n_r - 1)), ztop * (1 - i / (n_r - 1)) + zlift * (i / (n_r - 1))] for i in range(n_r)]
    hv_, ht = _loft(np.array(rings))
    tip = section(1.0)
    c = tip.mean(0)
    lift = np.array([np.c_[c + (tip - c) * 1.07, np.full(seg, zlift + 0.02)],
                     np.c_[c + (tip - c) * 1.07, np.full(seg, ground + 0.03)],
                     np.c_[c + (tip - c) * 1.0, np.full(seg, ground)]])
    lv, lt = _loft(lift)
    # rigid on the heel: the stocking's weights over the seat's middle
    tree = mk_blend.bvh(v, t)
    loc, _, face, _ = mk_blend.nearest(tree, np.array([[xc, yc0, float(ztop.mean()) + 0.3]]))
    tri = t[face]
    bc = mk_blend.barycentric(loc, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    w0 = np.einsum("nk,nkb->nb", bc, Wv[tri])[0]
    D0 = np.einsum("nk,nksd->nsd", bc, Dv[tri])[0]
    seat["heel_height"] = float(ztop.mean() - ground)
    return [_rigid("heel" + tag, STEM + "Gold", hv_, ht, hv_[:, 1:] * 0.3, "patch:gold", "gold", w0, D0, un),
            _rigid("heeltip" + tag, STEM + "Sole", lv, lt, lv[:, :2] * 0.3, "patch:sole", "sole", w0, D0, un)]
