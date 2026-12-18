"""Saturalia Belle Stockings (slot 37): thigh-high crimson velvet stockings with a white faux-fur cuff at mid-thigh and
two white pompoms hanging from it on emerald cords, worn with white patent-leather ballet flats with a small emerald
satin bow on the vamp and thin red soles.

The stocking is the skin's own surface moved out a little: the body's legs from mid-thigh to the ankle and UBE's feet
in their own (flat) pose, welded at the ankle seam, ending in a rounded toe box past the toes. The feet are not part
of the item (the velvet covers them).

The flat is its own surface over the stocking's foot: the stocking pushed out by SHOE_OFF and smoothed hard (stiff
leather does not follow the toes and tendons under the velvet, and the gloss would show every one of them), given a
last's shape (a dome over the toes from the big toe down to the little toes, the forefoot's dents filled, a flat
bottom), then cut along a ballet flat's topline: a low heel counter at the back, lower along the sides, a rounded U
over the base of the toes. Inside it the stocking is cut away a little under the topline. It takes the skin's
weights, as the stocking in it. Under it, a thin red sole of its own, level on the ground with a little toe spring.
No heel, so no high-heel offset.
(Before, round 4 in game: pumps on stilettos, on the feet in the high-heel pose ("HiHeelz_CBBE" at 0.75): the foot bent
down at the ball, and the leather rose in a lump over the top of the foot in front of the throat. Round 2: a velvet
sock boot on a gold stiletto read as the stocking going on into the foot; round 1: a sole under the forefoot only and a
thin gold spike, as a sock with a pin in it.)"""
import os
import pickle

import numpy as np

import mk_blend
import mk_fit
import mk_geom
import piece_wrap as W
import sb_shapes as S
from mk_parts import Part, solid_parts
from piece_briefs import unwrap_method

STEM = "Stockings"
OFF = 0.13              # the velvet off the skin
THICK = 0.07
SEAM = (10.6, 11.4)     # UBE: feet mesh below, body mesh above
HH_SLIDERS = "HiHeelz"  # the feet slider set's high-heel poses: not offered (the flats are built on the bare foot)
TOP = (51.6, 50.4)      # the cuff's height on the outer and on the inner side of the thigh
FUR_R = (0.58, 0.68)
SOLE_T = 0.12           # the flat sole's thickness (1.7 mm), level on the ground from the heel to the ball
SOLE_TOP = -0.01        # the sole's top under the flat's floor (the leather's round bottom edge sits on it)
SOLE_LIP = 0.03         # how far the sole's bottom edge stands out round it (a thin red line under the shoe)
SOLE_BAND = 0.32        # the foot's underside: the stocking within this of its lowest point at each station
SOLE_STATIONS = 64
FLOOR_GAP = 0.08        # the shoe's bottom this far under the foot's lowest skin (the heel pad and the ball)
FLOOR_EDGE = 0.1        # the round edge where the bottom meets the walls
TOE_SPRING = (0.84, 0.2)  # from this place along the foot (s) the bottom rises toward the toe's tip, by up to this
POM_R = 0.72
SHOE_OFF = 0.1          # the shoe's leather off the stocking (its inner face SHOE_THICK in from there)
SHOE_THICK = 0.05
DEEP_OFF = 0.15         # the leather off the bare skin well under the topline, where no stocking is left inside
SHELL_ROUNDS = 12       # smoothing rounds of the leather (each pushed back out, off the skin and the stocking)
SHELL_VOXEL = (0.08, 0.09, 0.075, 0.1)  # the leather's volume remeshed at this size, then into ~SHELL_FACES quads
SHELL_FACES = 4200
TOE_FILL = (0.76, 0.86)  # the toe box: its top a dome over the toes from here (s) on (toe_last)
FOREFOOT_FILL = 0.55    # from here (s) on, the walls' dents filled out (fill_concave)
# the flat's topline: its height over the shoe's underside by the place along the foot (s: 0 at the heel's back, 1 at
# the toe's tip), a low heel counter at the back, lowest along the sides over the arch; from the sides' end it climbs
# (a parabola in s) to cross the top of the foot at THROAT, a rounded U over the base of the toes
TOPLINE = [(0.0, 2.35), (0.08, 2.25), (0.2, 1.85), (0.32, 1.52), (0.42, 1.42), (0.5, 1.48)]
THROAT = 0.7
OVERLAP = 0.45          # the stocking goes on this far (in height) under the topline inside the shoe
BOW = {"width": 2.2, "ribbon_w": 0.42, "thick": 0.05, "tails": 0.75, "droop": 0.12}  # the satin bow on the vamp
BOW_IN = 0.6            # its knot this far in front of the throat's edge, on the leather


class Union:
    """Weights and slider data in the union of the body's and the feet's bones and sliders (piece_sandals.Union,
    without the feet's high-heels slider)."""

    def __init__(self, proxy, feet):
        self.bones = list(proxy.bones) + [b for b in feet.bones if b not in proxy.bones]
        fs = [s for s in feet.slider_names if s not in proxy.slider_names and not s.startswith(HH_SLIDERS)]
        self.sliders = list(proxy.slider_names) + fs
        self.pb = [self.bones.index(b) for b in proxy.bones]
        self.fb = [self.bones.index(b) for b in feet.bones]
        self.ps = [self.sliders.index(s) for s in proxy.slider_names]
        self.fs_src = [k for k, s in enumerate(feet.slider_names) if s in self.sliders]
        self.fs = [self.sliders.index(feet.slider_names[k]) for k in self.fs_src]


def load_feet(work):
    fref = pickle.load(open(os.path.join(work, os.environ.get("MK_REF", "ref"), "feet.pkl"), "rb"))
    feet = mk_fit.Body(fref, shape_names=("Feet",))
    return feet, feet.v.copy()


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
    """One stocking's skin surface (leg + foot, welded at the seam), with the source of every vertex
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
TOE_LEN = 0.8           # the toe box reaches this far past the toes (1 cm)
TOE_RINGS = 11
TOE_W = (3.0, 0.42)     # its width and height toward the tip: (1 - t^a)^b of the ball's (t: 0 at the ball, 1 at the
TOE_H = (1.6, 0.8)      # tip); a round toe, wide until close to its end


def axis_points(sv):
    """The stocking's axis through the skin: slab centroids down the leg (cuff to ankle), then slice centroids
    along the foot (heel to toes), as a smooth polyline resampled every AXIS_STEP."""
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
    W = np.maximum(O[0, 2] * (1 - t_ ** TOE_W[0]) ** TOE_W[1], O[:, 2])
    H = np.maximum(O[0, 3] * (1 - t_ ** TOE_H[0]) ** TOE_H[1], O[:, 3])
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
        # the flat over the foot, then the stocking cut away inside it (OVERLAP under the topline)
        wv_, wt_, _, _ = mk_fit.welded(v2, t2)
        fr = foot_frame(wv_, wt_)
        floor_z = float(sv[:, 2].min()) - FLOOR_GAP
        pv, pt = shoe_surface(v2, t2, fr, skin, floor_z)
        v2, t2, a2 = mk_geom.iso_cut(v2, t2, OVERLAP - topline_field(v2, fr), a2)
        v2, t2, a2 = largest_piece(v2, t2, a2)
        log("stockings %d: flat %d verts, %d tris (instep %.2f high at the throat, bottom at %.2f); stocking %d verts "
            "inside it cut away" % (side, len(pv), len(pt), fr["top_h"], floor_z,
                                    len(wv_) - len(mk_fit.welded(v2, t2)[0])))
        # weights and slider data: barycentric from the skin under every vertex
        W2, D2 = skin_attrs(v2, t2, skin, sv, st, Wt, Dt)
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
        # the flat: the skin's weights and slider data under it, as the stocking's (with no heel there is nothing rigid
        # under it: it bends with the foot as the stocking in it does); one texture island per shoe
        Wp, Dp = skin_attrs(pv, pt, skin, sv, st, Wt, Dt)
        Wp, _ = mk_fit.limit_influences(Wp, pt)
        pw_, pt_w, _, pinv = mk_fit.welded(pv, pt)
        nrmp = mk_geom.vertex_normals(pw_, pt_w)[pinv]
        sp = solid_parts("flat" + tag, STEM + "Shoe", pv, pt, mk_blend.unwrap(pv, pt, method=unwrap_method()), Wp, Dp,
                         SHOE_THICK,
                         ("flat" + tag, "patch:lining", "patch:patent"), ("patent", "lining", "patent"),
                         rim_segments=2, normals=nrmp)
        for q in sp:
            q.bones = list(un.bones)
            q.sliders = list(un.sliders)
        parts += sp
        parts += vamp_bow(pv, pt, Wp, Dp, fr, tag, un)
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
        # the thin red sole under the flat
        pwv, pwt, pfirst, _ = mk_fit.welded(pv, pt)
        sole, seat = sole_parts(pwv, pwt, Wp[pfirst], Dp[pfirst], fr, floor_z, tag, un)
        parts += sole
        lowest.append(seat["bottom"])
        log("stockings %d: sole %.2f..%.2f long, its bottom at %.2f (the foot's lowest skin %.2f)" % (
            side, seat["y"][0], seat["y"][-1], seat["bottom"], float(sv[:, 2].min())))
    log("stockings: the soles' bottom at %.2f (flats: no high-heels offset)" % min(lowest))
    for p in parts:
        if p.mat == "patent":
            p.shape = STEM + "Shoe"
        elif p.mat == "sole":
            p.shape = STEM + "Sole"
        elif p.mat == "satin":
            p.shape = STEM + "Satin"
        elif p.mat == "fur":
            p.shape = STEM + "Fur"
        elif p.mat == "furshell":
            p.shape = STEM + "FurShell"
        elif p.name.endswith("_in"):
            p.shape = STEM + "Lining"
        else:
            p.shape = STEM
    return {"parts": parts, "bones": un.bones, "ref_body": feet}


def skin_attrs(v, t, skin, sv, st, Wt, Dt):
    """Bone weights and slider data of a surface over the leg: barycentric from the skin under every vertex, the
    weights smoothed a little over the surface."""
    loc, _, face, _ = mk_blend.nearest(skin.tree, v)
    tri = st[face]
    bc = mk_blend.barycentric(loc, sv[tri[:, 0]], sv[tri[:, 1]], sv[tri[:, 2]])
    W = np.einsum("nk,nkb->nb", bc, Wt[tri])
    D = np.einsum("nk,nksd->nsd", bc, Dt[tri])
    W = mk_geom.smooth(W, mk_geom.neighbor_pairs(t, len(v)), 2, 0.5)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9), D


def largest_piece(v, t, attrs):
    e = mk_geom.unique_edges(t)
    lab = mk_geom.components(len(v), e[:, 0], e[:, 1])
    big = np.bincount(lab[t[:, 0]]).argmax()
    v, t, attrs, _ = mk_geom.compact(v, t[lab[t[:, 0]] == big], attrs)
    return v, t, attrs


def foot_frame(v, t):
    """The foot's length (y, from the heel's back to the toe's tip), the shoe's underside level along it (the levelled
    stocking's lowest line) and the instep's height over it at THROAT."""
    st = foot_stations(v, t, SOLE_BAND, y_from=0.05, n=SOLE_STATIONS)
    fv = v[v[:, 2] < SEAM[1]]
    fr = {"y0": float(fv[:, 1].min()), "y1": float(fv[:, 1].max()), "ys": st[:, 0], "zb": _smooth1d(st[:, 3], 4)}
    s, h = foot_coords(v, fr)
    near = (np.abs(s - THROAT) < 0.015) & (v[:, 2] < SEAM[1])
    fr["top_h"] = float(h[near].max())
    return fr


def foot_coords(v, fr):
    """Place along the foot (0 at the heel's back, 1 at the toe's tip) and height over the shoe's underside."""
    s = np.clip((v[:, 1] - fr["y0"]) / (fr["y1"] - fr["y0"]), 0.0, 1.0)
    return s, v[:, 2] - np.interp(v[:, 1], fr["ys"], fr["zb"])


def topline_field(v, fr):
    """>= 0 inside the flat: under TOPLINE along the heel and the sides; from the sides' end the line climbs to the top
    of the foot at THROAT (fr["top_h"], the instep's height there) and on, so the whole forefoot ahead is inside."""
    s, h = foot_coords(v, fr)
    a, b = np.array(TOPLINE).T
    line = np.interp(s, a, b)
    k = np.clip((s - a[-1]) / (THROAT - a[-1]), 0, None)
    rise = np.where(k < 1, k * k * (3 - 2 * k), 1 + (k - 1) ** 2)      # level where it starts and at the throat
    return line + (fr["top_h"] - b[-1]) * rise - h


def toe_last(p, fr, step=0.15, slab=0.16, power=2.2):
    """The toe box as a last has it: across the foot, its top a dome from the widest line of each section (its
    equator) up, as high as the big toe on the inner side and as the little toes on the outer, sloping evenly between:
    z = z_eq + (z_top(u) - z_eq) (1 - |u|^power)^(1/power), u the place across the section (-1 outer .. 1 inner),
    z_top(u) the line through the two halves' highest points. Stations along y, their centre, half width, equator and
    tops smoothed along the foot. Points only move up, from TOE_FILL[0] (the throat) on, fully by TOE_FILL[1].
    (Smoothed and pushed off the skin round after round, the leather took the toes' shape: the big toe's ridge with
    the toes falling away beside it, a crease down the glossy toe box. A dome as high as the big toe right across made
    a round bulb of a toe box, high over the little toes.)"""
    s, _ = foot_coords(p, fr)
    k = _smoothstep((s - TOE_FILL[0]) / (TOE_FILL[1] - TOE_FILL[0]))
    sel = np.nonzero(k > 0)[0]
    if len(sel) < 20:
        return p
    inner = -np.sign(p[sel, 0].mean())            # toward the body's middle
    ys = np.arange(p[sel, 1].min() + 0.5 * step, p[sel, 1].max(), step)
    rows = []
    for y in ys:
        q = p[sel[np.abs(p[sel, 1] - y) < slab]]
        if len(q) < 8:
            continue
        x0, x1 = q[:, 0].min(), q[:, 0].max()
        xm = 0.5 * (x0 + x1)
        side = q[(q[:, 0] < x0 + 0.15) | (q[:, 0] > x1 - 0.15)]
        ins = (q[:, 0] - xm) * inner > 0
        if ins.all() or not ins.any():
            continue
        rows.append((y, xm, 0.5 * (x1 - x0), side[:, 2].mean(), q[ins, 2].max(), q[~ins, 2].max()))
    if len(rows) < 3:
        return p
    st = np.array(rows)
    for c in range(1, 6):
        st[:, c] = _smooth1d(st[:, c], 3)
    yv = p[sel, 1]
    xc, a, zeq, zin, zout = (np.interp(yv, st[:, 0], st[:, c]) for c in range(1, 6))
    us = np.clip((p[sel, 0] - xc) * inner / np.maximum(a, 1e-3), -1, 1)
    u = np.abs(us)
    ztop = 0.5 * (zin + zout) + 0.5 * us * (zin - zout)
    dome = zeq + np.clip(ztop - zeq, 0, None) * (1 - u ** power) ** (1 / power)
    lift = np.clip(dome - p[sel, 2], 0, None) * (p[sel, 2] > zeq)
    out = p.copy()
    out[sel, 2] += k[sel] * lift
    return out


def floor_at(p, fr, floor_z):
    """The flat's bottom under every point: level at floor_z from the heel to the ball, rising by TOE_SPRING toward
    the toe's tip."""
    s, _ = foot_coords(p, fr)
    return floor_z + TOE_SPRING[1] * _smoothstep((s - TOE_SPRING[0]) / (1.0 - TOE_SPRING[0])) ** 1.5


def flat_last(p, t, fr, floor_z):
    """The flat's bottom as its last has it (floor_at): what faces down a little above it (under the toes) comes down
    onto it, and every point below it goes up onto it through a soft maximum (FLOOR_EDGE wide), so the walls turn
    into the bottom over a small round edge; the rest stays. (Pushed off the skin round after round, the bottom was the
    bare foot's underside OFF + SHOE_OFF down, round under the heel, the ball and the toes: the sole cut from it by
    its slope had a wavy edge.)"""
    floor = floor_at(p, fr, floor_z)
    n = mk_geom.vertex_normals(p, t)
    s, _ = foot_coords(p, fr)
    x = p[:, 2] - floor
    # under the arch (the waist) the bottom's sides come down too, so the sole is as wide there as the shoe (else it
    # narrowed under a leather bottom curving up its sides); round the heel only what faces down (pulled down from
    # further up, the heel's round bottom creased)
    waist = _smoothstep((s - 0.18) / 0.1) * _smoothstep((0.72 - s) / 0.1)
    reach = 0.25 + 0.65 * waist
    down = _smoothstep((-n[:, 2] - (0.8 - 0.45 * waist)) / 0.2) * _smoothstep((reach - x) / (0.5 * reach))
    x = x - np.clip(x, 0, None) * down
    out = p.copy()
    out[:, 2] = floor + 0.5 * (x + np.sqrt(x * x + FLOOR_EDGE ** 2))
    return out


def _deep(p, fr):
    """1 well under the topline (where the stocking inside is cut away), 0 near it."""
    return _smoothstep((topline_field(p, fr) - (OVERLAP + 0.6)) / 0.6)


def _clear(p, t, fr, skin, stock, floor_z):
    """The leather off the skin by OFF + SHOE_OFF and, near the topline, off the stocking by SHOE_OFF (as in the
    smoothing rounds); its bottom only half FLOOR_GAP off the skin (the sole is under it) and never under its floor.
    (Not flat_last again: its soft edge lifts the bottom a little more each time, off the sole.)"""
    n = mk_geom.vertex_normals(p, t)
    k = _smoothstep((-n[:, 2] - 0.3) / 0.4)                  # 0 up the walls, 1 on the bottom
    deep = _deep(p, fr)
    wall = (OFF + SHOE_OFF) * (1 - deep) + DEEP_OFF * deep
    p = mk_fit.push_out(p, skin, wall * (1 - k) + 0.5 * FLOOR_GAP * k, iters=2)
    near = topline_field(p, fr) < OVERLAP + 0.6
    p[near] = mk_fit.push_out(p[near], stock, SHOE_OFF, iters=2)
    p[:, 2] = np.maximum(p[:, 2], floor_at(p, fr, floor_z) + 0.01)
    return p


def shoe_surface(v2, t2, fr, skin, floor_z):
    """The flat's leather over one foot, a surface of its own: the stocking's foot (welded), closed over the ankle above
    the topline and pushed SHOE_OFF out, voxel-remeshed (the stocking's toe closes in a fan of slivers) and remeshed
    into even quads (QuadriFlow, seeded). Then smoothed in rounds, each pushed back out to OFF + SHOE_OFF off the skin
    and, where the stocking stays inside the shoe (OVERLAP under the topline, with a margin), to SHOE_OFF off the
    stocking (deeper in, the stocking is cut away and does not hold the leather). Then a last's shape: a symmetric dome
    over the toes (toe_last; the leather takes the toes' valleys otherwise) and a flat bottom FLOOR_GAP under the foot
    (flat_last). Cut along the topline, its edge smoothed. The shoe left is one piece with one edge (a disc for the
    unwrap). Returns its vertices and triangles."""
    wv, wt, _, _ = mk_fit.welded(v2, t2)
    stock = mk_fit.layer_body(wv, wt, np.zeros((len(wv), 1, 3), np.float32))
    zcap = float(wv[topline_field(wv, fr) > -0.6, 2].max()) + 0.8
    cv, ct, _ = mk_geom.iso_cut(wv, wt, zcap - wv[:, 2])
    cv, ct, _ = largest_piece(cv, ct, {})
    cv = cv + mk_geom.vertex_normals(cv, ct) * SHOE_OFF
    fans = []
    for lp in mk_geom.boundary_loops(ct):
        lp = np.asarray(lp)
        c = len(cv)
        cv = np.vstack([cv, cv[lp].mean(0)[None]])
        fans.append(np.stack([lp, np.roll(lp, -1), np.full(len(lp), c)], 1))
    ct = np.vstack([ct] + fans)
    # (QuadriFlow turns some inputs down; a slightly different voxel size gives it another surface to work on)
    for k, voxel in enumerate(SHELL_VOXEL):
        vv, vt = mk_blend.voxel_union([(cv, ct)], voxel=voxel)
        vv, vt, _ = largest_piece(vv, vt, {})          # (a fold's crossing can leave a small closed pocket inside)
        p, pt, done = mk_blend.quad_remesh(vv, vt, SHELL_FACES, fallback=k == len(SHELL_VOXEL) - 1)
        if done:
            break
    pairs = mk_geom.neighbor_pairs(pt, len(p))
    for _ in range(SHELL_ROUNDS):
        near = topline_field(p, fr) < OVERLAP + 0.6
        p = mk_geom.taubin(p, pairs, iters=8)
        p = mk_fit.push_out(p, skin, OFF + SHOE_OFF, iters=2)
        p[near] = mk_fit.push_out(p[near], stock, SHOE_OFF, iters=2)
    p = toe_last(p, fr)
    # the forefoot's walls: the dents between the joints of the toes and the ball filled out, never in (the leather took
    # the big toe's joint and the ball's lumps along the inner side)
    s_, _ = foot_coords(p, fr)
    k_ff = _smoothstep((s_ - FOREFOOT_FILL) / 0.12)
    p = mk_fit.fill_concave(p, pt, k_ff, iters=150, lam=0.5)
    # and relaxed where no stocking is left inside (well under the topline): pushed back out to DEEP_OFF only, the
    # smoothed leather clears the lumps instead of being pushed out over each of them
    w = (_deep(p, fr) * k_ff)[:, None]
    for _ in range(3):
        q = mk_geom.smooth(p, pairs, 12, 0.5)
        p = mk_fit.push_out(p + w * (q - p), skin, DEEP_OFF, iters=2)
    p = flat_last(p, pt, fr, floor_z)
    p = mk_geom.taubin(p, pairs, iters=3)
    # the walls just over the floor relaxed a little more (the bottom brought down under the ball left them lumpy)
    p = mk_geom.taubin(p, pairs, iters=6, fixed=p[:, 2] > floor_at(p, fr, floor_z) + 0.7)
    p = _clear(p, pt, fr, skin, stock, floor_z)
    v3, t3, _ = mk_geom.iso_cut(p, pt, topline_field(p, fr))
    v3, t3, _ = largest_piece(v3, t3, {})
    v3 = S.smooth_boundary_welded(v3, t3, iters=6, lam=0.4)
    v3 = _clear(v3, t3, fr, skin, stock, floor_z)
    return v3, t3


def vamp_bow(v, t, W, D, fr, tag, un):
    """A small emerald satin bow on the vamp (as the bodice's and the briefs' bows), its knot BOW_IN in front of the
    throat's middle (the topline's most forward point), bent over the leather's curve: every point lifted by the
    leather's height under it from the plane the bow is made in. Rigid with the leather under its knot (one point's
    weights and slider data)."""
    wv, wt, first, _ = mk_fit.welded(v, t)
    P = wv[np.asarray(max(mk_geom.boundary_loops(wt), key=len))]
    s, _ = foot_coords(P, fr)
    throat = P[int(np.argmax(s))]
    tree = mk_blend.bvh(wv, wt)
    loc, nn, face, _ = mk_blend.nearest(tree, (throat + np.array([0.0, BOW_IN, 0.0]))[None])
    c0 = loc[0]
    n0 = mk_geom.normalize(nn[0] * np.sign(nn[0][2] + 1e-9))
    up = throat - c0
    _, ub, sb = S._basis(n0, up)
    tri = wt[face[0]]
    bc = mk_blend.barycentric(c0[None], wv[tri[0]][None], wv[tri[1]][None], wv[tri[2]][None])[0]
    w0 = bc @ W[first][tri]
    D0 = np.einsum("k,ksd->sd", bc, D[first][tri])
    out = []
    for name, bv, bt, buv in S.bow(c0 + n0 * 0.05, n0, up, **BOW):
        rel = bv - c0
        o = c0 + np.outer(rel @ sb, sb) + np.outer(rel @ ub, ub) + n0 * 3.0
        _, _, _, d = mk_blend.raycast(tree, o, np.repeat(-n0[None], len(o), 0), 6.0)
        h = np.where(np.isfinite(d), 3.0 - d, 0.0)
        h = np.where(np.abs(h) < 0.6, h, 0.0)          # (a ray through the opening finds the inside: not the vamp)
        out.append(_rigid("flatbow_%s%s" % (name, tag), STEM + "Satin", bv + np.outer(h, n0), bt, buv, "satin_flat",
                          "satin", w0, D0, un))
    return out


def _rigid(name, shape, v, t, uv, island, mat, w0, D0, un):
    p = Part(name, shape, v, t, uv, island, mat, np.repeat(np.asarray(w0)[None], len(v), 0),
             np.repeat(np.asarray(D0)[None], len(v), 0))
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    return p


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
    """The shoe's last: the foot's underside brought down level across the foot onto its lowest line (the arch and the
    rounded sides of the sole filled in: the shoe stands on a flat sole, not on the bare foot), fading out toward the
    sides and up the foot. Points only move down, away from the skin above them.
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


def sole_parts(v, t, Wv, Dv, fr, floor_z, tag, un):
    """The thin red sole, a slab of its own under the flat: its outline the shoe's footprint (the widest of the leather
    near the bottom, round its middle, smoothed) SOLE_LIP further out; its bottom SOLE_T under the flat's floor
    (level on the ground from the heel to the ball, rising with the toe spring: floor_at), its top SOLE_TOP over it
    (inside the leather but at the edge, a thin red ledge); a small bevel round the bottom. (Cut from the leather by
    its slope or its height, the sole's edge was as wavy as the mesh it was cut from and hid under the leather's round
    bottom edge.) Weights and slider data: the flat's nearest each point, so it bends with the toes. Returns the part,
    its extent along the foot and its lowest point."""
    # the leather near the bottom, sampled densely (its vertices and the middles of its triangles and edges: by
    # vertices alone, angles with few of them left notches in the outline)
    tv = v[t]
    samp = np.vstack([v, tv.mean(1), 0.5 * (tv[:, 0] + tv[:, 1]), 0.5 * (tv[:, 1] + tv[:, 2]), 0.5 * (tv[:, 2] + tv[:, 0])])
    low = samp[samp[:, 2] < floor_at(samp, fr, floor_z) + 0.2]
    c = np.array([0.5 * (low[:, 0].min() + low[:, 0].max()), 0.5 * (low[:, 1].min() + low[:, 1].max())])
    nb = 240
    a = np.linspace(0, 2 * np.pi, nb, endpoint=False)
    d = np.stack([np.sin(a), np.cos(a)], 1)                      # from the toe (+y) round toward +x
    ang = np.arctan2(low[:, 0] - c[0], low[:, 1] - c[1]) % (2 * np.pi)
    rad = np.hypot(low[:, 0] - c[0], low[:, 1] - c[1])
    k = np.minimum((ang / (2 * np.pi) * nb).astype(int), nb - 1)
    R = np.full(nb, np.nan)
    for i in range(nb):
        m = k == i
        if m.any():
            R[i] = rad[m].max()
    ok = np.isfinite(R)
    R = np.interp(a, a[ok], R[ok], period=2 * np.pi)
    raw = R.copy()
    for _ in range(10):                 # smooth round the outline, never inside the leather
        R = np.maximum(raw, 0.25 * np.roll(R, 1) + 0.5 * R + 0.25 * np.roll(R, -1))
    for _ in range(3):
        R = 0.25 * np.roll(R, 1) + 0.5 * R + 0.25 * np.roll(R, -1)
    R = R + SOLE_LIP
    # the slab: a polar grid (rings from the middle out to the outline) for the bottom and the top, a strip round
    # the side (bevel at the bottom); every point's height from the floor under it
    K = 10
    f = np.linspace(0, 1, K + 1)[1:] ** 0.8
    disc = np.vstack([c[None], (c[None, None] + f[:, None, None] * R[None, :, None] * d[None]).reshape(-1, 2)])
    tris = [[0, 1 + i, 1 + (i + 1) % nb] for i in range(nb)]
    for r in range(K - 1):
        b0, b1 = 1 + r * nb, 1 + (r + 1) * nb
        for i in range(nb):
            j = (i + 1) % nb
            tris += [[b0 + i, b1 + i, b1 + j], [b0 + i, b1 + j, b0 + j]]
    tris = np.array(tris)
    rim = disc[-nb:]

    def lifted(xy, dz):
        p3 = np.c_[xy, np.zeros(len(xy))]
        p3[:, 2] = floor_at(p3, fr, floor_z) + dz
        return p3
    bevel = c + (R - 0.035)[:, None] * d
    bottom = lifted(np.vstack([disc[:-nb], bevel]), -SOLE_T)
    top = lifted(disc, SOLE_TOP)
    side = [lifted(bevel, -SOLE_T), lifted(rim, -SOLE_T + 0.035), lifted(rim, SOLE_TOP)]
    pv = np.vstack([bottom, top] + side)
    m = len(disc)
    faces = [tris, tris + m]
    base = 2 * m
    for r in range(2):
        r0, r1 = base + r * nb, base + (r + 1) * nb
        for i in range(nb):
            j = (i + 1) % nb
            faces.append([[r0 + i, r0 + j, r1 + j], [r0 + i, r1 + j, r1 + i]])
    faces = np.vstack([np.asarray(x).reshape(-1, 3) for x in faces])
    # bottom faces down, top up, side out
    fn = mk_geom.face_normals(pv, faces)
    fc = pv[faces].mean(1)
    want = np.where((np.arange(len(faces)) < len(tris))[:, None], [0, 0, -1.0],
                    np.where((np.arange(len(faces)) < 2 * len(tris))[:, None], [0, 0, 1.0],
                             np.c_[fc[:, :2] - c, np.zeros(len(fc))]))
    flip = (fn * want).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    # weights and slider data of the flat nearest each point
    tree = mk_blend.bvh(v, t)
    loc, _, face, _ = mk_blend.nearest(tree, pv)
    tri = t[face]
    bc = mk_blend.barycentric(loc, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    w = np.einsum("nk,nkb->nb", bc, Wv[tri])
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    D = np.einsum("nk,nksd->nsd", bc, Dv[tri])
    p = Part("sole" + tag, STEM + "Sole", pv, faces, pv[:, :2] * 0.2, "patch:sole", "sole", w, D)
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    return [p], {"y": np.array([pv[:, 1].min(), pv[:, 1].max()]), "bottom": float(pv[:, 2].min())}


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _smooth_ring(x, iters):
    for _ in range(iters):
        x = 0.25 * np.roll(x, 1) + 0.5 * x + 0.25 * np.roll(x, -1)
    return x
