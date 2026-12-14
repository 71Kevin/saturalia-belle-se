"""Saturalia Belle Stockings (slot 37): thigh-high crimson velvet stockings with a white faux-fur cuff at mid-thigh and
two white pompoms hanging from it on emerald cords, worn with pointed white patent-leather pumps on stiletto heels
with red lacquered soles.

The stocking is the skin's own surface moved out a little: the body's legs from mid-thigh to the ankle and UBE's feet
in the high-heel pose (the feet slider set's "HiHeelz_CBBE" at 0.75, baked in), welded at the ankle seam, ending in a
pointed toe box past the toes. The feet are not part of the item (the velvet covers them).

The pump is its own surface over the stocking's foot: the stocking pushed out by PUMP_OFF and smoothed hard (stiff
leather does not follow the toes and tendons under the velvet, and the gloss would show every one of them), given a
last's shape (an upright counter at the back over the stiletto, a symmetric dome over the toes, the throat's creases
filled), then cut along a pump's topline: a heel counter at the back, low along the sides, a rounded throat across
the instep. Inside it the stocking is cut away a little under the topline. The heel cup's lower part, the sole under
it and the stiletto move with the foot bone alone (round 3, in game: on the skin's weights they sheared at the ankle). Under the pump: a red sole (flat on the ground under the ball
and the toes, over the arch to the heel seat) and a white stiletto under the heel seat, as wide as the seat at the top,
tapering to a slim tip with a dark top-lift. (Round 2, in game: a velvet sock boot on a gold stiletto read as the
stocking going on into the foot, with a yellow pin under it; round 1, a sole under the forefoot only and a thin gold
spike, as a sock with a pin in it.) RaceMenu lifts the character by the heel's height (SDTA, as the Sun Dancer's
sandals)."""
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
HH_SLIDER = "HiHeelz_CBBE"
HH_AMOUNT = 0.75        # of the slider: at full it is a 12 cm platform-less stiletto (8.6 units); 0.75 ~ 9 cm
TOP = (51.6, 50.4)      # the cuff's height on the outer and on the inner side of the thigh
FUR_R = (0.58, 0.68)
SOLE_T = 0.16           # the sole under the ball and the toes, flat on the ground
SHANK_T = 0.11          # over the arch and under the heel seat
SOLE_NZ = 0.5           # the sole covers the pump where its surface faces down by more than this (its bottom)
SOLE_LIP = 0.05         # how far the sole's bottom edge stands out round it (a thin red line under the pump)
SOLE_BAND = 0.32        # the foot's underside: the stocking within this of its lowest point at each station
SOLE_STATIONS = 64
HEEL_TIP = (0.24, 0.27)  # at the tip (7 x 8 mm)
TOPLIFT = 0.16          # the dark top-lift at the tip
POM_R = 0.72
PUMP_OFF = 0.1          # the pump's leather off the stocking (its inner face PUMP_THICK in from there)
PUMP_THICK = 0.05
SHELL_ROUNDS = 12       # smoothing rounds of the leather (each pushed back out, off the skin and the stocking)
SHELL_VOXEL = (0.08, 0.09, 0.075, 0.1)  # the leather's volume remeshed at this size, then into ~SHELL_FACES quads
SHELL_FACES = 4200
HEEL_LEN = 2.5          # the stiletto's top covers the pump's seat this far from the back (the sole starts under it)
WALL_H = 2.2            # the heel cup's wall: upright from its widest outline down to the seat, up to this height
WALL_FILLET = 0.3       # the rounded edge between the upright wall and the seat (the last's heel)
HEEL_BACK = (2.0, 2.5)  # round the back (angle off the toe, radians): upright wall, the stiletto's back flush with it;
#                         the sides keep the cup's curve in to a narrower heel top (an upright wall all round made the
#                         stiletto's top a block as wide as the cup)
HEEL_RIGID = (1.0, 2.2)  # the heel cup moves with the foot bone alone up to the first height over the seat (as its
#                          stiletto), blending into the skin's weights by the second (the counter's top, 2.7, keeps the
#                          leg's, as the stocking inside it)
TOE_FILL = (0.6, 0.7)   # the toe box: its top a symmetric dome from here (s) on (toe_last), fully past the throat
THROAT_FILL = (0.62, 0.14)  # concave creases filled round the throat: centre (s) and reach
# the pump's topline: its height over the shoe's underside by the place along the foot (s: 0 at the heel's back, 1 at
# the toe's tip), a heel counter at the back, lowest along the sides over the arch; from the sides' end it climbs (a
# parabola in s) to cross the top of the foot at THROAT, a rounded U across the instep
TOPLINE = [(0.0, 2.7), (0.08, 2.62), (0.2, 2.25), (0.32, 1.85), (0.44, 1.72), (0.52, 1.8)]
THROAT = 0.64
OVERLAP = 0.45          # the stocking goes on this far (in height) under the topline inside the pump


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
        # the pump over the foot, then the stocking cut away inside it (OVERLAP under the topline)
        wv_, wt_, _, _ = mk_fit.welded(v2, t2)
        fr = foot_frame(wv_, wt_)
        pv, pt = pump_surface(v2, t2, fr, skin)
        v2, t2, a2 = mk_geom.iso_cut(v2, t2, OVERLAP - topline_field(v2, fr), a2)
        v2, t2, a2 = largest_piece(v2, t2, a2)
        log("stockings %d: pump %d verts, %d tris (instep %.2f high at the throat); stocking %d verts inside it cut away"
            % (side, len(pv), len(pt), fr["top_h"], len(wv_) - len(mk_fit.welded(v2, t2)[0])))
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
        # the pump: the skin's weights and slider data under it, as the stocking's, but the heel cup's lower part
        # rigid on the foot bone with its stiletto (heel_rigid); one texture island per shoe
        Wp, Dp = skin_attrs(pv, pt, skin, sv, st, Wt, Dt)
        foot_bone = un.bones.index("NPC %s Foot [%sft ]" % (tag, tag))
        c_seat, _, _ = heel_frame(pv, fr)
        seat_pt = np.array([c_seat[0], c_seat[1], np.interp(c_seat[1], fr["ys"], fr["zb"])])
        D_seat = Dp[int(np.argmin(np.linalg.norm(pv - seat_pt, axis=1)))].copy()
        Wp, Dp, k_rig = heel_rigid(pv, pt, Wp, Dp, fr, foot_bone, D_seat)
        w_heel = np.zeros(len(un.bones))
        w_heel[foot_bone] = 1.0
        log("stockings %d: heel cup on the foot bone alone on %d verts (blending on %d more)"
            % (side, int((k_rig > 0.999).sum()), int(((k_rig > 0.001) & (k_rig <= 0.999)).sum())))
        pw_, pt_w, _, pinv = mk_fit.welded(pv, pt)
        nrmp = mk_geom.vertex_normals(pw_, pt_w)[pinv]
        sp = solid_parts("pump" + tag, STEM + "Shoe", pv, pt, mk_blend.unwrap(pv, pt, method=unwrap_method()), Wp, Dp,
                         PUMP_THICK,
                         ("pump" + tag, "patch:lining", "patch:patent"), ("patent", "lining", "patent"),
                         rim_segments=2, normals=nrmp)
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
        # the red sole under the pump and the white stiletto under the heel seat
        y0, y1 = pv[:, 1].min(), pv[:, 1].max()
        front = pv[pv[:, 1] > y0 + 0.55 * (y1 - y0)]
        ground = front[:, 2].min() - SOLE_T
        lowest.append(ground)
        pwv, pwt, pfirst, _ = mk_fit.welded(pv, pt)
        sole, seat = sole_parts(pwv, pwt, Wp[pfirst], Dp[pfirst], ground, fr, tag, un)
        parts += sole
        heel, heel_h = heel_parts(pwv, pwt, fr, ground, tag, un, w_heel, D_seat)
        parts += heel
        log("stockings %d: sole %d stations, %.2f..%.2f long; heel %.2f high" % (
            side, len(seat["y"]), seat["y"][0], seat["y"][-1], heel_h))
    hh = round(max(0.0, -min(lowest)), 2)
    log("stockings: ground plane %.2f -> high-heels offset %.2f" % (min(lowest), hh))
    for p in parts:
        if p.mat == "patent":
            p.shape = STEM + "Shoe"
        elif p.mat in ("sole", "toplift"):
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
    return {"parts": parts, "bones": un.bones, "ref_body": feet,
            "extras": {STEM: [("SDTA", '[{"name":"NPC","pos":[0,0,%.2f]}]' % hh)]}, "hh": hh}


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
    """>= 0 inside the pump: under TOPLINE along the heel and the sides; from the sides' end the line climbs to the top
    of the foot at THROAT (fr["top_h"], the instep's height there) and on, so the whole forefoot ahead is inside."""
    s, h = foot_coords(v, fr)
    a, b = np.array(TOPLINE).T
    line = np.interp(s, a, b)
    k = np.clip((s - a[-1]) / (THROAT - a[-1]), 0, None)
    return line + (fr["top_h"] - b[-1]) * k * k - h


def heel_frame(v, fr):
    """The heel seat's middle (x, y) and every point's angle round it (0 = toward the toe) and distance from it."""
    rear = v[:, 1] < fr["y0"] + HEEL_LEN + 0.5
    c = np.array([0.5 * (v[rear, 0].min() + v[rear, 0].max()), fr["y0"] + 0.5 * HEEL_LEN])
    dx, dy = v[:, 0] - c[0], v[:, 1] - c[1]
    return c, np.arctan2(dx, dy), np.hypot(dx, dy)


def heel_last(p, t, fr):
    """The heel cup as a shoe's last has it: round the back and the sides, below the cup's widest outline, the wall
    goes straight down to the seat (a WALL_FILLET round edge at the bottom) instead of curving in under the foot's
    rounded heel. Points only move out, level (away from the foot inside). (Following the bare heel, the cup bulged
    out round and over the top of its stiletto, which met it lower down and further in: a ball on a stick.)"""
    s, h = foot_coords(p, fr)
    c, th, r = heel_frame(p, fr)
    n = mk_geom.vertex_normals(p, t)
    band = (p[:, 1] < fr["y0"] + HEEL_LEN + 0.5) & (h > -0.3) & (h < WALL_H)
    nb = 72
    centres = -np.pi + (np.arange(nb) + 0.5) * 2 * np.pi / nb
    bins = np.clip(((th + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    rmax = np.full(nb, np.nan)
    hw = np.full(nb, np.nan)
    for k in range(nb):
        m = band & (bins == k)
        if m.any():
            j = np.argmax(r[m])
            rmax[k], hw[k] = r[m][j], h[m][j]
    ok = np.isfinite(rmax)
    rmax = np.interp(centres, centres[ok], rmax[ok], period=2 * np.pi)
    hw = np.interp(centres, centres[ok], hw[ok], period=2 * np.pi)
    for _ in range(4):
        rmax = np.maximum(rmax, 0.25 * np.roll(rmax, 1) + 0.5 * rmax + 0.25 * np.roll(rmax, -1))
        hw = 0.25 * np.roll(hw, 1) + 0.5 * hw + 0.25 * np.roll(hw, -1)
    rv = np.interp(th, centres, rmax, period=2 * np.pi)
    hv = np.interp(th, centres, hw, period=2 * np.pi)
    hc = np.clip(h, 0.0, None)
    fillet = WALL_FILLET - np.sqrt(np.clip(WALL_FILLET ** 2 - (WALL_FILLET - np.minimum(hc, WALL_FILLET)) ** 2, 0, None))
    target = rv - fillet
    k_ang = _smoothstep((np.abs(th) - HEEL_BACK[0]) / (HEEL_BACK[1] - HEEL_BACK[0]))     # round the back only
    k_low = _smoothstep((hv - h) / 0.3)                        # below the widest outline
    k_wall = _smoothstep((n[:, 2] + 0.95) / 0.3)               # not the flat bottom of the seat
    k = k_ang * k_low * k_wall * band
    need = np.clip(target - r, 0, None) * k
    grow = need.copy()
    pairs = mk_geom.neighbor_pairs(t, len(p))
    for _ in range(6):                      # spread a little (no kink where the wall meets the rest), never short
        grow = np.maximum(need, mk_geom.smooth(grow[:, None], pairs, 1, 0.5)[:, 0])
    grow = np.minimum(grow, np.clip(rv - r, 0, None)) * band   # never past the widest outline
    out = p.copy()
    scale = (r + grow) / np.maximum(r, 1e-6)
    out[:, 0] = c[0] + (p[:, 0] - c[0]) * scale
    out[:, 1] = c[1] + (p[:, 1] - c[1]) * scale
    return out


def toe_last(p, fr, step=0.15, slab=0.16, power=2.2):
    """The toe box as a last has it: across the foot, its top a symmetric dome as high as the big toe, from the
    widest line of each section (its equator) up: z = z_eq + (z_top - z_eq) (1 - |u|^power)^(1/power), u the place
    across the section (-1..1). Stations along y, their centre, half width, equator and top smoothed along the foot.
    Points only move up, from TOE_FILL[0] (in front of the throat) on, fully by TOE_FILL[1]. (Smoothed and pushed
    off the skin round after round, the leather took the toes' shape: the big toe's ridge with the toes falling away
    beside it, a crease down the glossy toe box.)"""
    s, _ = foot_coords(p, fr)
    k = _smoothstep((s - TOE_FILL[0]) / (TOE_FILL[1] - TOE_FILL[0]))
    sel = np.nonzero(k > 0)[0]
    if len(sel) < 20:
        return p
    ys = np.arange(p[sel, 1].min() + 0.5 * step, p[sel, 1].max(), step)
    rows = []
    for y in ys:
        q = p[sel[np.abs(p[sel, 1] - y) < slab]]
        if len(q) < 8:
            continue
        x0, x1 = q[:, 0].min(), q[:, 0].max()
        side = q[(q[:, 0] < x0 + 0.15) | (q[:, 0] > x1 - 0.15)]
        rows.append((y, 0.5 * (x0 + x1), 0.5 * (x1 - x0), side[:, 2].mean(), q[:, 2].max()))
    if len(rows) < 3:
        return p
    st = np.array(rows)
    for c in range(1, 5):
        st[:, c] = _smooth1d(st[:, c], 3)
    yv = p[sel, 1]
    xc, a, zeq, ztop = (np.interp(yv, st[:, 0], st[:, c]) for c in range(1, 5))
    u = np.clip(np.abs(p[sel, 0] - xc) / np.maximum(a, 1e-3), 0, 1)
    dome = zeq + np.clip(ztop - zeq, 0, None) * (1 - u ** power) ** (1 / power)
    lift = np.clip(dome - p[sel, 2], 0, None) * (p[sel, 2] > zeq)
    out = p.copy()
    out[sel, 2] += k[sel] * lift
    return out


def heel_rigid(v, t, W, D, fr, foot_bone, D_seat):
    """The heel cup's lower part moves as one with its stiletto: the foot bone alone and the seat's slider data up to
    HEEL_RIGID[0] over the seat, blending into the skin's weights and data by HEEL_RIGID[1] and toward the arch. (On
    the skin's weights the cup and the stiletto followed the calf by 0.26-0.39 and 0.27: a rigid heel half on the
    calf, a cup sheared against it whenever the ankle turned.)"""
    s, h = foot_coords(v, fr)
    a = _smoothstep((HEEL_RIGID[1] - h) / (HEEL_RIGID[1] - HEEL_RIGID[0]))
    b = _smoothstep((fr["y0"] + HEEL_LEN + 2.5 - v[:, 1]) / 2.0)
    k = a * b
    one = np.zeros(W.shape[1])
    one[foot_bone] = 1.0
    W = (1 - k)[:, None] * W + k[:, None] * one[None]
    D = (1 - k)[:, None, None] * D + k[:, None, None] * np.asarray(D_seat)[None]
    W, _ = mk_fit.limit_influences(W / np.maximum(W.sum(1, keepdims=True), 1e-9), t)
    return W, D.astype(np.float32), k


def pump_surface(v2, t2, fr, skin):
    """The pump's leather over one foot, a surface of its own: the stocking's foot (welded), closed over the ankle above
    the topline and pushed PUMP_OFF out, voxel-remeshed (the stocking's rings cross over the top of the forefoot where
    its axis bends at the ball: a fold, which no smoothing takes out of a surface; and its toe closes in a fan of
    slivers) and remeshed into even quads (QuadriFlow, seeded). Then smoothed in rounds, each pushed back out to
    OFF + PUMP_OFF off the skin and, where the stocking stays inside the pump (OVERLAP under the topline, with a
    margin), to PUMP_OFF off the stocking (deeper in, the stocking is cut away and does not hold the leather: pushed out
    to the stocking every round, the leather took on the creases of its toe box), and cut along the topline, its edge
    smoothed. The cup left is one piece with one edge (a disc for the unwrap). Returns its vertices and triangles."""
    wv, wt, _, _ = mk_fit.welded(v2, t2)
    stock = mk_fit.layer_body(wv, wt, np.zeros((len(wv), 1, 3), np.float32))
    zcap = float(wv[topline_field(wv, fr) > -0.6, 2].max()) + 0.8
    cv, ct, _ = mk_geom.iso_cut(wv, wt, zcap - wv[:, 2])
    cv, ct, _ = largest_piece(cv, ct, {})
    cv = cv + mk_geom.vertex_normals(cv, ct) * PUMP_OFF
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
        p = mk_fit.push_out(p, skin, OFF + PUMP_OFF, iters=2)
        p[near] = mk_fit.push_out(p[near], stock, PUMP_OFF, iters=2)
    # the last's shape where the bare foot's own shows through: the heel's rounded bottom (the cup bulged out over
    # its stiletto) and the valleys between the toes (a crease down the toe box)
    p = heel_last(p, pt, fr)
    p = toe_last(p, fr)
    # the throat: the creases where the toe box meets the sides of the instep (a V dent in the leather in front of
    # the opening) filled out, never in
    s_, _ = foot_coords(p, fr)
    k = np.clip(1 - np.abs(s_ - THROAT_FILL[0]) / THROAT_FILL[1], 0, 1)
    p = mk_fit.fill_concave(p, pt, k * k * (3 - 2 * k), iters=200, lam=0.5)
    p = mk_geom.taubin(p, pairs, iters=3)
    near = topline_field(p, fr) < OVERLAP + 0.6
    p = mk_fit.push_out(p, skin, OFF + PUMP_OFF, iters=2)
    p[near] = mk_fit.push_out(p[near], stock, PUMP_OFF, iters=2)
    v3, t3, _ = mk_geom.iso_cut(p, pt, topline_field(p, fr))
    v3, t3, _ = largest_piece(v3, t3, {})
    v3 = S.smooth_boundary_welded(v3, t3, iters=6, lam=0.4)
    v3 = mk_fit.push_out(mk_fit.push_out(v3, skin, OFF + PUMP_OFF, iters=2), stock, PUMP_OFF, iters=2)
    return v3, t3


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
    """The shoe's last: the foot's underside brought down level across the foot onto its lowest line (the arch and the
    rounded sides of the sole filled in: the pump stands on a flat sole, not on the bare foot), fading out toward the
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


def sole_parts(v, t, Wv, Dv, ground, fr, tag, un):
    """The red lacquered sole, cut from the pump itself: the pump's bottom (where its surface faces down by more than
    SOLE_NZ, from under the front of the stiletto's top to the toe), its edge smoothed. Its top is that surface a little
    up inside the leather (no gap shows); its bottom lies flat on the ground under the ball and the toes and SHANK_T
    under the arch; its edge stands SOLE_LIP out round the bottom, a thin red line under the pump. (Lofted across the
    flat underside alone, the sole was narrower than the pump over the arch, the leather hanging below its red edge,
    and its front edge was ragged.) Weights and slider data: the pump's over each point, so it bends with the toes.
    Returns the part and its extent along the foot."""
    pairs = mk_geom.neighbor_pairs(t, len(v))
    n = mk_geom.normalize(mk_geom.smooth(mk_geom.vertex_normals(v, t), pairs, 6, 0.5))
    # near the heel only the cup's flat bottom (its lower walls, facing down and in, curled the sole's end up beside the
    # heel), the whole bottom from 2 units on
    y_start = fr["y0"] + HEEL_LEN - 0.6
    nz = 0.85 + (SOLE_NZ - 0.85) * _smoothstep((v[:, 1] - y_start) / 2.0)
    f = np.minimum(-n[:, 2] - nz, v[:, 1] - y_start)
    sv, st, _ = mk_geom.iso_cut(v, t, f)
    sv, st, _ = largest_piece(sv, st, {})
    sv = S.smooth_boundary_welded(sv, st, iters=20, lam=0.5)
    # weights and slider data of the pump over each point
    tree = mk_blend.bvh(v, t)
    loc, _, face, _ = mk_blend.nearest(tree, sv)
    tri = t[face]
    bc = mk_blend.barycentric(loc, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    w = np.einsum("nk,nkb->nb", bc, Wv[tri])
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    D = np.einsum("nk,nksd->nsd", bc, Dv[tri])
    loc = loc + np.array([0, 0, 0.05])            # the top a little inside the leather
    # an even thickness under the foot, level on the ground under the ball and the toes
    flat = _smoothstep((0.55 - (loc[:, 2] - (ground + SOLE_T))) / 0.35)
    bot = loc.copy()
    bot[:, 2] = np.maximum(loc[:, 2] - 0.05 - (SOLE_T * flat + SHANK_T * (1 - flat)), ground)
    # the edge: out horizontally from the bottom's middle line, fading in toward the heel's breast
    loops = [np.asarray(lp) for lp in mk_geom.boundary_loops(st)]
    lip = SOLE_LIP * _smoothstep((loc[:, 1] - (fr["y0"] + HEEL_LEN - 0.6)) / 1.2)
    for lp in loops:
        # outward at the edge: the pump's own normal there, flattened, turned away from the bottom's middle and smoothed
        # along the edge (raw, it wobbled with the mesh and the red edge rippled round the toe)
        _, nn, _, _ = mk_blend.nearest(tree, loc[lp])
        nn[:, 2] = 0.0
        d = np.c_[loc[lp, :2] - loc[:, :2].mean(0), np.zeros(len(lp))]
        nn = mk_geom.normalize(nn * np.sign((nn * d).sum(1, keepdims=True) + 1e-9))
        for _ in range(8):
            nn = 0.5 * nn + 0.25 * (np.roll(nn, 1, 0) + np.roll(nn, -1, 0))
        bot[lp] += mk_geom.normalize(nn) * lip[lp, None]
    m = len(loc)
    pv = np.vstack([loc, bot])
    faces = [st, st + m]
    for lp in loops:
        a, b = lp, np.roll(lp, -1)
        faces.append(np.stack([a, b, b + m], 1))
        faces.append(np.stack([a, b + m, a + m], 1))
    # one winding over the closed slab, outward
    pt = _consistent(pv, np.vstack(faces))
    c = pv.mean(0)
    if ((pv[pt].mean(1) - c) * mk_geom.face_normals(pv, pt)).sum() < 0:
        pt = pt[:, ::-1].copy()
    p = Part("sole" + tag, STEM + "Sole", pv, pt, pv[:, :2] * 0.2, "patch:sole", "sole", np.vstack([w, w]),
             np.concatenate([D, D]))
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    return [p], {"y": np.array([sv[:, 1].min(), sv[:, 1].max()])}


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _smooth_ring(x, iters):
    for _ in range(iters):
        x = 0.25 * np.roll(x, 1) + 0.5 * x + 0.25 * np.roll(x, -1)
    return x


def heel_parts(v, t, fr, ground, tag, un, w0, D0):
    """The stiletto, white patent leather like the pump. Its top follows the heel cup's own outline: on the cup's
    upright wall where its round bottom edge begins, round the back and the sides (heel_last), and on the seat's
    underside at the front (the breast); from there it goes straight down past the cup's bottom (the round edge inside
    it), so the counter runs on into the heel with no step, and then tapers to a slim tip (HEEL_TIP) under the seat's
    middle: more slowly down the back than under the front, with a dark top-lift on the ground. Rigid, with the cup's
    lower part (heel_rigid): w0, D0. Returns the parts and the heel's height.
    (Before: its top ring lay on the cup's rounded bottom, inside the cup's widest outline, and the cup bulged out
    round and over it; the ring crossed the curving cup in a ragged line.)"""
    s, h = foot_coords(v, fr)
    c_top, th_v, _ = heel_frame(v, fr)
    rear = v[:, 1] < fr["y0"] + HEEL_LEN
    seg, n_r = 32, 26
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)           # from the front (+y) toward +x
    d = np.stack([np.sin(a), np.cos(a)], 1)
    aw = np.abs(np.arctan2(np.sin(a), np.cos(a)))
    k_wall = _smoothstep((aw - HEEL_BACK[0]) / (HEEL_BACK[1] - HEEL_BACK[0]))      # the back
    back_wall = (h > WALL_FILLET) & (h < WALL_FILLET + 0.4) & (np.abs(th_v) > HEEL_BACK[0])
    P = v[rear & (back_wall | (h < 0.35))]
    r_top = S.hull_radius(P[:, 0] - c_top[0], P[:, 1] - c_top[1], a)
    for _ in range(3):
        r_top = 0.25 * np.roll(r_top, 1) + 0.5 * r_top + 0.25 * np.roll(r_top, -1)
    # the top edge on the cup: on the wall at the top of its round edge (back, sides), on the seat (front)
    tree = mk_blend.bvh(v, t)
    xy = c_top + (r_top - 0.03)[:, None] * d
    q = np.c_[xy, np.interp(xy[:, 1], fr["ys"], fr["zb"]) + WALL_FILLET * k_wall]
    for _ in range(4):
        q, _, _, _ = mk_blend.nearest(tree, q)
        q = 0.5 * q + 0.25 * (np.roll(q, 1, 0) + np.roll(q, -1, 0))
    ring0, nrm0, _, _ = mk_blend.nearest(tree, q)
    out = np.c_[d, np.zeros(seg)]
    ring0 = ring0 + out * 0.012                                    # a hair proud of the leather (no flicker)
    # straight down past the cup's bottom at the back and the sides, a little under the seat at the front
    ring1 = ring0 - np.c_[np.zeros((seg, 2)), (WALL_FILLET + 0.2) * k_wall + 0.08]
    r1 = ((ring1[:, :2] - c_top) * d).sum(1)
    z1 = ring1[:, 2]
    c_tip = c_top + np.array([0.0, 0.1])
    r_tip = 1.0 / np.sqrt((d[:, 0] / HEEL_TIP[0]) ** 2 + (d[:, 1] / HEEL_TIP[1]) ** 2)
    taper = 2.15 + 0.55 * np.cos(a)           # 2.7 under the front (the breast), 1.6 down the back
    zlift = ground + TOPLIFT
    rings = [ring0, ring1]
    for i in range(1, n_r):
        k = i / (n_r - 1.0)
        r = r_tip + (r1 - r_tip) * (1 - k) ** taper
        c = c_top + (c_tip - c_top) * k
        rings.append(np.c_[c + r[:, None] * d, z1 * (1 - k) + zlift * k])
    hv_, ht = _loft(np.array(rings))
    tip = c_tip + r_tip[:, None] * d
    lift = np.array([np.c_[c_tip + (tip - c_tip) * 1.07, np.full(seg, zlift + 0.02)],
                     np.c_[c_tip + (tip - c_tip) * 1.07, np.full(seg, ground + 0.03)],
                     np.c_[tip, np.full(seg, ground)]])
    lv, lt = _loft(lift)
    return [_rigid("heel" + tag, STEM + "Shoe", hv_, ht, hv_[:, 1:] * 0.3, "patch:patent", "patent", w0, D0, un),
            _rigid("heeltip" + tag, STEM + "Sole", lv, lt, lv[:, :2] * 0.3, "patch:toplift", "toplift", w0, D0,
                   un)], float(ring0[:, 2].mean() - ground)
