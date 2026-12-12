"""Shared shape builders for the Saturalia Belle pieces: faux-fur trims (a soft roll with alpha-tested fur shells),
satin bows, jingle bells, pompoms, holly sprigs, cords and the five-pointed star.

Every builder returns plain geometry (vertices, triangles, uvs in world units); the pieces turn it into parts with the
weights and slider data of what it is sewn to. The uvs are in Skyrim units so the atlas keeps one texel density."""
import numpy as np

import mk_geom
from mk_parts import Part

FUR_SHELLS = (0.15,)            # the alpha-tested fur shell, this far out from the roll's surface (two shells and 12
FUR_SEGS = 8                    # points round a roll made the fur a fifth of the outfit's 730,000 triangles)
FUR_UV = 0.5                    # the fur's texel density against the cloth's (its strands are coarse: a quarter of the
#                                 atlas area for the rolls and shells)


def _frames(path, out, closed=False):
    """Tangent, outward normal (the given direction made orthogonal to the path) and side vector along a path."""
    path = np.asarray(path, dtype=np.float64)
    if closed:
        tang = mk_geom.normalize(np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0))
    else:
        tang = mk_geom.normalize(np.gradient(path, axis=0))
    out = np.broadcast_to(np.asarray(out, dtype=np.float64), path.shape)
    n = mk_geom.normalize(out - tang * (out * tang).sum(1, keepdims=True))
    b = np.cross(tang, n)
    return tang, n, b


def arc_length(path, closed=False):
    path = np.asarray(path, dtype=np.float64)
    seg = np.linalg.norm(np.diff(np.vstack([path, path[:1]]) if closed else path, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def roll(path, out, r_out, r_side, segs=FUR_SEGS, closed=False, sink=0.0, extra=0.0):
    """An elliptical tube along a path: r_out along the outward normal, r_side across the surface. sink moves the
    centre line in along the normal (a trim sewn over an edge sits half on the cloth). extra: added to both radii
    (a shell around the roll). Returns v, t, uv (u round the tube in units, v along it), and for each vertex the
    index of its path point."""
    path = np.asarray(path, dtype=np.float64)
    tang, n, b = _frames(path, out, closed)
    P = path - n * sink
    m = len(P)
    ang = np.linspace(0, 2 * np.pi, segs + 1)
    ro, rs = r_out + extra, r_side + extra
    circ = np.pi * (3 * (ro + rs) - np.sqrt((3 * ro + rs) * (ro + 3 * rs)))
    rings = [P[i][None] + np.outer(np.cos(ang) * ro, n[i]) + np.outer(np.sin(ang) * rs, b[i]) for i in range(m)]
    v = np.concatenate(rings)
    L = arc_length(path, closed)
    if closed:
        v = np.vstack([v, rings[0]])
        src = np.concatenate([np.repeat(np.arange(m), segs + 1), np.zeros(segs + 1, np.int64)])
        rows = m + 1
    else:
        src = np.repeat(np.arange(m), segs + 1)
        rows = m
    t = mk_geom.grid_tris(rows, segs + 1, wrap=False)
    uv = np.stack([np.tile(ang / (2 * np.pi) * circ, rows), np.repeat(L[:rows], segs + 1)], 1)
    # outward winding
    fn = mk_geom.face_normals(v, t)
    cen = np.repeat(np.vstack([P, P[:1]]) if closed else P, segs + 1, 0)
    if ((v[t].mean(1) - cen[t[:, 0]]) * fn).sum() < 0:
        t = t[:, ::-1].copy()
    return v, t, uv, src


def fur_trim(name, shape, path, out, r_out, r_side, closed=False, sink=0.0, shells=FUR_SHELLS, segs=FUR_SEGS,
             island=None):
    """A faux-fur trim: the roll (material "fur", island <island>) and its fur shells (material "furshell",
    islands <island>_s1.., shape <shape>Shell): the same rings blown out by each shell's offset; the shells' alpha
    (painted by make_textures) thins the strands toward the tips. Returns [(Part, src)] with src the path index of
    every vertex (the caller gives weights and slider data)."""
    island = island or name
    out_parts = []
    v, t, uv, src = roll(path, out, r_out, r_side, segs, closed, sink)
    out_parts.append((Part(name, shape, v, t, uv * FUR_UV, island, "fur"), src))
    for k, d in enumerate(shells):
        sv, st, suv, ssrc = roll(path, out, r_out, r_side, segs, closed, sink, extra=d)
        p = Part("%s_s%d" % (name, k + 1), shape + "Shell", sv, st, suv * FUR_UV, "%s_s%d" % (island, k + 1),
                 "furshell")
        p.shell = k + 1
        out_parts.append((p, ssrc))
    return out_parts


def sphere(center, radius, seg=16, rings=10, squash=(1.0, 1.0, 1.0)):
    th = np.linspace(0, np.pi, rings + 1)
    ph = np.linspace(0, 2 * np.pi, seg + 1)
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(Ph), np.sin(T) * np.sin(Ph), np.cos(T)], -1).reshape(-1, 3)
    v = np.asarray(center) + d * radius * np.asarray(squash)
    t = mk_geom.grid_tris(rings + 1, seg + 1, wrap=False)
    uv = np.stack([Ph.ravel() * radius, T.ravel() * radius], 1)
    if ((v[t].mean(1) - center) * mk_geom.face_normals(v, t)).sum() < 0:
        t = t[:, ::-1].copy()
    return v, t, uv


def pompom(name, shape, center, radius, island=None, shells=(0.14,)):
    """A fur ball: a slightly irregular sphere in fur with its shell (see fur_trim)."""
    import zlib
    island = island or name
    rng = np.random.default_rng(zlib.crc32(name.encode()))      # stable from build to build (hash() is not)
    v, t, uv = sphere(center, radius, 14, 9)
    bump = 1.0 + 0.06 * rng.standard_normal(len(v))
    v = center + (v - center) * bump[:, None]
    out = [Part(name, shape, v, t, uv * FUR_UV, island, "fur")]
    for k, d in enumerate(shells):
        sv = center + (v - center) * (1.0 + d / radius)
        p = Part("%s_s%d" % (name, k + 1), shape + "Shell", sv, t, uv * (1.0 + d / radius) * FUR_UV,
                 "%s_s%d" % (island, k + 1), "furshell")
        p.shell = k + 1
        out.append(p)
    return out


def ribbon(path, normals, width, thick, segs=8, caps=True):
    """A flat strap along a path (elliptical section, wide across the surface); uv in units."""
    path = np.asarray(path, dtype=np.float64)
    tang = mk_geom.normalize(np.gradient(path, axis=0))
    n = mk_geom.normalize(normals - tang * (normals * tang).sum(1, keepdims=True))
    b = np.cross(n, tang)
    ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    rings = [path[i] + np.outer(np.cos(ang), b[i]) * width * 0.5 + np.outer(np.sin(ang), n[i]) * thick * 0.5
             for i in range(len(path))]
    v = np.concatenate(rings)
    t = mk_geom.grid_tris(len(path), segs, wrap=True)
    L = arc_length(path)
    uv = np.stack([np.tile(np.cos(ang) * width * 0.5, len(path)), np.repeat(L, segs)], 1)
    if caps:
        c0, c1 = len(v), len(v) + 1
        v = np.vstack([v, path[0], path[-1]])
        uv = np.vstack([uv, [0, 0], [0, L[-1]]])
        last = (len(path) - 1) * segs
        cap = [[c0, (k + 1) % segs, k] for k in range(segs)] + [[c1, last + k, last + (k + 1) % segs]
                                                              for k in range(segs)]
        t = np.vstack([t, np.array(cap)])
    if ((v[t].mean(1) - np.repeat(path, segs, 0)[np.minimum(t[:, 0], len(path) * segs - 1)]) *
            mk_geom.face_normals(v, t)).sum() < 0:
        t = t[:, ::-1].copy()
    return v, t, uv


def _basis(out, up):
    n = mk_geom.normalize(np.asarray(out, dtype=np.float64))
    u = np.asarray(up, dtype=np.float64)
    u = mk_geom.normalize(u - n * np.dot(u, n))
    s = np.cross(u, n)
    return n, u, s


def bow(center, out, up, width=2.6, ribbon_w=0.62, thick=0.07, tails=1.9, droop=0.25):
    """A satin bow: two loops, a knot and two tails with V-cut ends, lying on a surface (normal `out`). Returns a
    list of (name, v, t, uv) pieces (uv in units, laid side by side so they do not overlap in one island)."""
    n, u, s = _basis(out, up)
    c = np.asarray(center, dtype=np.float64)
    pieces = []
    half = width * 0.5
    for side in (-1, 1):
        # a loop: out from the knot, round and back, standing a little off the surface toward its outer end
        a = np.linspace(0, 2 * np.pi, 41)
        lx = half * 0.5 * (1 - np.cos(a))                   # 0 .. half
        ly = 0.42 * width * 0.5 * np.sin(a) * (0.55 + 0.45 * lx / half)
        lz = 0.16 * width * np.sin(a * 0.5) ** 2 + 0.05
        path = c + np.outer(side * lx, s) + np.outer(ly - droop * (lx / half) ** 2, u) + np.outer(lz, n)
        nrm = np.repeat(n[None], len(path), 0)
        v, t, uv = ribbon(path, nrm, ribbon_w, thick, 8, caps=False)
        pieces.append(("loop%d" % (side > 0), v, t, uv))
        # a tail: from under the knot, down and out, a V cut at its end
        k = np.linspace(0, 1, 18)
        tx = side * (0.18 + 0.55 * k) * tails * 0.5
        ty = -(0.15 + k * tails)
        tz = 0.06 + 0.05 * np.sin(k * np.pi)
        tp = c + np.outer(tx, s) + np.outer(ty, u) + np.outer(tz, n)
        v, t, uv = ribbon(tp, np.repeat(n[None], len(tp), 0), ribbon_w * (1.0 + 0.25 * k[-1]), thick, 8, caps=False)
        # V-cut: the end ring's two sides pulled up
        ring = v[-8:]
        lift = np.abs(np.cos(np.linspace(0, 2 * np.pi, 8, endpoint=False)))
        v[-8:] = ring + np.outer(0.28 * (1 - lift), u)
        pieces.append(("tail%d" % (side > 0), v, t, uv))
    kv, kt, kuv = sphere(c + n * 0.12, 1.0, 12, 8, squash=(1, 1, 1))
    # the knot: a small rounded block across the loops
    local = kv - (c + n * 0.12)
    kv = (c + n * 0.12) + np.outer(local @ s, s) * 0.34 + np.outer(local @ u, u) * 0.36 + np.outer(local @ n, n) * 0.2
    pieces.append(("knot", kv, kt, kuv * 0.36))
    off = 0.0
    out_pieces = []
    for name, v, t, uv in pieces:
        uv = uv - uv.min(0)
        uv[:, 0] += off
        off = uv[:, 0].max() + 0.25
        out_pieces.append((name, v, t, uv))
    return out_pieces


def bell(center, out, up, radius=0.5, seg=18, rings=12):
    """A jingle bell hanging from `up`: a sphere with a slit across its lower half ending in two round holes, a
    raised band round it and a loop on top; inside a dark sphere (the slit shows it). Returns [(name, v, t, uv,
    material)]: "gold" shell, band and loop, "bellinside" inside."""
    n, u, s = _basis(out, up)
    c = np.asarray(center, dtype=np.float64)
    th = np.linspace(0, np.pi, rings + 1)
    ph = np.linspace(0, 2 * np.pi, seg + 1)
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    # local frame: z = up, x = side, y = out (the slit faces out and back)
    d = np.stack([np.sin(T) * np.cos(Ph), np.sin(T) * np.sin(Ph), np.cos(T)], -1).reshape(-1, 3)
    v = c + radius * (np.outer(d[:, 0], s) + np.outer(d[:, 1], n) + np.outer(d[:, 2], u))
    t = mk_geom.grid_tris(rings + 1, seg + 1, wrap=False)
    cen = v[t].mean(1)
    loc = cen - c
    zz = loc @ u / radius
    yy = loc @ n / radius
    xx = loc @ s / radius
    slit = (zz < -0.12) & (zz > -0.42) & (np.abs(xx) < 0.62)
    holes = ((np.abs(xx) - 0.62) ** 2 + (zz + 0.27) ** 2) < 0.03
    keep = ~((slit | holes) & (np.abs(yy) > 0.25))
    t = t[keep]
    if ((v[t].mean(1) - c) * mk_geom.face_normals(v, t)).sum() < 0:
        t = t[:, ::-1].copy()
    uv = np.stack([Ph.ravel() * radius, T.ravel() * radius], 1)
    parts = [("bell", v, t, uv, "gold")]
    iv, it, iuv = sphere(c, radius * 0.88, 12, 8)
    parts.append(("bellinside", iv, it, iuv, "bellinside"))
    # the band round the bell (a flat torus a little above the slit)
    a = np.linspace(0, 2 * np.pi, 33)
    ring = c + radius * 0.98 * (np.outer(np.cos(a), s) + np.outer(np.sin(a), n)) - u * radius * 0.02
    bv, bt, buv, _ = mk_geom.sweep(ring, np.full(len(ring), radius * 0.07), 6, up=tuple(u), closed=True)
    parts.append(("bellband", bv, bt, buv * radius, "gold"))
    # the loop on top
    a = np.linspace(0, 2 * np.pi, 21)
    lc = c + u * radius * 1.12
    loop = lc + radius * 0.24 * (np.outer(np.cos(a), u) + np.outer(np.sin(a), s))
    lv, lt, luv, _ = mk_geom.sweep(loop, np.full(len(loop), radius * 0.06), 6, up=tuple(n), closed=True)
    parts.append(("bellloop", lv, lt, luv * radius, "gold"))
    return parts


def holly_leaf(size=1.0, rows=16, cols=7):
    """A holly leaf in its own plane: x across (spiky outline), y along (0 at the stalk), z up from the midrib.
    Returns v (rows*cols x 3), t, uv."""
    L, W = 1.45 * size, 0.6 * size
    y = np.linspace(0, 1, rows)
    base = np.sin(np.pi * np.clip(y, 0, 1)) ** 0.7
    # four spines a side: the outline swings out to a point at each and back in between
    k = 4.0
    ph = (y * k + 0.25) % 1.0
    spike = 1.0 + 0.32 * np.clip(1 - np.abs(ph - 0.5) * 4.0, 0, 1) - 0.12
    half = 0.5 * W * base * np.where((y > 0.08) & (y < 0.94), spike, 1.0)
    x = np.linspace(-1, 1, cols)
    X = np.outer(half, x)
    Y = np.repeat((y * L)[:, None], cols, 1)
    Z = 0.12 * size * np.abs(np.outer(np.ones(rows), x)) + 0.16 * size * (Y / L) ** 2
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    t = mk_geom.grid_tris(rows, cols, wrap=False)
    uv = np.stack([X.ravel(), Y.ravel()], 1)
    return v, t, uv


def holly(center, out, up, size=1.0, leaves=((-1, 35.0), (1, -35.0)), berries=3):
    """A holly sprig: spiky leaves (folded a little along the midrib, thin but solid) and red berries. leaves:
    (side, angle above the horizontal in degrees). Returns [(name, v, t, uv, material)] with materials "holly" and
    "berry"."""
    n, u, s = _basis(out, up)
    c = np.asarray(center, dtype=np.float64)
    out_parts = []
    for k, (side, ang) in enumerate(leaves):
        a = np.radians(ang)
        dirv = mk_geom.normalize(side * np.cos(a) * s + np.sin(a) * u)
        across = mk_geom.normalize(np.cross(n, dirv))
        lv, lt, luv = holly_leaf(size)
        p3 = c + np.outer(lv[:, 0], across) + np.outer(lv[:, 1], dirv) + np.outer(lv[:, 2] + 0.04, n)
        fnz = mk_geom.face_normals(p3, lt) @ n
        if (fnz < 0).mean() > 0.5:
            lt = lt[:, ::-1].copy()
        nv = mk_geom.vertex_normals(p3, lt)
        thick = 0.035 * size
        vs = np.vstack([p3, p3 - nv * thick])
        ts = np.vstack([lt, lt[:, ::-1] + len(p3)])
        rows, cols = 16, 7
        ring = [r * cols for r in range(rows)] + [(rows - 1) * cols + c_ for c_ in range(1, cols)] + \
               [r * cols + cols - 1 for r in range(rows - 2, -1, -1)] + [c_ for c_ in range(cols - 2, 0, -1)]
        rim = []
        m = len(p3)
        for i in range(len(ring)):
            a0, a1 = ring[i], ring[(i + 1) % len(ring)]
            rim += [[a0, a1, a1 + m], [a0, a1 + m, a0 + m]]
        rim = np.array(rim)
        rc = vs[rim].mean(1)
        if ((rc - p3.mean(0)) * mk_geom.face_normals(vs, rim)).sum() < 0:
            rim = rim[:, ::-1]
        ts = np.vstack([ts, rim])
        uv = np.vstack([luv, luv]) + [k * (0.6 * size + 0.3) + 0.3 * size, 0]
        out_parts.append(("leaf%d" % k, vs, ts, uv, "holly"))
    rng = np.random.default_rng(7)
    for k in range(berries):
        ang = 2 * np.pi * k / berries + 0.4
        bc = c + n * (0.22 * size) + 0.2 * size * (np.cos(ang) * s + np.sin(ang) * u)
        bv, bt, buv = sphere(bc, 0.2 * size * (0.92 + 0.16 * rng.random()), 10, 7)
        out_parts.append(("berry%d" % k, bv, bt, buv, "berry"))
    return out_parts


def star(center, normal, up, r_out=1.0, r_in=0.42, points=5, thick=0.25, back=None):
    """A faceted star (raised centre front and back), for the sword's pommel and the hat. Returns v, t, uv."""
    n, u, s = _basis(normal, up)
    c = np.asarray(center, dtype=np.float64)
    back = thick if back is None else back
    ring = []
    for k in range(2 * points):
        a = np.pi * k / points
        r = r_out if k % 2 == 0 else r_in
        ring.append(c + r * (np.sin(a) * s + np.cos(a) * u))
    ring = np.array(ring)
    front_c = c + n * thick
    back_c = c - n * back
    v = np.vstack([ring, front_c, back_c])
    m = len(ring)
    t = []
    for k in range(m):
        j = (k + 1) % m
        t.append([k, j, m])        # front fan
        t.append([j, k, m + 1])    # back fan
    t = np.array(t)
    fn = mk_geom.face_normals(v, t)
    flip = ((v[t].mean(1) - c) * fn).sum(1) < 0
    t[flip] = t[flip][:, ::-1]
    # flat-shaded facets: split vertices per triangle
    vv = v[t].reshape(-1, 3)
    tt = np.arange(len(vv)).reshape(-1, 3)
    loc = vv - c
    uv = np.stack([loc @ s, loc @ u], 1) + r_out
    return vv, tt, uv


def rigid(name, shape, v, t, uv, island, mat, w_row, D_row):
    """A part that moves as a whole with one point of what it is sewn to."""
    p = Part(name, shape, v, t, uv, island, mat, np.repeat(np.asarray(w_row)[None], len(v), 0),
             np.repeat(np.asarray(D_row)[None], len(v), 0))
    return p


def convex_hull_2d(pts):
    """Andrew's monotone chain: the hull's vertices in counter-clockwise order."""
    p = np.unique(np.round(pts, 6), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def hull_radius(px, py, th):
    """Distance from the origin to the convex hull of the points (px, py) along the directions (sin th, cos th)."""
    pts = np.stack([px, py], 1)
    poly = convex_hull_2d(pts)
    d = np.stack([np.sin(th), np.cos(th)], 1)
    best = np.zeros(len(th))
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        # solve a + s e = r d
        den = d[:, 0] * (-e[1]) - d[:, 1] * (-e[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (a[0] * (-e[1]) - a[1] * (-e[0])) / den
            s = (d[:, 0] * a[1] - d[:, 1] * a[0]) / den
        ok = np.isfinite(r) & (r > 0) & (s >= -1e-6) & (s <= 1 + 1e-6)
        best = np.where(ok, np.maximum(best, r), best)
    return best


def smooth_boundary_welded(v, t, iters=8, lam=0.4):
    """mk_geom.smooth_boundary on the welded surface: a texture seam's duplicated vertices are one vertex there, so
    the seam is no boundary and the cut edges are smoothed straight across it (kept fixed, the seam's corners
    dragged the edges next to them into jogs)."""
    import mk_fit
    wv, wt, first, inv = mk_fit.welded(v, t)
    wv = mk_geom.smooth_boundary(wv, wt, iters=iters, lam=lam)
    return wv[inv]