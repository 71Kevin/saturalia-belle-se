"""Yulestar: the Saturalia Belle's one-handed sword (and its scabbard), modelled in the base game's sword frame (the
skeleton's WEAPON node): the blade along +y, its width along x and its flat faces toward +-z. The grip runs round the
origin, where the fist closes: y -3.2..3.96 in vanilla 1H animations (idle, attacks, block; measured on UBE's hands
at the XPMSSE WEAPON node), so the guard starts just above it (GUARD_Y) and the blade above that.
(Before: grip y -10.6..-0.9 under a guard at y 0.25. The hand closed round the guard and the blade's root, and the
grip and the pommel stood out behind the hand.)

- Blade: evergreen crystal cut in seven tiers like a fir tree (each tier flaring out to a point, narrower toward the
  tip), a lens-shaped section with sharp frosted edges ("snow on the branches"), a short trunk above the guard,
  small glowing ornaments set along the middle of both faces and a gold star inlaid near the tip.
- Guard: a candy-cane bar (white enamel with red stripes winding round it) whose ends curl into hooks toward the
  blade, a gold boss with a ruby on both faces.
- Grip: candy-striped spiral wrap between two gold ferrules; pommel: a gold five-pointed star with a ruby.
- Scabbard ("Scb", the base game's name: shown on the hip when the sword is drawn): emerald lacquer with gold throat,
  band and chape, a small gold star on the chape.
Everything is static (one bone, the weapon node); uvs in units (the atlas's density), the candy stripes laid out by
the uv of every candy part (u round the tube in units of CANDY_W, v along it)."""
import numpy as np

import mk_geom
import sb_shapes as S
from mk_parts import Part

GUARD_Y = 5.0                   # the guard bar's middle line: its gold boss starts at y 4.05, above the fist (3.96)
BLADE_Y = (GUARD_Y + 1.05, GUARD_Y + 71.75)
TRUNK = (BLADE_Y[0], BLADE_Y[0] + 3.0, 0.95)    # the trunk: from, to, half width
TIERS = 7
W_BASE, W_TOP = 3.05, 0.85      # half width at the bottom of the first and of the last tier
T_BASE, T_TOP = 0.5, 0.2        # half thickness at the blade's middle line, base and tip
FROST_W = 0.32                  # the frosted edge band (texture)
GRIP = (-4.4, GUARD_Y - 0.9)    # the fist (y -3.2..3.96) and a little more below it, then the ferrule and the pommel
GRIP_R = 0.95                   # the vanilla grips' girth (glass: 2.2 x 3.6): the fist (its fingers reach 0.1-0.4 of
#                                 the axis) closes round it; at 0.64 the fingers stood off it with gaps
PITCH = 2.2                     # the candy stripes' winding along the grip
CANDY_W = 2.0                   # uv width of one turn round any candy tube
SCB_Y = (GUARD_Y + 5.35, GUARD_Y + 72.95)
SCB_BAND = (GUARD_Y + 29.75, GUARD_Y + 31.05)


def tier_bounds():
    """Tier boundaries from the trunk's top to the tip: heights shrinking toward the tip."""
    h = np.array([1.0 * 0.86 ** k for k in range(TIERS)])
    h = h / h.sum() * (BLADE_Y[1] - TRUNK[1])
    return TRUNK[1] + np.concatenate([[0], np.cumsum(h)])


def half_width(y):
    """The fir-tree outline: in each tier the edge runs from narrow (its top) out to a point (its bottom); the trunk
    below; the last tier closes to the tip."""
    y = np.asarray(y, dtype=np.float64)
    b = tier_bounds()
    w = np.full(y.shape, TRUNK[2])
    for k in range(TIERS):
        y0, y1 = b[k], b[k + 1]
        f = (k / max(TIERS - 1, 1))
        wb = W_BASE + (W_TOP - W_BASE) * f
        wt = 0.46 * wb if k < TIERS - 1 else 0.0
        m = (y >= y0) & (y <= y1)
        s = (y[m] - y0) / (y1 - y0)         # 0 at the tier's bottom (wide point), 1 at its top
        # the tier's edge: out to the point at the bottom with a little hook, then a slightly concave run up
        prof = wb + (wt - wb) * (s ** 0.7)
        hook = 0.22 * wb * np.clip(1 - s / 0.09, 0, 1)
        w[m] = prof + hook
    # into the trunk: the first tier's point comes out of the trunk
    m = (y >= b[0]) & (y < b[0] + 0.25)
    w[m] = np.maximum(w[m], TRUNK[2])
    w[y > BLADE_Y[1]] = 0.0
    return w


def blade_rows():
    """Rows along the blade: dense at each tier's point and hook and just below it (the ledge where the tier above
    the narrow top of the one below widens out), sparser along the straight runs. A uniform 0.06 spacing gave
    80,036 triangles, past the 65,535 a Skyrim SE shape can hold (16-bit triangle count)."""
    b = tier_bounds()
    ys = [np.arange(TRUNK[0], b[0], 0.15), [b[0] - 0.02]]
    for k in range(TIERS):
        y0, y1 = b[k], b[k + 1]
        h = y1 - y0
        ys.append(np.linspace(y0, y0 + 0.14 * h, 24, endpoint=False))       # the point and its hook
        ys.append(np.linspace(y0 + 0.14 * h, y1, max(int(0.86 * h / 0.12), 8), endpoint=False))
        if k < TIERS - 1:
            ys.append([y1 - 0.02])                                             # the ledge under the next tier
    ys.append([BLADE_Y[1]])
    return np.unique(np.round(np.concatenate([np.asarray(a, dtype=np.float64) for a in ys]), 5))


def blade_parts():
    ys = blade_rows()
    rows = len(ys)
    cols = 18
    u = np.linspace(-1, 1, cols)
    W = half_width(ys)
    W[ys < TRUNK[1]] = TRUNK[2]
    W[-1] = 0.004
    T = T_BASE + (T_TOP - T_BASE) * (ys - TRUNK[0]) / (BLADE_Y[1] - TRUNK[0])
    T = T * np.clip(W / 0.6, 0.35, 1.0) ** 0.5        # thinner where the tier's edge is narrow
    X = np.outer(W, u)
    Y = np.repeat(ys[:, None], cols, 1)
    lens = np.clip(1 - np.abs(u), 0, 1) ** 0.65
    parts = []
    for side, name in ((1, "blade_f"), (-1, "blade_b")):
        Z = side * np.outer(T, lens)
        v = np.stack([X, Y, Z], -1).reshape(-1, 3)
        t = mk_geom.grid_tris(rows, cols)
        fn = mk_geom.face_normals(v, t)
        if (fn[:, 2] * side).sum() < 0:
            t = t[:, ::-1].copy()
        # the same planar uv on both faces (one texture island serves both)
        uv = np.stack([X.ravel(), Y.ravel()], 1)
        p = Part(name, "YulestarBlade", v, t, uv, "blade", "crystal")
        p.attrs["edge"] = (W[:, None] * (1 - np.abs(u))[None, :]).ravel()   # distance from the edge (frost band)
        parts.append(p)
    # the trunk's sides and the base (closing the blade against the guard)
    return parts


def ornaments():
    """Glowing ornaments along both faces (alternating ruby, gold and emerald) and the gold star near the tip."""
    b = tier_bounds()
    parts = []
    kinds = ("ruby", "pearl", "emerald")
    k = 0
    for i in range(TIERS - 1):
        y = b[i] + 0.35 * (b[i + 1] - b[i])
        T = T_BASE + (T_TOP - T_BASE) * (y - TRUNK[0]) / (BLADE_Y[1] - TRUNK[0])
        for side in (1, -1):
            r = 0.36 - 0.025 * i
            v, t, uv = S.sphere(np.array([0.0, y, side * (T * 0.82)]), r, 12, 8, squash=(1, 1, 0.55))
            parts.append(Part("orn%d_%d" % (i, side > 0), "YulestarGlow", v, t, uv, "patch:" + kinds[k % 3], "gem"))
        k += 1
    y = b[-2] + 0.45 * (b[-1] - b[-2])
    T = T_BASE + (T_TOP - T_BASE) * (y - TRUNK[0]) / (BLADE_Y[1] - TRUNK[0])
    for side in (1, -1):
        v, t, uv = S.star(np.array([0.0, y, side * T * 0.55]), np.array([0, 0, side * 1.0]), np.array([0, 1.0, 0]),
                          r_out=0.62, r_in=0.26, thick=0.16, back=0.05)
        parts.append(Part("tipstar%d" % (side > 0), "YulestarGlow", v, t, uv, "patch:glowgold", "gem"))
    return parts


def candy_tube(name, path, radius, segs=14, ridge=0.05, turns_per_unit=None, caps=(False, False)):
    """A candy-cane tube along a path: two helical ridges (the stripes' relief), uv u round it in CANDY_W per turn,
    v along it; the texture paints the red stripes along the helices."""
    path = np.asarray(path, dtype=np.float64)
    L = S.arc_length(path)
    turns = (L / PITCH) if turns_per_unit is None else L * turns_per_unit
    tw = 2 * np.pi * turns
    radii = np.full(len(path), radius)

    def profile(k, a):
        return 1.0 + (ridge / radius) * np.cos(2 * a)
    v, t, uv, cols = mk_geom.sweep(path, radii, segs, profile=lambda f, a: profile(f, a),
                                   twist=tw * L / max(L[-1], 1e-9), cap_start=caps[0], cap_end=caps[1])
    uv = np.stack([uv[:, 0] * CANDY_W, uv[:, 1]], 1)
    # the stripes' phase rides on u: shift u by the twist so a stripe is a straight line in uv
    return Part(name, "YulestarHilt", v, t, uv, "candy_" + name, "candy")


def guard_parts():
    parts = []
    # the bar: from hook to hook through the middle (y GUARD_Y), the ends curling toward the blade
    for side in (-1, 1):
        a = np.linspace(0, 1, 40)
        straight = np.stack([side * a * 4.6, np.full_like(a, GUARD_Y), np.zeros_like(a)], 1)
        # the hook: a 300-degree curl of radius 1.0 rising toward the blade
        th = np.linspace(0, 1.65 * np.pi, 46)
        cx, cy = side * 4.6, GUARD_Y + 1.0
        hook = np.stack([cx + side * np.sin(th) * 1.0, cy - np.cos(th) * 1.0, np.zeros_like(th)], 1)
        path = np.vstack([straight, hook[1:]])
        path = mk_geom.resample_polyline(path, 120)
        rad = 0.42
        p = candy_tube("guard%d" % (side > 0), path, rad, 14, 0.04, caps=(False, True))
        parts.append(p)
    # the gold boss with a ruby on both faces
    for side in (1, -1):
        v, t, uv = S.sphere(np.array([0.0, GUARD_Y, 0.0]), 1.0, 20, 12, squash=(1.05, 0.95, 0.62))
        parts.append(Part("boss%d" % (side > 0), "YulestarHilt", v, t, uv, "patch:gold", "gold"))
        break
    for side in (1, -1):
        v, t, uv = S.sphere(np.array([0.0, GUARD_Y, side * 0.6]), 0.42, 14, 9, squash=(1, 1, 0.5))
        parts.append(Part("bossruby%d" % (side > 0), "YulestarGlow", v, t, uv, "patch:ruby", "gem"))
    return parts


def grip_parts():
    parts = []
    path = np.stack([np.zeros(60), np.linspace(GRIP[0], GRIP[1], 60), np.zeros(60)], 1)
    parts.append(candy_tube("grip", path, GRIP_R, 16, 0.06))
    for y0, y1, r in ((GRIP[1] - 0.15, GRIP[1] + 0.7, GRIP_R + 0.14), (GRIP[0] - 0.7, GRIP[0] + 0.15, GRIP_R + 0.16)):
        pth = np.stack([np.zeros(8), np.linspace(y0, y1, 8), np.zeros(8)], 1)
        prof = r * (1.0 - 0.18 * np.abs(np.linspace(-1, 1, 8)) ** 2)
        v, t, uv, _ = mk_geom.sweep(pth, prof, 18, cap_start=True, cap_end=True)
        parts.append(Part("ferrule%.0f" % y0, "YulestarHilt", v, t, uv * [3.0, 1.0], "patch:gold", "gold"))
    # the pommel star (its faces toward +-z, like the blade) with a ruby
    c = np.array([0.0, GRIP[0] - 2.15, 0.0])
    v, t, uv = S.star(c, np.array([0, 0, 1.0]), np.array([0, -1.0, 0]), r_out=1.75, r_in=0.75, thick=0.55, back=0.55)
    parts.append(Part("pommel", "YulestarHilt", v, t, uv, "pommel", "gold"))
    for side in (1, -1):
        rv, rt, ruv = S.sphere(c + np.array([0, 0, side * 0.5]), 0.34, 12, 8, squash=(1, 1, 0.55))
        parts.append(Part("pommelruby%d" % (side > 0), "YulestarGlow", rv, rt, ruv, "patch:ruby", "gem"))
    return parts


def scabbard_parts():
    """The scabbard round the blade: a flattened tapering tube a little wider than the blade's widest tier, open at
    the throat, closed at the chape; gold fittings. One shape ("Scb")."""
    rows = 120
    ys = np.linspace(SCB_Y[0], SCB_Y[1], rows)
    k = (ys - SCB_Y[0]) / (SCB_Y[1] - SCB_Y[0])
    hw = (W_BASE + 0.45) * (1 - k) + 0.55 * k
    hw = np.maximum(hw, 0.55)
    ht = 0.95 * (1 - k) + 0.45 * k
    seg = 28
    a = np.linspace(0, 2 * np.pi, seg + 1)
    ring = []
    for i in range(rows):
        # a rounded lozenge section
        x = hw[i] * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.7
        z = ht[i] * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.85
        ring.append(np.stack([x, np.full_like(a, ys[i]), z], 1))
    v = np.concatenate(ring)
    t = mk_geom.grid_tris(rows, seg + 1)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.stack([np.zeros(rows), ys, np.zeros(rows)], 1),
                                                                axis=0), axis=1))])
    per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring[rows // 3], axis=0), axis=1))])
    uv = np.stack([np.tile(per, rows), np.repeat(L, seg + 1)], 1)
    # close the tip
    tip = len(v)
    v = np.vstack([v, [0.0, SCB_Y[1] + 0.35, 0.0]])
    uv = np.vstack([uv, [per[-1] * 0.5, L[-1] + 0.3]])
    base = (rows - 1) * (seg + 1)
    cap = np.array([[base + i, base + i + 1, tip] for i in range(seg)])
    t = np.vstack([t, cap])
    if (mk_geom.face_normals(v, t) * (v[t].mean(1) - np.c_[np.zeros(len(t)), v[t].mean(1)[:, 1],
                                                            np.zeros(len(t))])).sum() < 0:
        t = t[:, ::-1].copy()
    parts = [Part("scabbard", "Scb", v, t, uv, "scabbard", "lacquer")]
    # gold fittings: throat, band, chape (sleeves a little proud of the lacquer)
    for name, y0, y1 in (("throat", SCB_Y[0] - 0.05, SCB_Y[0] + 2.4), ("band",) + SCB_BAND,
                         ("chape", SCB_Y[1] - 6.0, SCB_Y[1] + 0.4)):
        sel = (ys >= y0) & (ys <= y1)
        idx = np.nonzero(sel)[0]
        if len(idx) < 2:
            continue
        rr = []
        for i in idx:
            x = (hw[i] + 0.09) * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.7
            z = (ht[i] + 0.09) * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.85
            rr.append(np.stack([x, np.full_like(a, ys[i]), z], 1))
        fv = np.concatenate(rr)
        ft = mk_geom.grid_tris(len(idx), seg + 1)
        if name == "chape":
            tipv = len(fv)
            fv = np.vstack([fv, [0.0, SCB_Y[1] + 0.48, 0.0]])
            last = (len(idx) - 1) * (seg + 1)
            ft = np.vstack([ft, np.array([[last + i, last + i + 1, tipv] for i in range(seg)])])
        if (mk_geom.face_normals(fv, ft) * (fv[ft].mean(1) - np.c_[np.zeros(len(ft)), fv[ft].mean(1)[:, 1],
                                                                    np.zeros(len(ft))])).sum() < 0:
            ft = ft[:, ::-1].copy()
        fuv = np.stack([np.tile(per, len(idx))[:len(fv)] if name != "chape" else
                        np.concatenate([np.tile(per, len(idx)), [0.0]]), np.zeros(len(fv))], 1)
        parts.append(Part("scb_" + name, "Scb", fv, ft, fuv * 0.5, "patch:gold", "gold"))
    # a small gold star on the chape, both faces
    for side in (1, -1):
        yc = SCB_Y[1] - 3.2
        kk = (yc - SCB_Y[0]) / (SCB_Y[1] - SCB_Y[0])
        z0 = (0.95 * (1 - kk) + 0.45 * kk + 0.1) * side
        sv, st, suv = S.star(np.array([0.0, yc, z0]), np.array([0, 0, side * 1.0]), np.array([0, 1.0, 0]),
                             r_out=0.55, r_in=0.23, thick=0.1, back=0.04)
        parts.append(Part("scb_star%d" % (side > 0), "Scb", sv, st, suv, "patch:gold", "gold"))
    return parts


def build(body=None, proxy=None, log=print):
    parts = blade_parts() + ornaments() + guard_parts() + grip_parts()
    scb = scabbard_parts()
    for p in parts + scb:          # static: no bones, no slider data
        p.bones, p.sliders = [], []
        p.w = np.zeros((len(p.v), 0))
        p.D = None
    log("yulestar: %d parts, scabbard %d" % (len(parts), len(scb)))
    return {"parts": parts + scb}
