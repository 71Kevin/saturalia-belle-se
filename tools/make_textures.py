"""Paints the Saturalia Belle texture atlases and writes the 8K, 4K and 2K texture sets (no PBR).

  python tools/make_textures.py <work> <out_textures> [outfit|sword ...] [--sets 8K,4K,2K]

For each atlas (outfit: SaturaliaBelle, sword: Yulestar) the painting is done once at full size from the mesh
manifest (islands, materials, baked ambient occlusion) and reduced for 4K and 2K:
  <stem>.dds diffuse (alpha: the fur shells' strands), <stem>_n.dds normal + specular in alpha,
  <stem>_m.dds environment mask, <stem>_g.dds glow (the sword)
Everything is painted procedurally; no texture comes from another mod."""
import os
import pickle
import struct
import subprocess
import sys
import time

import cv2
import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TOOLS, "lib"))
import mk_paths  # noqa: E402

TEXCONV = mk_paths.get("texconv")    # tools/paths.local.json or MK_TEXCONV, else texconv on PATH
SETS = (("8K", 0), ("4K", 1), ("2K", 2))
F = np.float32
MARGIN = 12
AO_FACTOR = 4
t0 = time.time()

VELVET = (128, 14, 28)
VELVET_DEEP = (70, 5, 14)
VELVET_SHEEN = (176, 38, 56)
FUR = (240, 238, 233)
SATIN = (10, 88, 56)
SATIN_SHEEN = (70, 168, 118)
THREAD = (222, 178, 92)
LACE = (246, 243, 236)
GOLD = (214, 168, 78)
PATENT = (240, 238, 235)        # the flats' white patent leather (a touch warmer than paper white, like the fur)
SOLE_RED = (150, 14, 28)        # their lacquered soles
CANDY_W = 2.0           # piece_sword.CANDY_W
PITCH = 2.2             # piece_sword.PITCH


def log(msg):
    print("[%6.1fs] %s" % (time.time() - t0, msg), flush=True)


def rgb(c):
    return np.array(c, dtype=F) / 255.0


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fract(x):
    return x - np.floor(x)


class Ctx:
    def __init__(self, U, V, mask, dist, ao, seed, scale, key):
        self.h, self.w = mask.shape
        self.U, self.V = U, V
        self.X, self.Y = U * F(scale), V * F(scale)
        self.mask, self.dist, self.ao = mask, dist, ao
        self.seed, self.scale, self.key = seed, scale, key
        self.env = None
        self.alpha = None
        self.glow = None
        self.attr = {}


def value_noise(c, rng, cx, cy):
    gx = (c.X - c.X.min()) / F(cx)
    gy = (c.Y - c.Y.min()) / F(cy)
    gw, gh = int(gx.max()) + 2, int(gy.max()) + 2
    g = rng.standard_normal((gh + 1, gw + 1)).astype(F)
    xi = np.floor(gx)
    fx = gx - xi
    xi = xi.astype(np.int64)
    yi = np.floor(gy)
    fy = gy - yi
    yi = yi.astype(np.int64)
    fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = g[yi, xi] + (g[yi, xi + 1] - g[yi, xi]) * fx
    b = g[yi + 1, xi] + (g[yi + 1, xi + 1] - g[yi + 1, xi]) * fx
    return a + (b - a) * fy


def noise(c, seed, cell, octaves=4, gain=0.5, su=1.0, sv=1.0):
    rng = np.random.default_rng(seed)
    out = np.zeros((c.h, c.w), F)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        out += F(amp) * value_noise(c, rng, max(cell * su, 1.0), max(cell * sv, 1.0))
        total += amp
        amp *= gain
        cell /= 2
    return out * F(1.4 / total)


def dots(c, cell_px, radius_px, seed):
    """Random dots (strand tips, sparkles): 1 inside, 0 outside, soft-edged."""
    rng = np.random.default_rng(seed)
    n = max(1, int(c.h * c.w / (cell_px * cell_px)))
    img = np.full((c.h, c.w), 255, np.uint8)
    img[rng.integers(0, c.h, n), rng.integers(0, c.w, n)] = 0
    d = cv2.distanceTransform(img, cv2.DIST_L2, 3)
    return smoothstep(radius_px, radius_px * 0.4, d)


def full(c, v):
    return np.full((c.h, c.w), v, F)


def row_extent(c):
    """For every pixel row of the island: distance (units) to the island's left and right edge on that row (the
    stockings' back seam, the blade's two edges), and the row's half width."""
    m = c.mask > 0
    h, w = m.shape
    cols = np.arange(w, dtype=F)[None, :]
    any_ = m.any(1)
    left = np.where(any_, np.argmax(m, 1), 0).astype(F)[:, None]
    right = np.where(any_, w - 1 - np.argmax(m[:, ::-1], 1), 0).astype(F)[:, None]
    dl = (cols - left) / F(c.scale)
    dr = (right - cols) / F(c.scale)
    half = (right - left) / F(2 * c.scale)
    return dl, dr, np.broadcast_to(half, m.shape)


# ------------------------------------------------------------------ embroidery
def snowflake_mask(du, dv, size):
    """A six-armed snowflake (arms with two pairs of side branches and a small hexagon at the middle), as a soft
    mask in local units."""
    r = np.hypot(du, dv) / size
    a = np.arctan2(dv, du)
    m = np.zeros_like(r)
    for k in range(6):
        ang = k * np.pi / 3
        ca, sa = np.cos(ang), np.sin(ang)
        x = (du * ca + dv * sa) / size          # along the arm
        y = (-du * sa + dv * ca) / size         # across it
        arm = smoothstep(0.055, 0.02, np.abs(y)) * (x > 0) * smoothstep(1.0, 0.96, x)
        m = np.maximum(m, arm)
        for x0, ln in ((0.45, 0.32), (0.72, 0.22)):
            for sg in (1, -1):
                bx = x - x0
                # branch at 60 degrees from the arm
                t = (bx * 0.5 + sg * y * 0.866)
                perp = np.abs(-bx * 0.866 * sg + y * 0.5)
                br = smoothstep(0.05, 0.018, perp) * (t > 0) * smoothstep(ln, ln - 0.04, t)
                m = np.maximum(m, br)
    hexa = smoothstep(0.2, 0.17, r * (np.cos(np.pi / 6) / np.maximum(np.cos(np.mod(a, np.pi / 3) - np.pi / 6),
                                                                      1e-3)))
    ring = hexa * (1 - smoothstep(0.12, 0.09, r))
    return np.clip(np.maximum(m, ring), 0, 1)


def scatter(c, spacing, seed, margin=0.6):
    """Positions (u, v) spread over the island's area at about `spacing` units apart (jittered grid), inside the
    island and `margin` away from its edges."""
    rng = np.random.default_rng(seed)
    m = c.mask > 0
    if not m.any():
        return []
    u0, u1 = float(c.U[m].min()), float(c.U[m].max())
    v0, v1 = float(c.V[m].min()), float(c.V[m].max())
    out = []
    for i, uu in enumerate(np.arange(u0 + spacing * 0.5, u1, spacing)):
        for vv in np.arange(v0 + spacing * 0.5 + (spacing * 0.5 if i % 2 else 0), v1, spacing):
            pu = uu + rng.uniform(-0.3, 0.3) * spacing
            pv = vv + rng.uniform(-0.3, 0.3) * spacing
            out.append((pu, pv))
    # keep the ones well inside
    keep = []
    for pu, pv in out:
        d = (c.U - F(pu)) ** 2 + (c.V - F(pv)) ** 2
        k = np.unravel_index(np.argmin(d), d.shape)
        if m[k] and c.dist[k] > margin and d[k] < (2.0 / c.scale) ** 2 * 4:
            keep.append((pu, pv))
    return keep


def stitch(c, color, height, spec, mask, col, relief=0.005, spec_v=0.5, env=0.35):
    """Thread worked over the cloth: colour, a little relief, the thread's twist as a fine diagonal ripple."""
    m = np.clip(mask, 0, 1)
    tw = 0.5 + 0.5 * np.sin(F(2 * np.pi) * (c.U - c.V) / F(0.035))
    tcol = rgb(col)[None, None] * (0.82 + 0.18 * tw[..., None])
    color = color * (1 - m[..., None]) + tcol * m[..., None]
    height = height + relief * m * (0.7 + 0.3 * tw)
    spec = spec * (1 - m) + spec_v * m
    if c.env is not None:
        c.env = c.env * (1 - m) + env * m
    return color, height, spec


def embroider_island(c, color, height, spec, spacing=6.5, size=0.95):
    """Gold-thread snowflakes of a few sizes over the velvet. (Embroidered holly sprigs, in green and red thread and
    then in gold, read as stains or as little bows at a distance: the holly is on the outfit as 3D sprigs instead.)"""
    pts = scatter(c, spacing, c.seed + 101)
    for k, (pu, pv) in enumerate(pts):
        du = c.U - F(pu)
        dv = c.V - F(pv)
        near = (np.abs(du) < size * 1.3) & (np.abs(dv) < size * 1.3)
        if not near.any():
            continue
        ys, xs = np.nonzero(near)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sl = (slice(y0, y1), slice(x0, x1))
        sm = snowflake_mask(du[sl], dv[sl], size * (0.8 + 0.4 * ((k * 37) % 7) / 6))
        full_m = np.zeros_like(c.U)
        full_m[sl] = sm * (c.mask[sl] > 0)
        color, height, spec = stitch(c, color, height, spec, full_m, THREAD, 0.005, 0.6, 0.6)
    return color, height, spec


# ------------------------------------------------------------------ materials
def velvet(c):
    pile = noise(c, c.seed, 0.05 * c.scale, octaves=2)
    crush = noise(c, c.seed + 1, 2.2 * c.scale, octaves=3)
    crush2 = noise(c, c.seed + 2, 0.7 * c.scale, octaves=2, su=1.8, sv=0.6)
    # the crushed velvet's light and dark: kept soft (stronger, the large dark patches read as stains on the cloth)
    k = np.clip(0.5 + 0.2 * crush + 0.1 * crush2, 0, 1)
    color = (rgb(VELVET_DEEP)[None, None] * (1 - k[..., None]) + rgb(VELVET_SHEEN)[None, None] * k[..., None])
    color = color * 0.45 + rgb(VELVET)[None, None] * 0.55
    color = color * (0.97 + 0.05 * pile[..., None])
    height = 0.0016 * pile + 0.0012 * crush2
    spec = (0.32 + 0.16 * k) * (0.9 + 0.1 * pile)
    c.env = full(c, 0.0)
    # plain velvet on the stockings: no embroidery, and no seam line down the back (a long straight line over the knee
    # bends with it in every stride; 1.0 had a gold back seam)
    if not c.key.startswith("stocking"):
        color, height, spec = embroider_island(c, color, height, spec)
    return color, height, spec


def lining(c):
    color = rgb((92, 8, 20))[None, None] * (1 + 0.05 * noise(c, c.seed, 1.0 * c.scale)[..., None])
    c.env = full(c, 0.0)
    return color, full(c, 0.0), full(c, 0.45)


def lace(c):
    """White lace appliqued on the velvet along the briefs' edges (U = arc length, V = distance from the edge):
    a scalloped edge, a band of floral rosettes and an open mesh showing the velvet."""
    color, height, spec = velvet(c)
    v = np.maximum(c.V, F(0))
    sc = np.abs(fract(c.U / F(0.42)) - 0.5) * 2              # scallops along the edge
    scallop = smoothstep(0.02, 0.0, v - (0.06 + 0.07 * (1 - sc ** 2)))
    mesh_u = np.abs(fract((c.U + c.V) / F(0.075)) - 0.5)
    mesh_v = np.abs(fract((c.U - c.V) / F(0.075)) - 0.5)
    mesh = np.maximum(smoothstep(0.08, 0.03, mesh_u), smoothstep(0.08, 0.03, mesh_v))
    ros_u = fract(c.U / F(0.42)) - 0.5
    ros_v = (v - 0.27) / 0.42
    rr = np.hypot(ros_u, ros_v * 0.42 / 0.3)
    petal = smoothstep(0.24, 0.2, rr) * (0.6 + 0.4 * np.cos(np.arctan2(ros_v, ros_u) * 5)) + smoothstep(0.06, 0.03, rr)
    band = smoothstep(0.47, 0.43, v)
    lacem = np.clip(np.maximum(scallop, np.maximum(mesh * 0.75, petal)) * band, 0, 1)
    color = color * (1 - lacem[..., None]) + rgb(LACE)[None, None] * (0.86 + 0.14 * lacem[..., None]) * lacem[..., None]
    height = height + 0.004 * lacem
    spec = spec * (1 - lacem) + 0.25 * lacem
    return color, height, spec


def fur(c):
    """The fur roll: soft white, the strands combed round the roll (along U), a little shadow at the base."""
    strands = noise(c, c.seed, 0.06 * c.scale, octaves=2, su=0.35, sv=2.2)
    clump = noise(c, c.seed + 1, 0.4 * c.scale, octaves=2)
    color = rgb(FUR)[None, None] * (0.86 + 0.08 * strands[..., None] + 0.06 * clump[..., None])
    height = 0.006 * strands + 0.006 * clump
    spec = 0.12 + 0.05 * strands
    c.env = full(c, 0.0)
    return color, height, spec


def furshell(c):
    """A fur shell: strand tips as dots (alpha), denser on the inner shell, sparser and finer on the outer."""
    shell = 2 if c.key.endswith("_s2") else 1
    cell = (0.11 if shell == 1 else 0.15) * c.scale
    rad = max(1.2, (0.055 if shell == 1 else 0.04) * c.scale)
    a = np.maximum(dots(c, cell, rad, c.seed), dots(c, cell * 1.3, rad * 0.8, c.seed + 7))
    clump = noise(c, c.seed + 1, 0.5 * c.scale, octaves=2)
    a = np.clip(a * (0.75 + 0.35 * clump), 0, 1)
    color = rgb(FUR)[None, None] * (0.9 - 0.06 * (2 - shell) + 0.06 * clump[..., None])
    c.alpha = a.astype(F)
    c.env = full(c, 0.0)
    return color, 0.004 * a, 0.08 + 0.04 * a


def satin(c):
    """Emerald satin: a soft sheen across the ribbon (U) and a fine weave along it."""
    across = 0.5 + 0.5 * np.cos(F(2 * np.pi) * c.U / F(0.62))
    weave = 0.5 + 0.5 * np.sin(F(2 * np.pi) * c.V / F(0.03))
    k = np.clip(0.25 + 0.6 * across ** 2, 0, 1)
    color = rgb(SATIN)[None, None] * (1 - k[..., None] * 0.6) + rgb(SATIN_SHEEN)[None, None] * (k[..., None] * 0.6)
    color = color * (0.96 + 0.04 * weave[..., None])
    c.env = full(c, 0.05)
    return color, 0.0008 * weave, 0.55 + 0.3 * k


def patent(c):
    """White patent leather: smooth, a faint mottle; its gloss is the shader's (specular and environment mask high)."""
    mott = noise(c, c.seed, 1.8 * c.scale, octaves=2)
    color = rgb(PATENT)[None, None] * (0.985 + 0.015 * mott[..., None])
    c.env = full(c, 0.4)
    return color, full(c, 0.0), full(c, 0.92)


def gold_base(c):
    mott = noise(c, c.seed, 1.4 * c.scale)
    brush = noise(c, c.seed + 1, 0.4 * c.scale, octaves=2, su=4.0, sv=0.1)
    color = rgb(GOLD)[None, None] * (1 + 0.06 * mott[..., None] + 0.03 * brush[..., None])
    c.env = full(c, 0.9)
    return color, 0.0012 * brush, full(c, 0.75)


def candy(c):
    """White enamel with two red stripes winding round the tube (U across one turn = CANDY_W, V along, pitch
    PITCH), the stripes on the tube's raised ridges."""
    ph = 2 * (c.U / F(CANDY_W) + c.V / F(PITCH))
    s = 0.5 + 0.5 * np.cos(F(2 * np.pi) * ph)
    red = smoothstep(0.42, 0.62, s)
    thin = smoothstep(0.06, 0.0, np.abs(s - 0.32))           # a fine red line beside each stripe
    m = np.clip(red + 0.8 * thin, 0, 1)
    enamel = rgb((246, 242, 236))
    stripe = rgb((196, 18, 30))
    color = enamel[None, None] * (1 - m[..., None]) + stripe[None, None] * m[..., None]
    color = color * (0.97 + 0.03 * noise(c, c.seed, 0.6 * c.scale)[..., None])
    c.env = full(c, 0.35)
    return color, 0.002 * red, 0.7 + 0.1 * red


def crystal(c):
    """Yulestar's blade (U = across, from its middle line; V = along): evergreen crystal, deep at the middle and
    clearer toward the edges, facets inside, a frosted white band along the serrated edges and a gold line down the
    middle studded with tiny gold dots."""
    dl, dr, half = row_extent(c)
    edge = np.minimum(dl, dr)
    across = np.clip(1 - edge / np.maximum(half, 1e-3), 0, 1)        # 0 at the middle, 1 at the edge
    import cv2 as _cv2
    rng = np.random.default_rng(c.seed)
    n = max(1, int(c.h * c.w / (0.9 * c.scale) ** 2))
    img = np.ones((c.h, c.w), np.uint8)
    img[rng.integers(0, c.h, n), rng.integers(0, c.w, n)] = 0
    _, lab = _cv2.distanceTransformWithLabels(img, _cv2.DIST_L2, 5, labelType=_cv2.DIST_LABEL_PIXEL)
    facet = (np.sin(lab.astype(F) * F(12.9898)) * F(43758.5453)) % 1.0
    deep = rgb((6, 54, 30))
    clear = rgb((40, 150, 88))
    k = np.clip(across ** 1.3 * 0.8 + 0.2 * facet, 0, 1)
    color = deep[None, None] * (1 - k[..., None]) + clear[None, None] * k[..., None]
    height = 0.004 * facet
    spec = 0.8 + 0.15 * facet
    c.env = 0.65 + 0.15 * facet
    frost = smoothstep(0.34, 0.2, edge) * (0.75 + 0.25 * noise(c, c.seed + 3, 0.15 * c.scale))
    sparkle = dots(c, 0.25 * c.scale, max(1.0, 0.025 * c.scale), c.seed + 9) * frost
    fcol = rgb((232, 244, 248))
    color = color * (1 - frost[..., None]) + fcol[None, None] * frost[..., None]
    color = np.clip(color + sparkle[..., None] * 0.25, 0, 1)
    height = height * (1 - frost) + 0.006 * frost * noise(c, c.seed + 4, 0.06 * c.scale, octaves=2)
    spec = spec * (1 - frost) + (0.35 + 0.6 * sparkle) * frost
    c.env = c.env * (1 - frost) + 0.15 * frost
    # the gold line down the middle and its dots
    line = smoothstep(0.07, 0.04, np.abs(c.U))
    dotsg = smoothstep(0.12, 0.08, np.hypot(c.U, (fract(c.V / F(2.4)) - 0.5) * 2.4))
    g = np.clip(line + dotsg, 0, 1) * (1 - frost)
    color = color * (1 - g[..., None]) + rgb(GOLD)[None, None] * g[..., None]
    height = height + 0.004 * g
    spec = spec * (1 - g) + 0.8 * g
    c.env = c.env * (1 - g) + 0.9 * g
    return color, height, spec


def lacquer(c):
    """The scabbard: emerald lacquer with a painted gold holly vine winding down it."""
    base = rgb((10, 66, 42))
    color = base[None, None] * (0.95 + 0.07 * noise(c, c.seed, 1.5 * c.scale)[..., None])
    u0 = float(c.U[c.mask > 0].mean()) if (c.mask > 0).any() else 0.0
    vine_u = F(u0) + F(1.2) * np.sin(c.V / F(3.2))
    vine = smoothstep(0.08, 0.04, np.abs(c.U - vine_u))
    leaf_c = fract(c.V / F(3.2) / F(np.pi))
    leaves = smoothstep(0.32, 0.25, np.hypot((c.U - vine_u - 0.35) / 0.6, (leaf_c - 0.5) * 3.2 / 0.6)) + \
        smoothstep(0.32, 0.25, np.hypot((c.U - vine_u + 0.35) / 0.6, (fract(leaf_c + 0.5) - 0.5) * 3.2 / 0.6))
    g = np.clip(vine + leaves, 0, 1)
    color = color * (1 - g[..., None]) + rgb(GOLD)[None, None] * g[..., None]
    c.env = 0.3 * (1 - g) + 0.85 * g
    return color, 0.002 * g, 0.65 + 0.2 * g


MATERIALS = {"velvet": velvet, "lining": lining, "edge": velvet, "lace": lace, "fur": fur, "furshell": furshell,
             "satin": satin, "patent": patent, "gold": gold_base, "candy": candy, "crystal": crystal,
             "lacquer": lacquer}

# uniform patches: colour, specular, variation, environment
PATCHES = {
    "patch:lining": ((92, 8, 20), 0.45, 0.04, 0.0),
    "patch:edge": ((104, 10, 24), 0.4, 0.04, 0.0),
    "patch:gold": ((214, 168, 78), 0.8, 0.05, 0.9),
    "patch:bellinside": ((26, 18, 8), 0.2, 0.05, 0.1),
    "patch:holly": ((18, 74, 40), 0.75, 0.06, 0.25),
    "patch:berry": ((176, 12, 24), 0.9, 0.05, 0.35),
    "patch:sole": (SOLE_RED, 0.85, 0.04, 0.0),
    "patch:patent": (PATENT, 0.92, 0.015, 0.4),
    "patch:ruby": ((190, 18, 36), 0.95, 0.04, 0.5),
    "patch:pearl": ((236, 232, 224), 0.9, 0.04, 0.5),
    "patch:emerald": ((20, 150, 80), 0.95, 0.04, 0.5),
    "patch:glowgold": ((240, 200, 110), 0.9, 0.04, 0.8),
}
GLOW = {"patch:ruby": (255, 70, 80), "patch:pearl": (255, 248, 232), "patch:emerald": (110, 255, 160),
        "patch:glowgold": (255, 214, 130)}


def normals(height, scale):
    hp = np.pad(height, 1, mode="edge")
    nx = (hp[1:-1, :-2] - hp[1:-1, 2:]) * F(scale * 0.5)
    ny = (hp[:-2, 1:-1] - hp[2:, 1:-1]) * F(scale * 0.5)
    inv = 1 / np.sqrt(nx * nx + ny * ny + 1)
    return np.stack([nx * inv, ny * inv, inv], -1)


def to_u8(x):
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def rasterize_ids(parts, keys, size):
    ids = np.full((size, size), 255, np.uint8)
    index = {k: i for i, k in enumerate(keys)}
    for p in parts:
        if p["island"] not in index:
            continue
        val = index[p["island"]]
        for tri in np.round(p["uv"][p["t"]] * 4).astype(np.int32):
            cv2.fillConvexPoly(ids, tri, val, cv2.LINE_8, 2)
    return ids


def ao_map(parts, size):
    s = size // AO_FACTOR
    acc = np.zeros((s, s), F)
    cnt = np.zeros((s, s), F)
    for p in parts:
        ao = p["attrs"].get("ao")
        if ao is None:
            continue
        tris = np.round(p["uv"][p["t"]] / AO_FACTOR * 4).astype(np.int32)
        vals = ao[p["t"]].mean(1)
        tmp = np.zeros((s, s), F)
        hit = np.zeros((s, s), F)
        for tri, val in zip(tris, vals):
            cv2.fillConvexPoly(tmp, tri, float(val), cv2.LINE_8, 2)
            cv2.fillConvexPoly(hit, tri, 1.0, cv2.LINE_8, 2)
        acc += tmp * hit
        cnt += hit
    known = (cnt > 0).astype(F)
    acc = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0).astype(F)
    wgt = cv2.GaussianBlur(known, (0, 0), 1.5)
    out = cv2.GaussianBlur(acc * known, (0, 0), 1.5) / np.maximum(wgt, 1e-4)
    out[wgt < 1e-3] = 1.0
    return np.clip(out, 0, 1)


def ao_region(ao, x0, y0, x1, y1):
    qx0, qy0 = x0 // AO_FACTOR, y0 // AO_FACTOR
    qx1, qy1 = -(-x1 // AO_FACTOR), -(-y1 // AO_FACTOR)
    q = ao[qy0:qy1, qx0:qx1]
    up = cv2.resize(q, ((qx1 - qx0) * AO_FACTOR, (qy1 - qy0) * AO_FACTOR), interpolation=cv2.INTER_LINEAR)
    return up[y0 - qy0 * AO_FACTOR:y1 - qy0 * AO_FACTOR, x0 - qx0 * AO_FACTOR:x1 - qx0 * AO_FACTOR]


def region(isl, size):
    return (max(0, isl["x"] - MARGIN), max(0, isl["y"] - MARGIN),
            min(size, isl["x"] + isl["w"] + MARGIN), min(size, isl["y"] + isl["h"] + MARGIN))


def paint_island(key, isl, mat, ids, idx, ao, size):
    x0, y0, x1, y1 = region(isl, size)
    h, w = y1 - y0, x1 - x0
    scale = isl["scale"]
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    lx, ly = xx + F(x0 - isl["x"]), yy + F(y0 - isl["y"])
    if isl["rot"]:
        lx, ly = F(isl["ext_u"]) - ly, lx
    U = F(isl["origin"][0]) + lx / F(scale)
    V = F(isl["origin"][1]) + ly / F(scale)
    mask = (ids[y0:y1, x0:x1] == idx).astype(np.uint8)
    a = ao_region(ao, x0, y0, x1, y1)
    if isl["rot"]:
        U, V, mask, a = (np.ascontiguousarray(np.rot90(x, -1)) for x in (U, V, mask, a))
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / F(scale)
    seed = 1009 + 7919 * (sum(map(ord, key)) % 997)
    c = Ctx(U, V, mask, dist, a, seed, scale, key)
    color, height, spec = MATERIALS.get(mat, velvet)(c)
    lo = 0.6 if mat not in ("furshell", "crystal") else 0.85
    color = color * (lo + (1 - lo) * a)[..., None]
    spec = spec * (0.45 + 0.55 * a)
    env = c.env if c.env is not None else full(c, 0.0)
    env = env * np.ones_like(spec)
    alpha = c.alpha * np.ones_like(spec) if c.alpha is not None else None
    outs = [color, height, spec, env]
    if isl["rot"]:
        outs = [np.ascontiguousarray(np.rot90(x, 1)) for x in outs]
        if alpha is not None:
            alpha = np.ascontiguousarray(np.rot90(alpha, 1))
    color, height, spec, env = outs
    nrm = normals(height, scale)
    return (x0, y0, x1, y1), to_u8(color), to_u8(nrm * 0.5 + 0.5), to_u8(spec), to_u8(env), \
        (to_u8(alpha) if alpha is not None else None)


def paint_patch(key, isl, size):
    x0, y0, x1, y1 = region(isl, size)
    h, w = y1 - y0, x1 - x0
    col, spec_v, var, env_v = PATCHES.get(key, ((128, 128, 128), 0.2, 0.05, 0.0))
    seed = 31 + sum(map(ord, key))
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    c = Ctx(xx, yy, np.ones((h, w), np.uint8), None, None, seed, 1.0, key)
    low = noise(c, seed, 48.0)
    fine = noise(c, seed + 1, 6.0, octaves=2)
    color = rgb(col)[None, None] * (1 + var * low[..., None] + 0.4 * var * fine[..., None])
    spec = np.full((h, w), spec_v, F) * (1 + 0.15 * low)
    nrm = np.zeros((h, w, 3), F)
    nrm[..., 2] = 1
    return (x0, y0, x1, y1), to_u8(color), to_u8(nrm * 0.5 + 0.5), to_u8(spec), \
        np.full((h, w), int(env_v * 255), np.uint8)


def write_bgra_dds(path, levels):
    h, w = levels[0].shape[:2]
    header = bytearray(128)
    struct.pack_into("<4sIIIIIII", header, 0, b"DDS ", 124, 0x2100F, h, w, w * 4, 0, len(levels))
    struct.pack_into("<IIIIIIII", header, 76, 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    struct.pack_into("<I", header, 108, 0x401008)
    with open(path, "wb") as fh:
        fh.write(header)
        for lvl in levels:
            fh.write(np.ascontiguousarray(lvl[..., [2, 1, 0, 3]]).tobytes())


def read_bgra_dds(path):
    raw = np.fromfile(path, np.uint8)
    h, w = struct.unpack_from("<II", raw, 12)
    count = struct.unpack_from("<I", raw, 28)[0]
    levels, pos = [], 128
    for i in range(count):
        hh, ww = max(h >> i, 1), max(w >> i, 1)
        levels.append(raw[pos:pos + hh * ww * 4].reshape(hh, ww, 4)[..., [2, 1, 0, 3]])
        pos += hh * ww * 4
    return levels


def normal_levels(nrm, alpha):
    """Mip chain for a normal map: averaged then renormalised (keeps the detail from turning flat or noisy)."""
    levels = [np.dstack([nrm, alpha])]
    cur = levels[0]
    while cur.shape[0] > 1:
        hh, ww = cur.shape[0] // 2, cur.shape[1] // 2
        nxt = np.empty((hh, ww, 4), np.uint8)
        for r in range(0, hh, 512):
            r1 = min(hh, r + 512)
            blk = cur[2 * r:2 * r1].astype(F) / 255
            blk = blk.reshape(r1 - r, 2, ww, 2, 4).mean(axis=(1, 3))
            n = blk[..., :3] * 2 - 1
            n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
            nxt[r:r1, :, :3] = to_u8(n * 0.5 + 0.5)
            nxt[r:r1, :, 3] = to_u8(blk[..., 3])
        levels.append(nxt)
        cur = nxt
    return levels


def texconv(src, out_dir, fmt="BC7_UNORM", name=None, extra=()):
    args = [TEXCONV, "-nologo", "-y", "-f", fmt, "-m", "0", "-o", out_dir] + list(extra)
    subprocess.run(args + [src], check=True, stdout=subprocess.DEVNULL)
    if name:
        produced = os.path.join(out_dir, os.path.splitext(os.path.basename(src))[0] + ".dds")
        target = os.path.join(out_dir, name)
        if os.path.abspath(produced) != os.path.abspath(target):
            os.replace(produced, target)


def save_png(path, img):
    cv2.imwrite(path, img[..., ::-1] if img.ndim == 3 and img.shape[2] == 3 else
                (img[..., [2, 1, 0, 3]] if img.ndim == 3 else img), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def export_sets(work_dir, out_dir, stem, has_glow):
    """sources in work_dir (full size) -> out_dir/<label>/ BC7 sets; small maps (glow, environment) are a quarter of
    the atlas. The diffuse keeps the fur shells' alpha coverage in every mip (alpha-tested strands)."""
    for label, k in SETS:
        # Yulestar's atlas holds one sword: one size smaller than the outfit's in every option (4K in the 8K
        # option) gives it the outfit's texel density
        k = k + (1 if stem == "Yulestar" else 0)
        src = os.path.join(work_dir, label + ("_" + stem if stem == "Yulestar" else ""))
        os.makedirs(src, exist_ok=True)
        dst = os.path.join(out_dir, label)
        os.makedirs(dst, exist_ok=True)
        jobs = [("d.png", stem + ".dds", 0), ("n.dds", stem + "_n.dds", 0), ("m.png", stem + "_m.dds", 2)]
        if has_glow:
            jobs.append(("g.png", stem + "_g.dds", 2))
        for suffix, name, extra in jobs:
            path = os.path.join(work_dir, stem + "_" + suffix)
            tmp = os.path.join(src, stem + "_" + suffix)
            if suffix.endswith(".dds"):
                write_bgra_dds(tmp, read_bgra_dds(path)[k:])
            else:
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                size = img.shape[0] >> k
                if suffix in ("m.png", "g.png"):
                    size = (img.shape[0] * 4) >> (k + extra)
                size = max(size, 256)
                if size != img.shape[0]:
                    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
                cv2.imwrite(tmp, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if suffix == "m.png":
                texconv(tmp, dst, "BC1_UNORM", name)
            elif suffix == "d.png":
                texconv(tmp, dst, "BC7_UNORM", name, ("-keepcoverage", "0.44"))
            else:
                texconv(tmp, dst, "BC7_UNORM", name)
        log("%s %s set compressed" % (stem, label))


def paint(manifest, work_dir, stem):
    size = manifest["size"]
    layout = manifest["layout"]
    parts = manifest["parts"]
    keys = [k for k, v in layout["islands"].items() if not v["patch"]]
    mats = {}
    for p in parts:
        mats.setdefault(p["island"], p["mat"])
    ids = rasterize_ids(parts, keys, size)
    ao = ao_map(parts, size)
    log("%s: islands rasterized, ambient occlusion" % stem)
    color = np.zeros((size, size, 3), np.uint8)
    nrm = np.full((size, size, 3), (128, 128, 255), np.uint8)
    spec = np.zeros((size, size), np.uint8)
    q = size // AO_FACTOR
    glow = np.zeros((q, q, 3), np.uint8)
    env = np.zeros((size, size), np.uint8)
    alpha = np.full((size, size), 255, np.uint8)
    has_glow = False
    for idx, key in enumerate(keys):
        (x0, y0, x1, y1), c, n, s, e, op = paint_island(key, layout["islands"][key], mats[key], ids, idx, ao, size)
        sel = ids[y0:y1, x0:x1] == idx
        grow = cv2.dilate(sel.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if op is not None:
            alpha[y0:y1, x0:x1][grow] = op[grow]
        color[y0:y1, x0:x1][grow] = c[grow]
        nrm[y0:y1, x0:x1][grow] = n[grow]
        spec[y0:y1, x0:x1][grow] = s[grow]
        env[y0:y1, x0:x1][grow] = e[grow]
        log("%s (%s)" % (key, mats[key]))
    for key, isl in layout["islands"].items():
        if not isl["patch"]:
            continue
        (x0, y0, x1, y1), c, n, s, e = paint_patch(key, isl, size)
        color[y0:y1, x0:x1], nrm[y0:y1, x0:x1], spec[y0:y1, x0:x1], env[y0:y1, x0:x1] = c, n, s, e
        if key in GLOW:
            has_glow = True
            g = (slice(y0 // AO_FACTOR, -(-y1 // AO_FACTOR)), slice(x0 // AO_FACTOR, -(-x1 // AO_FACTOR)))
            glow[g] = GLOW[key]
    del ids
    log("%s: patches" % stem)
    os.makedirs(work_dir, exist_ok=True)
    save_png(os.path.join(work_dir, stem + "_preview.png"), cv2.resize(color, (2048, 2048),
                                                                        interpolation=cv2.INTER_AREA))
    save_png(os.path.join(work_dir, stem + "_d.png"), np.dstack([color, alpha]))
    del color, alpha
    write_bgra_dds(os.path.join(work_dir, stem + "_n.dds"), normal_levels(nrm, spec))
    del nrm, spec
    envq = cv2.resize(env, (q, q), interpolation=cv2.INTER_AREA)
    save_png(os.path.join(work_dir, stem + "_m.png"), np.dstack([envq] * 3))
    save_png(os.path.join(work_dir, stem + "_g.png"), glow)
    log("%s: sources written" % stem)
    return has_glow


def main(work, out_dir, which=("outfit", "sword"), sets=None, export_only=False):
    """sets: labels to export (default all); export_only: reuse the full-size sources in <work>\\tex."""
    global SETS
    if sets:
        SETS = tuple(s for s in SETS if s[0] in sets)
    tex_work = os.path.join(work, "tex")
    for kind in which:
        mpath = os.path.join(work, "texture_manifest.pkl" if kind == "outfit" else "texture_manifest_sword.pkl")
        manifest = pickle.load(open(mpath, "rb"))
        stem = manifest.get("stem", "SaturaliaBelle" if kind == "outfit" else "Yulestar")
        has_glow = (kind == "sword") if export_only else paint(manifest, tex_work, stem)
        export_sets(tex_work, out_dir, stem, has_glow and kind == "sword")


if __name__ == "__main__":
    args = sys.argv[3:]
    sets = None
    if "--sets" in args:
        i = args.index("--sets")
        sets = args[i + 1].split(",")
        args = args[:i] + args[i + 2:]
    export_only = "--export-only" in args
    args = [a for a in args if a != "--export-only"]
    main(sys.argv[1], sys.argv[2], tuple(args) or ("outfit", "sword"), sets, export_only)
