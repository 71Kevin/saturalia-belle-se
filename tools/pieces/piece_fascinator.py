"""Saturalia Belle Fascinator (slot 42): a little crimson-velvet Saturalia cap worn tilted on the right side of the head,
with a white faux-fur brim, its tip falling over toward the back with a white pompom, a gold jingle bell on the brim
and a holly sprig. Rigid on the head bone; it sits a little off the scalp, over the hair."""
import os

import numpy as np

import mk_blend
import mk_geom
import sb_shapes as S
from mk_parts import Part
from piece_circlet import head_layer

STEM = "Fascinator"
# above the scalp, so it sits on the hair: measured on 60 SMP and static hairstyles (under the hat's footprint the hair
# stands 1.63 off the scalp at the median, 1.84 at the 75th percentile, 2.03 at the 90th) with the fur roll's
# underside ~0.45 below the base, the brim rests on three hairstyles in four. (At 1.0 it sank into most hair: in game
# only the tip and a little of the brim showed through a voluminous bob, and the hat looked even smaller than it is.)
LIFT = 2.25
BRIM_R = 1.75           # the cap's base radius (to the middle of the fur roll)
HEIGHT = 3.9
DIR = (0.36, -0.12, 0.92)   # where on the head it sits (from the head's centre): high on the right side
TILT = 0.38             # extra lean outward (radians)


def build(body, proxy, log=print, work=None):
    work = work or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "cache")
    head, href = head_layer(work)
    hc = head.v.mean(0)
    hc[2] = 0.5 * (head.v[:, 2].min() + head.v[:, 2].max()) + 1.5
    d = mk_geom.normalize(np.array(DIR))
    loc, nrm, _, dist = mk_blend.raycast(head.tree, (hc + d * 25.0)[None], (-d)[None], 40.0)
    p0 = loc[0]
    n0 = mk_geom.normalize(nrm[0] * np.sign(np.dot(nrm[0], d) + 1e-9))
    # the cap's axis: the scalp's normal leaned further outward (to the right side)
    side = mk_geom.normalize(np.cross(np.array([0, 1.0, 0]), n0))     # toward the back/front plane's normal
    out = mk_geom.normalize(np.array([1.0, 0, 0]) - n0 * n0[0])
    axis = mk_geom.normalize(n0 * np.cos(TILT) + out * np.sin(TILT))
    base = p0 + n0 * LIFT
    # the cone: a swept tube whose centre line rises and falls over toward the back (-y), radius to a point
    back = mk_geom.normalize(np.array([0, -1.0, 0]) - axis * axis[1])
    k = np.linspace(0, 1, 28)
    rise = HEIGHT * np.sin(k * np.pi * 0.5) ** 0.9
    lean = 1.9 * k ** 2.2
    centre = base[None] + np.outer(rise, axis) + np.outer(lean, back) - np.outer(0.9 * k ** 3, axis)
    radii = BRIM_R * 0.92 * (1 - k) ** 0.85 + 0.12
    cv, ct, cuv, cols = mk_geom.sweep(centre, radii, 20, up=tuple(back), cap_start=True, cap_end=True)
    L = S.arc_length(centre)
    # texture coordinates: the cone's side (open along the sweep's seam) unwrapped conformally; the two end caps (under
    # the fur and at the tip, inside the pompom) take their ring's middle. (A fixed base circumference round every ring
    # squeezed the velvet more and more toward the tip, 1.6:1 at the median.)
    side = (len(centre) - 1) * (cols - 1) * 2
    sv_, st_, _, used_ = mk_geom.compact(cv, ct[:side])
    cuv = np.zeros((len(cv), 2))
    cuv[used_] = mk_blend.unwrap(sv_, st_)
    ends = np.setdiff1d(np.arange(len(cv)), used_)
    for e in ends:
        ring_i = 0 if np.linalg.norm(cv[e] - centre[0]) < np.linalg.norm(cv[e] - centre[-1]) else len(centre) - 1
        cuv[e] = cuv[ring_i * cols:(ring_i + 1) * cols].mean(0)
    parts = [Part("cap", STEM, cv, ct, cuv, "fascinator", "velvet")]
    # the fur brim: a roll round the cap's base
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    u = mk_geom.normalize(np.cross(axis, np.array([0, 0, 1.0])) if abs(axis[2]) < 0.95 else np.array([1.0, 0, 0]))
    v_ = np.cross(axis, u)
    ring = base[None] + BRIM_R * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v_)) + axis * 0.15
    rn = mk_geom.normalize(ring - base - axis * 0.15)
    for q, src in S.fur_trim("brim", STEM + "Fur", ring, rn, 0.55, 0.62, closed=True, island="fur_brim"):
        parts.append(q)
    # the pompom at the tip
    for q in S.pompom("tip", STEM + "Fur", centre[-1] + back * 0.2 - axis * 0.25, 0.62, island="fur_pompom"):
        parts.append(q)
    # the bell on the brim (front side) and a holly sprig beside it
    fr = int(np.argmax(ring[:, 1] + ring[:, 2] * 0.2))
    bpos = ring[fr] + rn[fr] * 0.75 - axis * 0.1
    for name, bv, bt, buv, mat in S.bell(bpos, rn[fr], axis, radius=0.38):
        parts.append(Part("brim" + name, STEM + "Gold", bv, bt, buv,
                          "patch:bellinside" if mat == "bellinside" else "patch:gold", mat))
    hp = ring[(fr + 9) % len(ring)]
    hn = rn[(fr + 9) % len(ring)]
    for name, hv, ht, huv, mat in S.holly(hp + hn * 0.55 + axis * 0.25, hn, axis, size=0.75):
        parts.append(Part("brim" + name, STEM + "Gold", hv, ht, huv, "patch:" + mat, mat))
    for p in parts:
        p.bones = ["NPC Head [Head]"]
        p.w = np.ones((len(p.v), 1))
        p.D = None
        p.sliders = []
        if p.mat in ("gold", "bellinside", "holly", "berry"):
            p.shape = STEM + "Gold"
        elif p.mat == "fur":
            p.shape = STEM + "Fur"
        elif p.mat == "furshell":
            p.shape = STEM + "FurShell"
        else:
            p.shape = STEM
    del side, L, cols
    log("fascinator: %d parts, on the head at %s" % (len(parts), np.round(base, 2)))
    return {"parts": parts, "bones": ["NPC Head [Head]"]}
