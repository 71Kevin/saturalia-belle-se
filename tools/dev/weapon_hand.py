"""A one-handed weapon in the right hand, offline: the NIF placed at the skeleton's WEAPON node (its bind transform in
cache\\ref\\skeleton.pkl, from the XPMSSE skeleton, carried by the posed right hand bone) on UBE's hands posed by
vanilla 1H animations. Reports where the fist closes along the weapon's axis (weapon space: the blade along +y) and how
close its fingers come to the axis, and renders close-ups (and a wide view) per pose.

  blender -b --factory-startup --python tools/dev/weapon_hand.py -- <work> <nif> <outdir> <prefix> [anim:frac,...]

The animations come from the base game's Skyrim - Animations.bsa (meshes\\actors\\character\\animations\\1hm_*.hkx),
extracted with tools/lib/bsa_get.py into <work>\\refs\\anims. WH_RENDER=0: numbers only. Measured on 13/12/2026 (idle,
attacks, block, power attack): the fist spans y -3.2..3.96 and its fingers reach 0.1-0.4 of the axis, so the grip runs
round the origin with the base game's girth (radius ~0.9-1.0) and the guard starts above y 4."""
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
argv = sys.argv[sys.argv.index("--") + 1:]
WORK, NIF, OUT, PREFIX = argv[0], argv[1], argv[2], argv[3]
POSES = [a.split(":") for a in (argv[4].split(",") if len(argv) > 4 else
                                ["1hm_idle.hkx:0.3", "1hm_attackright.hkx:0.45", "1hm_blockidle.hkx:0.3"])]
sys.argv = [sys.argv[0], "--", WORK, os.path.join(os.path.dirname(TOOLS), "out", "data"), OUT]
import bpy  # noqa: E402

import clip_test as ct  # noqa: E402
import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_nif  # noqa: E402
import mk_preset  # noqa: E402

RENDER = os.environ.get("WH_RENDER", "1") == "1"
os.makedirs(OUT, exist_ok=True)
G_W = np.asarray(pickle.load(open(os.path.join(WORK, "ref", "skeleton.pkl"), "rb"))["WEAPON"], dtype=np.float64)
poser = ct.Poser(os.path.join(WORK, "refs", "anims", "skeleton_female.hkx"))
hand_i = poser.sk.index["NPC R Hand [RHnd]"]
body, attrs, full_body, projects, tests = ct.load_all()
extra = dict(mk_preset.extra_samples(WORK))
vv = next(iter(extra.values())) if extra else {}
hands = mk_fit.Body(pickle.load(open(os.path.join(WORK, "ref", "hands.pkl"), "rb")), shape_names=("Hands",))
weapon = []
for s in mk_nif.NifFile(NIF).shapes:
    sh = mk_nif.read_shape(s)
    weapon.append((sh["name"], np.asarray(sh["v"], dtype=np.float64), np.asarray(sh["t"])))


def weapon_world(pw):
    """The WEAPON node's world transform in a pose: its bind transform moved as the right hand moves."""
    pp, pq = pw[hand_i]
    rp, rq = poser.ref[hand_i]
    R = ct.qmat(pq) @ ct.qmat(rq).T
    t = np.array(pp) - R @ np.array(rp)
    M = np.eye(4)
    M[:3, :3] = R @ G_W[:3, :3]
    M[:3, 3] = R @ G_W[:3, 3] + t
    return M


def hand_verts(pw):
    hv = hands.v.copy()
    for k, n in enumerate(hands.slider_names):
        if vv.get(n):
            hv += hands.D[:, k] * vv[n]
    return poser.skin(hv, hands.bones, hands.w, pw)


def fist_report(tag, hv, M):
    right = hands.mask_bones(("NPC R ",)) > 0.5
    loc = (hv[right] - M[:3, 3]) @ M[:3, :3]
    r = np.hypot(loc[:, 0], loc[:, 2])
    near = (r < 2.6) & (np.abs(loc[:, 1]) < 9)
    if not near.any():
        print("FIST %s: no hand vertex near the weapon's axis" % tag)
        return
    y = loc[near, 1]
    fz = near & (loc[:, 1] > -2.5) & (loc[:, 1] < 3.0)
    sec = ((np.arctan2(loc[:, 2], loc[:, 0]) + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    mins = [r[fz & (sec == k)].min() for k in range(16) if (fz & (sec == k)).any()]
    print("FIST %s: y %.2f..%.2f (p5 %.2f, p95 %.2f); fingers reach %.2f..%.2f of the axis (median %.2f)"
          % (tag, y.min(), y.max(), np.percentile(y, 5), np.percentile(y, 95), min(mins), max(mins),
             float(np.median(mins))))


def material(name, color, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    return m


skin_mat = material("skin", (0.8, 0.62, 0.5, 1))
part_mats = [material("w%d" % k, c, 0.35) for k, c in enumerate(((0.92, 0.9, 0.86, 1), (0.1, 0.45, 0.2, 1),
                                                                 (0.85, 0.15, 0.1, 1), (0.8, 0.6, 0.2, 1)))]
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE_NEXT"
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.57, 0.6, 1)
sc.world = world
for name, loc, e in (("key", (-40, -60, 160), 2.0), ("fill", (60, -20, 120), 1.0), ("rim", (0, 80, 140), 1.2)):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = e
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (0.9, 0, np.arctan2(loc[0], -loc[1]))
    sc.collection.objects.link(lo)
for anim, frac in POSES:
    pw = poser.ref if anim == "rest" else poser.pose(os.path.join(WORK, "refs", "anims", anim), float(frac))
    M = weapon_world(pw)
    hv = hand_verts(pw)
    tag = "%s@%s" % (anim.replace(".hkx", ""), frac)
    fist_report(tag, hv, M)
    if not RENDER:
        continue
    objs = [mk_blend.mesh_object("hands", hv, hands.t)]
    objs[-1].data.materials.append(skin_mat)
    for s in full_body[:1]:
        objs.append(mk_blend.mesh_object("body", poser.skin(s.morphed(vv), s.bones, s.w, pw), s.t))
        objs[-1].data.materials.append(skin_mat)
    for k, (name, v, t) in enumerate(weapon):
        if name == "Scb":           # the scabbard hangs at the hip (WeaponSword), not in the hand
            continue
        objs.append(mk_blend.mesh_object(name, v @ M[:3, :3].T + M[:3, 3], t))
        objs[-1].data.materials.append(part_mats[k % len(part_mats)])
    hp, ax = M[:3, 3], M[:3, 1]
    side = np.cross(ax, np.array([0, 0, 1.0]))
    side /= max(np.linalg.norm(side), 1e-9)
    for vn, c, d, scale in (("out", hp, -side, 16), ("in", hp, side, 16), ("front", hp, np.array([0, -1.0, -0.3]), 16),
                            ("wide", hp + ax * 20, np.array([0.3, -1.0, -0.1]), 70)):
        cam = mk_blend.camera(tuple(c), tuple(d / np.linalg.norm(d)), scale)
        sc.render.resolution_x = sc.render.resolution_y = 800
        sc.render.filepath = os.path.join(OUT, "%s_%s_%s.png" % (PREFIX, anim.replace(".hkx", ""), vn))
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam)
    for ob in objs:
        bpy.data.objects.remove(ob)
print("done")
