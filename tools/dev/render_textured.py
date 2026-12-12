"""Textured preview renders of the built outfit on a preset (runs inside Blender):
  blender -b --factory-startup --python tools/dev/render_textured.py -- <work> <out_data> <png_prefix> [preset] [weight]
      [--views front,torso,...] [--skip Skirt,Capelet,...] [--body 3ba]
Uses the BodySlide ShapeData (NIF + OSD) morphed with the preset, the painted atlases (cache\\tex\\*_d.png; their
alpha on the fur shells), the fascinator and Yulestar NIFs. The skirt's physics cloth is shown in its rest shape.
With --body 3ba the CBBE 3BA projects ("Saturalia Belle 3BA") on the 3BA body (zeroed sliders unless the preset is a
CBBE/3BA preset installed in the mods folder)."""
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import bpy  # noqa: E402

import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_nif  # noqa: E402
import mk_preset  # noqa: E402
import mk_testpresets  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]


def option(name, default=None):
    global argv
    if name in argv:
        val = argv[argv.index(name) + 1]
        argv = argv[:argv.index(name)] + argv[argv.index(name) + 2:]
        return val
    return default


VIEWS = option("--views")
VIEWS = VIEWS.split(",") if VIEWS else None
SKIP = set((option("--skip") or "").split(",")) - {""}
BODY = option("--body", "ube")
os.environ["MK_BODY"] = BODY
if BODY == "3ba":
    os.environ["MK_REF"] = "ref_3ba"
WORK, DATA, OUT = argv[0], argv[1], argv[2]
PRESET = argv[3] if len(argv) > 3 else mk_testpresets.MAIN_PRESET
WEIGHT = float(argv[4]) if len(argv) > 4 else 1.0
sys.argv = [sys.argv[0], "--", WORK, DATA, OUT]
import clip_test as ct  # noqa: E402  (reuses the project loader; its main() is not run on import)


def material(name, image_path=None, color=(0.8, 0.65, 0.55, 1), alpha=False, rough=0.55):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    if image_path:
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(image_path, check_existing=True)
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha:
            tex.image.alpha_mode = "STRAIGHT"
            m.node_tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(m, "surface_render_method"):
                m.surface_render_method = "DITHERED"
            else:
                m.blend_method = "CLIP"
            m.use_backface_culling = False
    else:
        bsdf.inputs["Base Color"].default_value = color
    return m


def add(name, v, t, uv, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, p)) for p in v], [], [tuple(map(int, f)) for f in t])
    me.update()
    layer = me.uv_layers.new(name="UVMap")
    loops = np.zeros(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loops)
    c = np.asarray(uv, dtype=np.float64)[loops].copy()
    c[:, 1] = 1.0 - c[:, 1]
    layer.data.foreach_set("uv", c.ravel().astype(np.float32))
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def preset_values(attrs):
    if PRESET == "none":
        return {}
    presets = pickle.load(open(os.path.join(WORK, "ref", "presets.pkl"), "rb"))
    if BODY == "3ba" or PRESET not in presets:
        # a preset installed in the mods folder (its slider set's body: UBE or CBBE)
        for name, vals in mk_preset.corpus(attrs, weights=(WEIGHT,), set_filter="CBBE" if BODY == "3ba" else "UBE"):
            if name == PRESET:
                return vals
        print("preset %r not found: zeroed sliders" % PRESET)
        return {}
    return mk_preset.slider_values(attrs, presets.get(PRESET, {}), WEIGHT)


def main():
    body, attrs, full_body, projects, _ = ct.load_all()
    vals = preset_values(attrs)
    tex = os.path.join(WORK, "tex")
    m_out = material("outfit", os.path.join(tex, "SaturaliaBelle_d.png"))
    m_shell = material("furshell", os.path.join(tex, "SaturaliaBelle_d.png"), alpha=True)
    m_skin = material("skin", None, (0.78, 0.6, 0.5, 1), rough=0.45)
    shown = []
    for stem, shapes in projects.items():
        if stem in SKIP:
            continue
        nif = mk_nif.NifFile(os.path.join(ct.SD, stem + ".nif"))
        for s in nif.shapes:
            sh = mk_nif.read_shape(s)
            if sh["name"].startswith("SB_"):      # invisible physics shapes
                continue
            v = shapes[sh["name"]].morphed(vals)
            skin = sh["name"] in ct.SKIN
            add(stem + sh["name"], v, sh["t"], sh["uv"],
                m_skin if skin else (m_shell if sh["alpha"] is not None else m_out))
        shown.append(stem)
    if "Bodice" not in projects or "Bodice" in SKIP:          # the bare body when the Bodice (and its skin) is off
        ob = mk_blend.mesh_object("body", full_body[0].morphed(vals), full_body[0].t)
        ob.data.materials.append(m_skin)
    shared = os.path.join(DATA, "meshes", "Tinesh", "SaturaliaBelle")
    if "Fascinator" not in SKIP and os.path.exists(os.path.join(shared, "fascinator.nif")):
        nif = mk_nif.NifFile(os.path.join(shared, "fascinator.nif"))
        for s in nif.shapes:
            sh = mk_nif.read_shape(s)
            add("fascinator" + sh["name"], sh["v"], sh["t"], sh["uv"], m_shell if sh["alpha"] is not None else m_out)
        shown.append("Fascinator")
    if BODY != "3ba":
        hands = mk_fit.Body(pickle.load(open(os.path.join(WORK, "ref", "hands.pkl"), "rb")), shape_names=("Hands",))
        hv = hands.apply_preset({k: v for k, v in vals.items() if k in hands.slider_names})
        ob = mk_blend.mesh_object("hands", hv, hands.t)
        ob.data.materials.append(m_skin)
        if "Stockings" in SKIP:
            feet = full_body[1] if len(full_body) > 1 else None
            if feet is not None:
                ob = mk_blend.mesh_object("feet", feet.morphed(vals), feet.t)
                ob.data.materials.append(m_skin)
    hd = pickle.load(open(os.path.join(WORK, "ref", "head.pkl"), "rb"))["shape"]
    ob = mk_blend.mesh_object("head", hd["v"], hd["t"])
    ob.data.materials.append(m_skin)
    # Yulestar held upright beside the figure (its blade along +y in the NIF)
    ys = os.path.join(shared, "yulestar.nif")
    if os.path.exists(ys) and "Yulestar" not in SKIP:
        m_sw = material("yulestar", os.path.join(tex, "Yulestar_d.png"), rough=0.3)
        for s in mk_nif.NifFile(ys).shapes:
            sh = mk_nif.read_shape(s)
            # the drawn blade; the scabbard ("Scb", shown in game while sheathed) beside it
            off = np.array([46.0, 0.0, 48.0]) if sh["name"] == "Scb" else np.array([34.0, 0.0, 48.0])
            v = sh["v"][:, [0, 2, 1]] * np.array([-1, 1, 1]) + off
            add("yulestar" + sh["name"], v, sh["t"], sh["uv"], m_sw)
        shown.append("Yulestar")
    print("shown:", ", ".join(shown), "| preset", PRESET, WEIGHT)
    sc_ = bpy.context.scene
    sc_.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in
                                                                        bpy.types.RenderSettings.bl_rna.properties[
                                                                            "engine"].enum_items] else "BLENDER_EEVEE"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.36, 0.38, 0.42, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    sc_.world = world
    for rot, energy in (((0.9, 0.2, 0.6), 3.5), ((1.2, -0.3, -2.4), 1.6)):
        ld = bpy.data.lights.new("sun", "SUN")
        ld.energy = energy
        lo = bpy.data.objects.new("sun", ld)
        lo.rotation_euler = rot
        sc_.collection.objects.link(lo)
    for name, d, c, s in (("front", (0, -1, 0), (10, 0, 66), 150), ("q34", (0.65, -0.75, -0.1), (4, 0, 66), 140),
                          ("back", (0, 1, 0), (0, 0, 66), 150), ("side", (1, 0, 0), (0, 0, 66), 150),
                          ("torso", (0.3, -0.95, -0.05), (0, 0, 96), 40), ("torsoback", (-0.2, 1, -0.05), (0, 0, 96), 40),
                          ("skirt", (-0.35, -0.94, 0.05), (0, 0, 66), 40), ("skirtback", (0.3, 0.95, 0.05), (0, 0, 66), 40),
                          ("legs", (0.5, -0.86, 0.0), (0, 0, 32), 62), ("feet", (0.6, -0.8, -0.1), (0, 0, 4), 26),
                          ("arms", (0, -1, 0), (0, 0, 92), 70), ("sleeveL", (0.6, -0.8, 0.1), (-22, -2, 86), 26),
                          ("capelet", (0.15, -1, -0.2), (0, 2, 102), 30), ("capeletback", (0, 1, -0.1), (0, 0, 101), 34),
                          ("neck", (0.25, -1, -0.1), (0, 3, 111), 12), ("head", (0.45, -0.9, -0.1), (2, 3, 124), 24),
                          ("sword", (0, -1, 0), (40, 0, 70), 90), ("hilt", (0.2, -1, 0.1), (34, 0, 44), 22),
                          ("blade", (0.15, -1, 0), (34, 0, 95), 34)):
        if VIEWS and name not in VIEWS:
            continue
        cam = mk_blend.camera(c, d, s)
        cam.data.ortho_scale = s
        sc_.render.resolution_x, sc_.render.resolution_y = (1100, 1400) if s > 100 else (1200, 1200)
        sc_.render.filepath = "%s_%s.png" % (OUT, name)
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam)


main()
