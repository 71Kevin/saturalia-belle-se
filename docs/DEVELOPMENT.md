# Development notes

## Layout

| Path | What |
|---|---|
| `build.ps1` | the whole build: references, meshes (UBE), the 3BA conversion, textures, plugins, packages, install |
| `tools/build_meshes.py` | builds every piece on UBE, fits it to the body samples, exports NIFs, BodySlide data, ground models |
| `tools/build_3ba.py` | converts the fitted UBE pieces to CBBE 3BA (UBE's "3BA to UBE 2.0" conversion reference) |
| `tools/make_textures.py` | paints the two atlases (outfit, Yulestar) at full size from the texture manifests; BC7/BC1 sets |
| `tools/make_presets.py` | the optional body presets (TineshBody Belle, UBE and CBBE 3BA) |
| `tools/extract_refs.py` | reads the reference bodies, sliders, presets and skeleton from the Mod Organizer 2 mods folder |
| `tools/pieces/piece_<item>.py` | one builder per item: bodice, briefs, capelet, sleeves, stockings (with the flats), choker, sword |
| `tools/pieces/sb_shapes.py` | the outfit's trims and ornaments: fur rolls and shells, bows, bells, pompoms, holly, stars, ribbons |
| `tools/pieces/piece_wrap.py`, `ev_shapes.py` | the shared garment kit of Tinesh's earlier outfit (Sun Dancer): body proxy, skin trimming, garment bones, pelvis envelope, limb grids, bands; `piece_wrap.build()` is not used here |
| `tools/lib/mk_*.py` | the modkit: NIF/BodySlide I/O, fitting and sample-based conforming, atlas packing, rigid items, remeshing |
| `tools/clip_test.py`, `tools/clip_corpus.py` | clipping tests (see QA below) |
| `tools/check_nif.py`, `tools/qa_report.py` | NIF read-back; `docs/QA.md` from the clipping report |
| `tools/dev/` | development helpers: previews, textured renders, pose renders, poke renders, package and BodySlide checks; `weapon_hand.py` (Yulestar in the hand at the WEAPON node in vanilla 1H animations) |
| `plugin/` | the plugins (Mutagen, .NET 9) |
| `fomod/` | the installer |
| `presets/` | the optional presets as shipped, their readme and fit report |

Not versioned: `cache/` (references, pieces, texture sources), `out/`, `dist/`, `out_dev/`, `out_public/`,
`tools/presets.local.json` and `tools/paths.local.json`.

The paths of the machine (the game's `Data` folder, the Mod Organizer 2 mods folder and the folder names of UBE 2.0,
CBBE 3BA, CBBE and XPMSSE in it, 7-Zip, texconv, Blender and its PyNifly, the personal install folders) are read from
`tools/paths.local.json` by `build.ps1` and `tools/lib/mk_paths.py`; `tools/paths.example.json` lists the keys. The
environment variables `MK_GAME`, `MK_MODS`, `MK_7Z`, `MK_TEXCONV` and `MK_PYNIFLY` win over the file.

## Items and form IDs

Base plugin `[Tinesh] Saturalia Belle.esp` (ESL, form IDs from 0x800), UBE patch `[Tinesh] Saturalia Belle UBE
patch.esp`.

| Records | IDs |
|---|---|
| ARMO (bodice 0 ... choker 6) | 0x800 + id |
| ARMA UBE (in the UBE patch) / CBBE 3BA (base) | 0x810 + id / 0x880 + id |
| COBJ forge / temper | 0x820 + id / 0x830 + id |
| ENCH per piece | 0x840 + id |
| MGEF Spirit of Saturalia (heal, magicka, stamina rate, frost) | 0x850 to 0x853 |
| WEAP Yulestar, 1st-person STAT, COBJ forge, COBJ temper, ENCH, MGEF frost, MGEF absorb | 0x8A0 to 0x8A6 |

Ids: 0 bodice (32), 2 briefs (52), 3 capelet (46), 4 sleeves (34), 5 stockings and flats (37), 6 choker (45). Ids 1
(a skirt, slot 49) and 7 (a fascinator hat, slot 42) belonged to pieces dropped after the first tests in game; they
stay unused, so every piece kept its form IDs.

Spirit of Saturalia is four effects on the Bodice's enchantment, each with one `GetEquipped` condition per other piece
of the set (built from the piece list, so a change of the set changes them with it). The plugin's read-back prints
them (`SET ... needs GetEquipped(...)`).

Yulestar's enchantment has no charge: the weapon has no enchantment amount (no EAMT) and the ENCH costs 0 with
NoAutoCalc, as the base game's Ebony Blade (checked in Skyrim.esm: `DA08EbonyBlade` has no EAMT,
`DA08EbonyBladeTraditionalEnchantment` costs 0). The plugin's read-back prints `charge=none`.

## Running long steps

The full UBE build takes about 15 minutes, the 3BA conversion about 10, the 8K textures about 10. From a shell that
may time out, run them detached with a log and a completion marker:

```powershell
$p = "<repo>"; $bl = "<blender.exe>"
$cmd = "& '$p\tools\dev\run_detached.ps1' -Log '$p\out_dev\build.log' -Env @{MK_REF='ref'; MK_SAVE_PARTS='$p\cache\parts_ube.pkl'} '$bl' --background --factory-startup --python '$p\tools\build_meshes.py' '--' '$p\cache' '$p\out'"
Start-Process powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-Command',$cmd -WindowStyle Hidden
```

`-Env` must be given (even `@{}`): the script's positional parameters would take the program for it. `--` must be
quoted inside the command string. The marker `<log>.done` holds the exit code.

Environment: `MK_REF` (`ref` personal with add-on sliders, `ref_ube` public, `ref_3ba`), `MK_PUBLIC=1` (UBE's own
sliders only), `MK_SAVE_PARTS` (the fitted pieces for the 3BA conversion), `MK_NOFIT=1` (skip the sample fitting,
development), `MK_PARTS_CACHE` (reuse built pieces, development), `MK_BODY=3ba` (QA tools on the 3BA projects).

## QA

```powershell
# presets of tools/presets.local.json at weights 0 and 100, then animation poses (UBE)
blender -b --factory-startup --python tools\clip_test.py -- cache out\data out_dev\qa
# every installed preset, mixes and slider ends (UBE; then 3BA)
blender -b --factory-startup --python tools\clip_corpus.py -- cache out\data out_dev\qa --sliders
$env:MK_BODY='3ba'; $env:MK_REF='ref_3ba'
blender -b --factory-startup --python tools\clip_corpus.py -- cache out\data out_dev\qa --sliders
blender -b --factory-startup --python tools\clip_test.py -- cache out\data out_dev\qa      # 3BA presets and poses
# docs/QA.md
python tools\qa_extra.py out_dev\qa out_dev\qa\qa_extra.json
python tools\qa_report.py out_dev\qa\clip_report.json docs\QA.md out_dev\qa\qa_extra.json
# Yulestar in the hand (vanilla 1hm_*.hkx from Skyrim - Animations.bsa in cache\refs\anims)
blender -b --factory-startup --python tools\dev\weapon_hand.py -- cache out\data\meshes\Tinesh\SaturaliaBelle\yulestar.nif out_dev\render\sword final
```

A poke is a covered skin (or under-garment) vertex that ends up more than 0.05 outside the garment. The tests:
Bodice vs its own trimmed skin, every other piece vs the body (the Choker also vs the head), Capelet vs Bodice,
Capelet vs Sleeves. Linings and fur shells are not tested surfaces. Skin that turns over
under extreme sliders (folds of the body) is counted apart, not as clipping.

Normals are taken over the mesh welded by position (`clip_test.welded_normals`, as the fitting computes them: a
ShapeData shape repeats its vertices along uv seams and between texture islands). A vertex counts as a poke only when
it is outside the garment both along its current normal and along a second direction: its rest normal for presets,
the rest normal turned by its bones for poses (`Poser.skin(..., directions=True)`); the smaller depth is reported.
Each direction alone read layers that had moved together as clipping: where the surface folds or along a seam its own
normal swings round and the ray escapes past the garment (the briefs' lace edge under the skirt's band, 2.4 deep with
"7B Lower" on 3BA; the briefs' front with "CBBE Fetish v2"; the hip crease in a stride, 2.5), while where a preset
reshapes a limb the rest normal no longer points out of it. A real poke shows both ways. The pose test needs the base game's
skeleton and animations in `cache\refs\anims` (extracted from `Skyrim - Animations.bsa` with `tools\lib\bsa_get.py`:
`skeleton_female.hkx`, the female `mt_walkforward`, `mt_runforward`, `mt_sprintforward`, `sneakmtidle.hkx` as
`sneak_idle.hkx`, `chair_idlebasevar1.hkx` as `chair_idle.hkx`). Any `extra_<name>.hkx` there is tested too (6
frames): copy the idle, walk and run a test character really uses (an animation mod's) as `extra_player_idle.hkx` etc.
Bodies a character really has go in `cache\extra_samples.json` (`tools\dev\save_morphs.py` reads them from an SKSE
co-save); the build fits to them and the tests use them.

`tools/check_nif.py` measures the **texture stretch** of each cloth shape over its own islands (limits 1.35 median, 3.0
at the 95th percentile; fur rolls and the flats' leather, a closed toe cup unwrapped whole in a plain colour, 1.5 and
3.0; gold, satin, soles and linings are uniform patches and left out).

## Lessons from building the pieces

- UBE's nipple at zeroed sliders sits at (±7.19, 7.52, 96.5) (the NippleLength slider's tip), not at the point of
  largest y. The bodice's neckline angle is measured round a fixed vertical axis.
- The UBE body's neck covers only the back and sides; the front and sides of the neck above the seam (z 110.65 in
  front, ~113 behind) are the head mesh. **A choker is built on both** (`piece_choker.neck_skin`): a ring in a plane
  tilted down to the front (112.2 in front, 113.6 behind), on the convex hull of the neck at each row plus its ease,
  its section a straight line across the ribbon. (The first choker was cast from the body alone round a V dipping to
  the body's edge in front: the rays past that edge found nothing, the ribbon lay flat on the collarbones, folded over
  itself and stood out at the sides — in game a flat, crumpled collar.)
- `mk_fit.torso_axis` drifts forward at the shoulders (it leaves out what is weighted to the clavicles); the capelet
  uses the middle of the y extent of the column |x| < 4 instead.
- Texture seams duplicate vertices: smooth boundaries on the welded mesh (`sb_shapes.smooth_boundary_welded`) and
  compute normals there, or the seam opens and jogs.
- Blender's Python has no SciPy: convex hulls are a monotone chain (`sb_shapes.convex_hull_2d`).
- Rings round limbs from body slices: test each ring (degenerate rings inherit the last good one); push garments out
  only away from open skin edges.
- The UBE feet have the HiHeelz_CBBE slider (a high-heel pose), left out of the stockings' sliders. The stockings and
  their flats are built on the feet's own pose: the soles reach 0.16 below the reference ground (the bare feet 0.04
  above it), so there is no SDTA height (the pumps were built at 0.75 of the slider, with an SDTA of 7.13).
- A Skyrim SE shape holds at most 65,535 triangles (16-bit count): a larger one is cut down on writing without an
  error (Yulestar's blade had 80,036). `mk_rigid.add_shape` and `mk_export.NifSet.add_shape` refuse such shapes and
  `tools/check_nif.py` reports them.
- The front of UBE's neck is the head mesh, which no body slider moves: the choker is built and fitted against the
  head too.
- Garment-over-garment fits use the same facing threshold as the test (cos 0.5).
- Triangle budget: linings only where the inside shows (bell sleeves, capelet), one fur shell, 8 segments round a
  fur roll. The first build had 730,000 triangles (two shells, every piece lined); the base game's and other
  Christmas outfits for UBE run from 50,000 to 150,000.
- Seeds come from names through a stable hash (`zlib.crc32`), never `hash()`, which changes from run to run.
- **The skirt was replaced by the briefs** (13/12/2026, after two rounds of tests in game). A flared skirt on SMP
  chains over the CBBE/UBE preset range: first the physics swung cloth that full hips press against (skin through the
  hips and the seat); kept off every body by its clearance over the whole fit corpus, the cloth near the skin then
  followed the skin and the thighs, and on the user's full-hipped preset it crumpled under the waistband and let a
  thigh through at the front. The briefs follow the body like every other piece, with a fur waistband in the outfit's
  style. General guideline (the `skyrim-outfit-design` skill): prefer pieces that follow the skin; a skirt only when
  the design needs one, tested in poses and on full presets.
- **A trim across the buttock cleft** (the briefs' waistband fur) dipped into the partly bridged top of the cleft and,
  in a contrapposto idle, kinked where the two buttocks' weights meet: its line and its section's axis are smoothed over
  a few units (held off the envelope), its weights spread along the roll over the middle of the back, and the roll
  closes (its texture meets itself) under a hip bow rather than in the middle of the back.
- **No long lines across joints.** The stockings' gold back seam ran from the thigh over the knee to the heel: in
  every stride it bent with the knee (as the Hollow Lantern boots' stitching did). The velvet is plain now.
- **Texture coordinates from arc length round rings shear.** `u` = arc length from a seam, `v` = distance along the
  piece looks fine on a cylinder, but wherever the rings' circumference changes (a flared cape, a neck widening into the
  shoulders, a leg, a cone) the rows slide against each other further and further round: the capelet's second half was
  stretched up to 70:1 (streaks, smeared snowflakes, a visible seam down the back), the choker 8:1. Unwrap conformally
  (`mk_blend.unwrap`, LSCM) or measure round each ring from the middle; check with `check_nif.py`.
- **Hats sit on hair** (the fascinator of 1.0's first build, since dropped). Under a hat's footprint hair stands 1.63
  off the scalp at the median of 60 hairstyles (1.84 at the 75th percentile): placed 1.0 above the scalp, it sank into
  most of them.
- **A shoe is its own surface, not the stocking going on.** The stocking over the high-heeled foot read as a sock with
  a pin (round 1), then, as a velvet sock boot on a gold stiletto, as the stocking going on into the foot (round 2);
  pumps followed (rounds 3 and 4), now ballet flats (`piece_stockings.shoe_surface`):
  - the last: the foot's underside levelled onto its lowest line (`last_shape`) and a toe box one smooth shape to a
    round end 0.8 past the toes (`toe_box`: superellipse sections whose width and height follow one curve, TOE_W and
    TOE_H);
  - the leather is NOT the stocking's surface pushed out: the stocking's rings cross where their axis bends and its toe
    closes in a fan of slivers; in white patent leather both showed. The foot (closed over the ankle) is voxel-remeshed
    (`mk_blend.voxel_union`, 0.08) and remeshed into even quads (`mk_blend.quad_remesh`, QuadriFlow, seeded; it refuses
    a mesh after a merge of close vertices: none is done), smoothed in rounds held OFF + SHOE_OFF off the skin and,
    only near the topline (where the stocking stays inside), SHOE_OFF off the stocking (held to the stocking
    everywhere, the leather took on its toe box's creases), then cut along the topline: a low counter at the back,
    lower along the sides, a U over the base of the toes (`topline_field`: a height over the underside along the foot,
    rising as a smoothstep to the instep at THROAT; rising as a parabola, the U came out nearly straight across);
  - the stocking is cut away inside the shoe (OVERLAP under the topline);
  - the toe box's top is a dome from the big toe down to the little toes (`toe_last`): smoothed and held off the skin
    round after round, the leather had taken the toes' shape (a ridge and a crease down the glossy toe box). A dome as
    high as the big toe right across made a round bulb over the little toes; a convex hull per slice across the foot
    flattened the top and tore it where neighbouring slices pushed apart;
  - well under the topline (no stocking inside) the forefoot's walls are relaxed and held only DEEP_OFF off the skin:
    pushed out round after round they kept the toe box's ripples, which the white gloss shows as lumps;
  - a flat bottom (`flat_last`): level FLOOR_GAP under the foot's lowest skin, a little toe spring, a soft round edge
    into the walls; under the arch the sides come down too (else the sole narrowed under a bottom curving up). It is
    applied once: the soft maximum lifts the bottom a little more each time (off the sole); after it, a plain clamp;
  - the sole is a slab of its own under the shoe's footprint (the leather's widest near the bottom, round its middle,
    smoothed, plus a lip), its top just under the leather's bottom. Cut from the leather by its slope or its height,
    its edge was as wavy as the mesh and hid under the leather's round bottom edge;
  - **no shoe on the high-heel pose**: the pumps, on UBE's feet at 0.75 of HiHeelz_CBBE, kept a lump over the top of
    the foot in front of the throat through three rounds of fixes (the foot bends down at the ball there), and their
    rigid stiletto needed the cup's lower part on the foot bone alone (the skin gives the heel 0.26-0.39 of the calf:
    every turn of the ankle sheared the cup against its heel). Flats on the foot's own pose need neither; they take
    the skin's weights, as the stocking in them.
- **A weapon's grip goes where the fist closes.** At the skeleton's WEAPON node, in vanilla 1H animations (idle,
  attacks, block; UBE's hands), the fist spans y -3.2..3.96 along the weapon's axis and its fingers reach 0.1-0.4 of
  the axis. Yulestar's grip ran from -10.6 to -0.9 under a guard at 0.25: in game the hand held the guard and the
  blade's root, the grip and pommel standing out behind it. The guard now starts at 4.05, the grip runs -4.4..4.1 with
  the vanilla grips' girth (radius 0.95; at 0.64 the fingers stood off it). Measured and rendered by placing the NIF at
  the WEAPON node carried by the posed hand bone (skeleton.pkl's bind transform, the animation's hand).
- **Parts sewn to one point of another move as that point**: the capelet's pompoms took the chest's weights and slider
  data under them while their ties were rigid on the knot at the throat; on a fuller bust the chest (and the pompoms)
  moved down and out and the pompoms hung in the air. Now each tie follows the skin along it (the knot's values at
  its top) and its pompom carries the tie end's values (`piece_capelet.attach_end`), copied again after the fitting
  and after the 3BA conversion (`build_meshes.sync_attached`).
