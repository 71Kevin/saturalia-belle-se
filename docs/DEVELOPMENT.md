# Development notes

## Layout

| Path | What |
|---|---|
| `build.ps1` | the whole build: references, meshes (UBE), the 3BA conversion, textures, plugins, packages, install |
| `tools/build_meshes.py` | builds every piece on UBE, fits it to the body samples, exports NIFs, BodySlide data, ground models, SMP |
| `tools/build_3ba.py` | converts the fitted UBE pieces to CBBE 3BA (UBE's "3BA to UBE 2.0" conversion reference) |
| `tools/make_textures.py` | paints the two atlases (outfit, Yulestar) at full size from the texture manifests; BC7/BC1 sets |
| `tools/make_presets.py` | the optional body presets (TineshBody Belle, UBE and CBBE 3BA) |
| `tools/extract_refs.py` | reads the reference bodies, sliders, presets and skeleton from the Mod Organizer 2 mods folder |
| `tools/pieces/piece_<item>.py` | one builder per item: bodice, skirt, briefs, capelet, sleeves, stockings, choker, fascinator, sword |
| `tools/pieces/sb_shapes.py` | the outfit's trims and ornaments: fur rolls and shells, bows, bells, pompoms, holly, stars, ribbons |
| `tools/pieces/piece_wrap.py`, `piece_loincloth.py`, `piece_circlet.py`, `ev_shapes.py` | the shared garment kit of Tinesh's earlier outfit (Sun Dancer): body proxy, skin trimming, garment bones, briefs layer, collision body, limb grids, bands; their own `build()` is not used here |
| `tools/lib/mk_*.py` | the modkit: NIF/BodySlide I/O, fitting and sample-based conforming, atlas packing, SMP, rigid items |
| `tools/clip_test.py`, `tools/clip_corpus.py` | clipping tests (see QA below) |
| `tools/check_nif.py`, `tools/qa_report.py` | NIF read-back; `docs/QA.md` from the clipping report |
| `tools/dev/` | development helpers: previews, textured renders, pose renders, poke renders, package and BodySlide checks |
| `plugin/` | the plugins (Mutagen, .NET 9) |
| `fomod/` | the installer |
| `presets/` | the optional presets as shipped, their readme and fit report |

Not versioned: `cache/` (references, pieces, texture sources), `out/`, `dist/`, `out_dev/`, `tools/presets.local.json`.

## Items and form IDs

Base plugin `[Tinesh] Saturalia Belle.esp` (ESL, form IDs from 0x800), UBE patch `[Tinesh] Saturalia Belle UBE
patch.esp`.

| Records | IDs |
|---|---|
| ARMO (bodice 0 ... fascinator 7) | 0x800 + id |
| ARMA UBE (in the UBE patch) / CBBE 3BA (base) | 0x810 + id / 0x880 + id |
| COBJ forge / temper | 0x820 + id / 0x830 + id |
| ENCH per piece | 0x840 + id |
| MGEF Spirit of Saturalia (heal, magicka, stamina rate, frost) | 0x850 to 0x853 |
| WEAP Yulestar, 1st-person STAT, COBJ forge, COBJ temper, ENCH, MGEF frost, MGEF absorb | 0x8A0 to 0x8A6 |

Ids: 0 bodice (32), 1 skirt (49), 2 briefs (52), 3 capelet (46), 4 sleeves (34), 5 stockings (37), 6 choker (45),
7 fascinator (42).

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
```

A poke is a covered skin (or under-garment) vertex that ends up more than 0.05 outside the garment. The tests:
Bodice vs its own trimmed skin, every other piece vs the body (the Choker also vs the head), Skirt vs Briefs, Capelet
vs Bodice, Capelet vs Sleeves. Linings, fur shells and physics proxies are not tested surfaces. Skin that turns over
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

`clip_test` also measures the skirt's **physics clearance**: on every tested body, the smallest distance from cloth the
physics chains move to the skin and the briefs (the build keeps it at 1.3 or more on every body of the fit, see below).
`tools/check_nif.py` measures the **texture stretch** of each cloth shape over its own islands (limits 1.35 median, 3.0
at the 95th percentile; gold, satin, soles and linings are uniform patches and left out).

## Lessons from building the pieces

- UBE's nipple at zeroed sliders sits at (±7.19, 7.52, 96.5) (the NippleLength slider's tip), not at the point of
  largest y. The bodice's neckline angle is measured round a fixed vertical axis.
- The UBE body's neck covers only the back and sides; the front of the neck is the head mesh (from z 110.65). The
  choker sits low enough to wrap the body's neck.
- `mk_fit.torso_axis` drifts forward at the shoulders (it leaves out what is weighted to the clavicles); the capelet
  uses the middle of the y extent of the column |x| < 4 instead.
- Texture seams duplicate vertices: smooth boundaries on the welded mesh (`sb_shapes.smooth_boundary_welded`) and
  compute normals there, or the seam opens and jogs.
- Blender's Python has no SciPy: convex hulls are a monotone chain (`sb_shapes.convex_hull_2d`).
- Rings round limbs from body slices: test each ring (degenerate rings inherit the last good one); push garments out
  only away from open skin edges.
- The UBE feet have the HiHeelz_CBBE slider; the stockings are built on the feet at 0.75 of it (the sole's underside
  ends 7.0 units below the reference ground, written as the SDTA string for RaceMenu).
- A Skyrim SE shape holds at most 65,535 triangles (16-bit count): a larger one is cut down on writing without an
  error (Yulestar's blade had 80,036). `mk_rigid.add_shape` and `mk_export.NifSet.add_shape` refuse such shapes and
  `tools/check_nif.py` reports them.
- The front of UBE's neck is the head mesh, which no body slider moves: the choker is fitted against the head too.
- Cloth lying on the body keeps the skin's own weights (thighs included); pelvis-only cloth there lets the briefs and
  the thighs through when a leg lifts. The skirt's hanging cloth goes to the pelvis and its physics chains (`t2p`).
- Garment-over-garment fits use the same facing threshold as the test (cos 0.5).
- Triangle budget: linings only where the inside shows (skirt, bell sleeves, capelet), one fur shell, 8 segments
  round a fur roll. The first build had 730,000 triangles (two shells, every piece lined); the base game's and other
  Christmas outfits for UBE run from 50,000 to 150,000.
- Seeds come from names through a stable hash (`zlib.crc32`), never `hash()`, which changes from run to run.
- **Physics only on cloth clear of every body.** The skirt's chains used to start where its cloth left the *zeroed*
  body. On wide-hipped presets that cloth lies on the hips and the seat, yet still swung with FSMP: in game the skin
  showed through in large patches, while the static and skeleton-only pose tests (which hold the chains at rest) all
  read 0. Now `piece_skirt` measures each grid point's smallest clearance over the whole fit corpus
  (`mk_smp.min_clearance`): within 0.9 the cloth keeps the skin's weights, by 1.6 it is on the pelvis alone, and the
  physics' share rises from 1.3 to 2.3, at most 0.06 per grid step (`mk_smp.physics_share`; steeper ramps, and a
  pelvis share left next to two chains' two bones, made five bones per vertex and tore steps into the weights when
  cut to four). `build_3ba.limit_skirt_physics` caps the 3BA skirt the same way on the CBBE/3BA bodies.
- **Texture coordinates from arc length round rings shear.** `u` = arc length from a seam, `v` = distance along the
  piece looks fine on a cylinder, but wherever the rings' circumference changes (a flared cape, a neck widening into the
  shoulders, a leg, a cone) the rows slide against each other further and further round: the capelet's second half was
  stretched up to 70:1 (streaks, smeared snowflakes, a visible seam down the back), the choker 8:1. Unwrap conformally
  (`mk_blend.unwrap`, LSCM) or measure round each ring from the middle; check with `check_nif.py`.
- **Hats sit on hair.** The fascinator was placed 1.0 above the scalp; under the hat's footprint hair stands 1.63 off
  the scalp at the median of 60 hairstyles (1.84 at the 75th percentile): it sank into most of them. It sits at 2.25.
- **A sock boot needs a shoe under it.** The stocking over the bare high-heeled foot read as a sock with a pin: the
  foot's underside is levelled onto its lowest line (`last_shape`, points only move away from the skin), a sole is
  lofted under it from toe to heel seat, and the stiletto takes the heel seat's width at the top. The toe box is one
  smooth shape from the ball of the foot to a point 1.4 past the toes: every section a superellipse (`toe_box`) whose
  width and height follow a single curve and never come inside the skin of their slab (plus 0.12 of room). Following
  the toes' own hull made a toe sock (the big toe a lobe); a vamp narrowing to the toes' width and then a box of
  constant size made a step and a crease; a box fitted at exactly OFF had push_out move single vertices (notches);
  a step in the smoothing left a ring.
