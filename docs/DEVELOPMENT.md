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

The rays leave each vertex along its rest normal over the mesh welded by position (`clip_test.welded_normals`, as the
fitting computes them). Sliders move points without turning the surface, except where it folds; there the morphed
surface's own normal swings round and a ray along it escaped past a garment that still covered the point: a ShapeData
shape repeats its vertices along uv seams and between texture islands (the briefs' lace edge under the skirt's band
read as 2.4 deep with "7B Lower" on 3BA), and an extreme preset folds the briefs' front ("CBBE Fetish v2", 2.25). In
the poses the way out is the rest normal turned by the vertex's bones (`Poser.skin(..., directions=True)`), for the
same reason in creases (the briefs at the hip crease in a stride, 2.5). All of these read as clipping where the two
layers had in fact moved together; a real poke still shows (the garment's face behind the point, none in front). The pose test needs the base game's
skeleton and animations in `cache\refs\anims` (extracted from `Skyrim - Animations.bsa` with `tools\lib\bsa_get.py`:
`skeleton_female.hkx`, the female `mt_walkforward`, `mt_runforward`, `mt_sprintforward`, `sneakmtidle.hkx` as
`sneak_idle.hkx`, `chair_idlebasevar1.hkx` as `chair_idle.hkx`).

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
- The UBE feet have the HiHeelz_CBBE slider; the stockings are built on the feet at 0.75 of it (about 6.6 units of
  heel, written as the SDTA string for RaceMenu).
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
