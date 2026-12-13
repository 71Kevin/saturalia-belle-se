# Changelog

## 1.0

First version (not yet released): one archive with an installer (FOMOD) for 2K, 4K or 8K textures and the optional
UBE 2.0 patch, and a separate archive with the two optional body presets.

- Eight light armor pieces for CBBE 3BA and UBE 2.0: Bodice (carries the body), Skirt with SMP physics, Briefs,
  Capelet, Sleeves, Stockings with high heels (carry the feet), Choker and Fascinator. Each has its own enchantment;
  all eight together add the Spirit of Saturalia set bonus.
- Yulestar, a one-handed sword with a permanent enchantment that needs no charge.
- Forge recipes and tempering without perks.
- BodySlide projects for both bodies, fitted to every installed preset, mixes of them and each slider at its ends.
- Body presets TineshBody Belle for CBBE 3BA and UBE 2.0.

Fixed before release, after the first test in game:

- Skirt: on wide-hipped presets the skin showed through the skirt on the hips and the seat. The physics chains had
  been placed on the zeroed body, so cloth that wide hips press against still swung with the physics. The physics now
  only moves cloth that hangs at least 1.3 units clear of every body the skirt is fitted to (installed presets, mixes,
  slider ends, both bodies), and the cloth nearer the skin follows the skin under it.
- Capelet: the texture on its right half was sheared (stretched streaks and smeared snowflakes) and a seam showed down
  the back. New texture layout without stretch, mirrored across the back.
- Stockings: the foot read as a sock with a pin under the heel. They are now sock boots on a real shoe: pointed toe,
  a level underside with a thin dark sole from the toe to the heel seat, and a stiletto as wide as the heel seat at the
  top, tapering to a slim tip with a top-lift.
- Fascinator: it sat too low and sank into most hairstyles. Raised onto the hair (same size).
- Choker and fascinator: texture stretch removed; the stockings' texture stretch halved.
- CBBE 3BA: the skirt takes the briefs' weights again where it rests on them (and the capelet the sleeves'), so the
  layers move together after the conversion too.
