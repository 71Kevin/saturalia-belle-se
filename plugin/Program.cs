// Generates the Saturalia Belle plugins (ESL-flagged, new records only).
// args: <Skyrim.esm> <UBE_AllRace.esp> <out dir> <meshes_report.json> <version>
//
//   "[Tinesh] Saturalia Belle.esp"            the eight light armor pieces, Yulestar, their enchantments, recipes and
//                                              the CBBE 3BA armor addons for the base game's human and elf races
//                                              (master Skyrim.esm only)
//   "[Tinesh] Saturalia Belle UBE patch.esp"  the UBE 2.0 armor addons, put first on the same items (masters
//                                              Skyrim.esm, UBE_AllRace.esp and the base plugin)
// When the meshes report has no CBBE 3BA build ("bodies" without "3ba"), the base plugin carries the UBE addons
// itself (masters Skyrim.esm + UBE_AllRace.esp) and no patch is written. The items keep their form IDs either way.
using System.Text.Json;
using Mutagen.Bethesda;
using Mutagen.Bethesda.Plugins;
using Mutagen.Bethesda.Plugins.Records;
using Mutagen.Bethesda.Skyrim;
using Noggog;

var skyrimPath = args[0];
var ubePath = args[1];
var outDir = args[2];
using var meshReport = JsonDocument.Parse(File.ReadAllText(args[3]));
var version = args[4];

ObjectBounds Bounds(JsonElement e)
{
    var o = e.GetProperty("obnd").EnumerateArray().Select(v => (short)v.GetInt32()).ToArray();
    return new ObjectBounds { First = new P3Int16(o[0], o[1], o[2]), Second = new P3Int16(o[3], o[4], o[5]) };
}
JsonElement Item(string key) => meshReport.RootElement.GetProperty("items").GetProperty(key);
bool HasItem(string key) => meshReport.RootElement.GetProperty("items").TryGetProperty(key, out _);
var bodies = meshReport.RootElement.TryGetProperty("bodies", out var b)
    ? b.EnumerateArray().Select(x => x.GetString()!).ToHashSet() : new HashSet<string> { "ube" };
var split = bodies.Contains("3ba");

var modKey = ModKey.FromFileName("[Tinesh] Saturalia Belle.esp");
var patchKey = ModKey.FromFileName("[Tinesh] Saturalia Belle UBE patch.esp");
FormKey Mine(uint id) => new(modKey, id);
FormKey Patch(uint id) => new(patchKey, id);
const SkyrimRelease release = SkyrimRelease.SkyrimSE;
const string ubeMeshDir = @"!UBE\Tinesh\SaturaliaBelle\";
const string cbbeMeshDir = @"Tinesh\SaturaliaBelle\";
const string sharedDir = @"Tinesh\SaturaliaBelle\";   // ground models, the fascinator and Yulestar: both bodies

using var skyrim = SkyrimMod.CreateFromBinaryOverlay(skyrimPath, release);
using var ube = SkyrimMod.CreateFromBinaryOverlay(ubePath, release);
T Find<T>(IEnumerable<T> records, string editorId) where T : IMajorRecordGetter =>
    records.FirstOrDefault(r => r.EditorID == editorId) ?? throw new InvalidOperationException($"{editorId} not found in Skyrim.esm");
IFormLinkGetter<IKeywordGetter> Kw(string editorId) => Find(skyrim.Keywords, editorId).ToLinkGetter();
FormKey Ingredient(string editorId) =>
    skyrim.MiscItems.Cast<IMajorRecordGetter>().Concat(skyrim.Ingredients).Concat(skyrim.Ingestibles).Concat(skyrim.SoulGems)
        .FirstOrDefault(r => r.EditorID == editorId)?.FormKey ?? throw new InvalidOperationException($"{editorId} not found in Skyrim.esm");

SkyrimMod NewMod(ModKey key, string description)
{
    var m = new SkyrimMod(key, release);
    m.ModHeader.Flags |= SkyrimModHeader.HeaderFlag.Small;
    // header version 1.7: every form ID is 0x800 or above (the classic light-plugin range), so the plugin loads on
    // every SE/AE runtime without Backported Extended ESL Support
    m.ModHeader.Stats.Version = 1.7f;
    m.ModHeader.Author = "Tinesh";
    m.ModHeader.Description = description;
    return m;
}
var mod = NewMod(modKey, $"Saturalia Belle {version}: a Saturalia outfit in crimson velvet, white faux fur, emerald satin and gold for CBBE 3BA (and UBE with the UBE patch): eight enchanted light armor pieces (the skirt on SMP physics) and Yulestar, an evergreen crystal sword whose enchantment never needs recharging. Crafted at the forge without perks.");
var patch = split ? NewMod(patchKey, $"Saturalia Belle {version} UBE patch: the UBE 2.0 meshes of every Saturalia Belle piece for the UBE races (load after the Saturalia Belle plugin).") : null;

// UBE races defined by UBE_AllRace.esp (beast races left out: the outfit is made for the human and elf bodies)
var ubeRaces = ube.Races.Where(r => r.FormKey.ModKey == ube.ModKey)
    .Where(r => r.EditorID is { } e && !e.Contains("Khajiit", StringComparison.OrdinalIgnoreCase)
                && !e.Contains("Argonian", StringComparison.OrdinalIgnoreCase))
    .OrderBy(r => r.FormKey.ID).ToList();
if (ubeRaces.Count == 0) throw new InvalidOperationException("no UBE races found");
Console.WriteLine($"UBE races ({ubeRaces.Count}): {string.Join(", ", ubeRaces.Select(r => r.EditorID))}");
var vanillaRaceIds = new[] { "NordRace", "BretonRace", "DarkElfRace", "HighElfRace", "ImperialRace", "OrcRace", "RedguardRace",
    "WoodElfRace", "ElderRace" };
var vanillaRaces = vanillaRaceIds.SelectMany(e => new[] { e, e + "Vampire" })
    .Select(e => skyrim.Races.FirstOrDefault(r => r.EditorID == e)).Where(r => r != null).Select(r => r!.FormKey).ToList();

var forge = Kw("CraftingSmithingForge");
var armorTable = Kw("CraftingSmithingArmorTable");
var sharpeningWheel = Kw("CraftingSmithingSharpeningWheel");
var linen = Ingredient("RuinsLinenPile01");
var strips = Ingredient("LeatherStrips");
var leather = Ingredient("Leather01");
var gold = Ingredient("IngotGold");
var steel = Ingredient("IngotSteel");
var snowFox = Ingredient("FoxPeltSnow");
var frostSalts = Ingredient("FrostSalts");
var emerald = Ingredient("GemEmerald");
var defaultRace = Find(skyrim.Races, "DefaultRace").FormKey;
var clothingUp = Find(skyrim.SoundDescriptors, "ITMClothingUpSD").FormKey;
var clothingDown = Find(skyrim.SoundDescriptors, "ITMClothingDownSD").FormKey;
var noEnchanting = Kw("MagicDisallowEnchanting");

BipedObjectFlag Slot(int slot) => (BipedObjectFlag)(1u << (slot - 30));
IFormLinkNullable<IMagicEffectGetter> Mgef(string editorId) => Find(skyrim.MagicEffects, editorId).ToNullableLink();

// ---------------------------------------------------------------- the pieces
// (id, key, editor id, name, slot, armor rating, weight, value, mesh, BodySlide, first-person model, sounds template,
//  keywords, recipe, temper material, enchantment name, its effects (base effect, magnitude))
var pieces = new[]
{
    new { Id = 0u, Key = "bodice", Edid = "Bodice", Name = "Bodice", Slot = 32, Rating = 34f, Weight = 4f, Value = 1400u, Mesh = "bodice_1.nif",
          Sliders = true, FirstPerson = "bodice_1st_1.nif", Sounds = "ArmorLeatherCuirass",
          Keywords = new[] { "ArmorLight", "ArmorCuirass", "VendorItemArmor" },
          Recipe = new[] { (linen, 2), (strips, 1), (gold, 1) }, Temper = linen,
          Ench = "Hearthfire", Effects = new[] { ("EnchFortifyHealthConstantSelf", 50f), ("EnchFortifyHealRateConstantSelf", 30f) } },
    new { Id = 1u, Key = "skirt", Edid = "Skirt", Name = "Skirt", Slot = 49, Rating = 8f, Weight = 1.5f, Value = 450u, Mesh = "skirt_1.nif",
          Sliders = true, FirstPerson = "", Sounds = "",
          Keywords = new[] { "ArmorLight", "VendorItemArmor" },
          Recipe = new[] { (linen, 2), (strips, 1) }, Temper = linen,
          Ench = "Sugarplum Waltz", Effects = new[] { ("EnchFortifyStaminaConstantSelf", 50f), ("EnchFortifyLightArmorConstantSelf", 15f) } },
    new { Id = 2u, Key = "briefs", Edid = "Briefs", Name = "Briefs", Slot = 52, Rating = 2f, Weight = 0.3f, Value = 150u, Mesh = "briefs_1.nif",
          Sliders = true, FirstPerson = "", Sounds = "",
          Keywords = new[] { "ArmorLight", "VendorItemClothing" },
          Recipe = new[] { (linen, 1) }, Temper = linen,
          Ench = "Mistletoe Kiss", Effects = new[] { ("EnchFortifySpeechcraftConstantSelf", 20f), ("EnchFortifyIllusionConstantSelf", 15f) } },
    new { Id = 3u, Key = "capelet", Edid = "Capelet", Name = "Capelet", Slot = 46, Rating = 8f, Weight = 1.5f, Value = 600u, Mesh = "capelet_1.nif",
          Sliders = true, FirstPerson = "", Sounds = "",
          Keywords = new[] { "ArmorLight", "VendorItemArmor" },
          Recipe = new[] { (linen, 2), (snowFox, 1), (strips, 1) }, Temper = linen,
          Ench = "Snowfall Mantle", Effects = new[] { ("EnchResistFrostConstantSelf", 40f), ("EnchFortifyCarryConstantSelf", 40f) } },
    new { Id = 4u, Key = "sleeves", Edid = "Sleeves", Name = "Sleeves", Slot = 34, Rating = 10f, Weight = 1.2f, Value = 500u, Mesh = "sleeves_1.nif",
          Sliders = true, FirstPerson = "sleeves_1.nif", Sounds = "",
          Keywords = new[] { "ArmorLight", "ArmorGauntlets", "VendorItemArmor" },
          Recipe = new[] { (linen, 2), (strips, 1) }, Temper = linen,
          Ench = "Gift-Wrapped", Effects = new[] { ("EnchFortifyOneHandedConstantSelf", 25f), ("EnchFortifyLockpickingConstantSelf", 20f) } },
    new { Id = 5u, Key = "stockings", Edid = "Stockings", Name = "Stockings", Slot = 37, Rating = 11f, Weight = 1.8f, Value = 550u, Mesh = "stockings_1.nif",
          Sliders = true, FirstPerson = "", Sounds = "ArmorLeatherBoots",
          Keywords = new[] { "ArmorLight", "ArmorBoots", "VendorItemArmor" },
          Recipe = new[] { (linen, 2), (leather, 1), (gold, 1) }, Temper = linen,
          Ench = "Silent Night", Effects = new[] { ("EnchMuffleConstantSelf", 1f), ("EnchFortifySneakConstantSelf", 20f) } },
    new { Id = 6u, Key = "choker", Edid = "Choker", Name = "Choker", Slot = 45, Rating = 2f, Weight = 0.2f, Value = 400u, Mesh = "choker_1.nif",
          Sliders = true, FirstPerson = "", Sounds = "",
          Keywords = new[] { "ArmorLight", "VendorItemJewelry" },
          Recipe = new[] { (strips, 1), (gold, 1) }, Temper = gold,
          Ench = "Jingle Bell", Effects = new[] { ("EnchFortifyShoutTimerConstantSelf", 20f), ("EnchFortifyStaminaRateConstantSelf", 25f) } },
    new { Id = 7u, Key = "fascinator", Edid = "Fascinator", Name = "Fascinator", Slot = 42, Rating = 9f, Weight = 0.5f, Value = 450u, Mesh = "fascinator.nif",
          Sliders = false, FirstPerson = "", Sounds = "",
          Keywords = new[] { "ArmorLight", "ArmorHelmet", "ClothingCirclet", "VendorItemArmor" },
          Recipe = new[] { (linen, 1), (gold, 1) }, Temper = linen,
          Ench = "Holly Crown", Effects = new[] { ("EnchFortifyMagickaConstantSelf", 50f), ("EnchFortifyMagickaRateConstantSelf", 50f) } },
};

ConstructibleObject Recipe(uint id, string editorId, FormKey created, IFormLinkGetter<IKeywordGetter> bench, IEnumerable<(FormKey, int)> items)
{
    var c = new ConstructibleObject(Mine(id), release)
    {
        EditorID = editorId,
        CreatedObjectCount = 1,
        Items = new ExtendedList<ContainerEntry>(items.Select(i => new ContainerEntry
        {
            Item = new ContainerItem { Item = new FormLink<IItemGetter>(i.Item1), Count = i.Item2 },
        })),
    };
    c.CreatedObject.SetTo(created);
    c.WorkbenchKeyword.SetTo(bench.FormKey);
    mod.ConstructibleObjects.Add(c);
    return c;
}

ArmorAddon Addon(FormKey key, string editorId, BipedObjectFlag flags, string dir, string mesh, string firstPerson, bool sliders,
                 FormKey race, IEnumerable<FormKey> more)
{
    var addon = new ArmorAddon(key, release)
    {
        EditorID = editorId,
        BodyTemplate = new BodyTemplate { FirstPersonFlags = flags, ArmorType = ArmorType.LightArmor },
        Priority = new GenderedItem<byte>(0, 0),
        WeightSliderEnabled = new GenderedItem<bool>(false, sliders),
        WorldModel = new GenderedItem<Model?>(null, new Model { File = dir + mesh }),
        FirstPersonModel = new GenderedItem<Model?>(null, firstPerson.Length > 0 ? new Model { File = dir + firstPerson } : null),
    };
    addon.Race.SetTo(race);
    foreach (var r in more)
        addon.AdditionalRaces.Add(new FormLink<IRaceGetter>(r));
    return addon;
}

MagicEffect Effect(string baseEffect, uint id, string editorId, string name, string description, Action<MagicEffect> tweak)
{
    var m = Find(skyrim.MagicEffects, baseEffect).Duplicate(Mine(id));
    m.EditorID = editorId;
    m.Name = name;
    m.Description = description;
    tweak(m);
    mod.MagicEffects.Add(m);
    return m;
}

ObjectEffect ArmorEnchantment(uint id, string editorId, string name, IEnumerable<Effect> effects) =>
    new ObjectEffect(Mine(id), release)
    {
        EditorID = editorId,
        Name = name,
        EnchantType = ObjectEffect.EnchantTypeEnum.Enchantment,
        CastType = CastType.ConstantEffect,
        TargetType = TargetType.Self,
        Flags = ObjectEffect.Flag.NoAutoCalc,
        EnchantmentCost = 0,
        EnchantmentAmount = 0,
        Effects = new ExtendedList<Effect>(effects),
    };

var built = pieces.Where(p => HasItem(p.Key)).ToList();
Console.WriteLine($"items in the meshes report: {built.Count} of {pieces.Length}");
var armors = new Dictionary<string, Armor>();
foreach (var p in built)
{
    var flags = Slot(p.Slot);
    // the fascinator is not body-shaped: one model for both bodies
    var ubeDir = p.Sliders ? ubeMeshDir : sharedDir;
    var ubeAddon = Addon(split ? Patch(0x810 + p.Id) : Mine(0x810 + p.Id), $"SaturaliaBelle{p.Edid}AA", flags, ubeDir, p.Mesh,
                         p.FirstPerson, p.Sliders, ubeRaces[0].FormKey, ubeRaces.Skip(1).Select(r => r.FormKey));
    ArmorAddon? cbbeAddon = null;
    if (split)
    {
        cbbeAddon = Addon(Mine(0x880 + p.Id), $"SaturaliaBelle{p.Edid}AA3BA", flags, p.Sliders ? cbbeMeshDir : sharedDir, p.Mesh,
                          p.FirstPerson, p.Sliders, vanillaRaces[0], vanillaRaces.Skip(1));
        mod.ArmorAddons.Add(cbbeAddon);
        patch!.ArmorAddons.Add(ubeAddon);
    }
    else
        mod.ArmorAddons.Add(ubeAddon);

    var ground = sharedDir + p.Key + "_gnd.nif";
    var ench = ArmorEnchantment(0x840 + p.Id, $"SaturaliaBelle{p.Edid}Ench", p.Ench,
        p.Effects.Select(e => new Effect { BaseEffect = Mgef(e.Item1), Data = new EffectData { Magnitude = e.Item2, Area = 0, Duration = 0 } }));
    mod.ObjectEffects.Add(ench);
    var armor = new Armor(Mine(0x800 + p.Id), release)
    {
        EditorID = $"SaturaliaBelle{p.Edid}",
        Name = $"Saturalia Belle {p.Name}",
        ObjectBounds = Bounds(Item(p.Key).GetProperty("gnd").GetProperty("bounds")),
        BodyTemplate = new BodyTemplate { FirstPersonFlags = flags, ArmorType = ArmorType.LightArmor },
        WorldModel = new GenderedItem<ArmorModel?>(new ArmorModel { Model = new Model { File = ground } },
                                                   new ArmorModel { Model = new Model { File = ground } }),
        ArmorRating = p.Rating,
        Weight = p.Weight,
        Value = p.Value,
        Keywords = new ExtendedList<IFormLinkGetter<IKeywordGetter>>(p.Keywords.Select(Kw).Append(noEnchanting)),
    };
    armor.ObjectEffect.SetTo(ench);
    armor.Race.SetTo(defaultRace);
    if (p.Sounds.Length > 0)
    {
        var template = Find(skyrim.Armors, p.Sounds);
        armor.PickUpSound.SetTo(template.PickUpSound.FormKeyNullable);
        armor.PutDownSound.SetTo(template.PutDownSound.FormKeyNullable);
    }
    else if (!p.Keywords.Contains("VendorItemJewelry"))
    {
        armor.PickUpSound.SetTo(clothingUp);
        armor.PutDownSound.SetTo(clothingDown);
    }
    armor.Armature.Add((cbbeAddon ?? ubeAddon).ToLink());
    mod.Armors.Add(armor);
    armors[p.Key] = armor;
    if (split)
    {
        var over = armor.DeepCopy();
        over.Armature.Clear();
        over.Armature.Add(ubeAddon.ToLink());
        over.Armature.Add(cbbeAddon!.ToLink());
        patch!.Armors.Add(over);
    }
    Recipe(0x820 + p.Id, $"RecipeSaturaliaBelle{p.Edid}", armor.FormKey, forge, p.Recipe);
    // tempered without perks (the base game asks Arcane Blacksmith for enchanted items; these come enchanted from the
    // forge and need no perk to make, so none to temper either)
    Recipe(0x830 + p.Id, $"TemperSaturaliaBelle{p.Edid}", armor.FormKey, armorTable, new[] { (p.Temper, 1) });
}

// ---------------------------------------------------------------- the set bonus
// "Spirit of Saturalia": with all eight pieces worn, health, magicka and stamina regenerate a quarter faster and
// frost resistance rises by 25 points. Effects of the Bodice's enchantment, each conditioned on the other seven
// pieces being equipped (GetEquipped, run on the wearer; constant effects re-check their conditions as the game
// goes). One effect carries the description, the other three are hidden in the interface.
if (armors.Count == pieces.Length)
{
    List<Condition> SetConditions()
    {
        var list = new List<Condition>();
        foreach (var (key, armor) in armors)
        {
            if (key == "bodice") continue;
            var data = new GetEquippedConditionData();
            data.ItemOrList.Link.SetTo(armor.FormKey);
            list.Add(new ConditionFloat { CompareOperator = CompareOperator.EqualTo, ComparisonValue = 1, Data = data });
        }
        return list;
    }
    var spirit = Effect("EnchFortifyHealRateConstantSelf", 0x850, "SaturaliaBelleSpiritHealRate", "Spirit of Saturalia",
        "With every piece of the Saturalia Belle set worn, Health, Magicka and Stamina regenerate <mag>% faster and frost resistance rises by 25%.", m => { });
    var spiritMagicka = Effect("EnchFortifyMagickaRateConstantSelf", 0x851, "SaturaliaBelleSpiritMagickaRate", "Spirit of Saturalia", "",
        m => m.Flags |= MagicEffect.Flag.HideInUI);
    var spiritStamina = Effect("EnchFortifyStaminaRateConstantSelf", 0x852, "SaturaliaBelleSpiritStaminaRate", "Spirit of Saturalia", "",
        m => m.Flags |= MagicEffect.Flag.HideInUI);
    var spiritFrost = Effect("EnchResistFrostConstantSelf", 0x853, "SaturaliaBelleSpiritResistFrost", "Spirit of Saturalia", "",
        m => m.Flags |= MagicEffect.Flag.HideInUI);
    var bodiceEnch = mod.ObjectEffects.First(e => e.EditorID == "SaturaliaBelleBodiceEnch");
    foreach (var (fx, mag) in new[] { (spirit, 25f), (spiritMagicka, 25f), (spiritStamina, 25f), (spiritFrost, 25f) })
    {
        var e = new Effect { BaseEffect = fx.ToNullableLink(), Data = new EffectData { Magnitude = mag, Area = 0, Duration = 0 } };
        e.Conditions.AddRange(SetConditions());
        bodiceEnch.Effects.Add(e);
    }
}

// ---------------------------------------------------------------- Yulestar
// A one-handed sword on the base game's sword animations. Its enchantment needs no charge at all: the weapon has no
// enchantment amount (no EAMT) and the enchantment costs nothing, exactly as the base game's Ebony Blade
// (DA08EbonyBlade: no EAMT, DA08EbonyBladeTraditionalEnchantment cost 0). It is applied on every hit and there is
// no charge to drain, show or refill.
if (HasItem("yulestar"))
{
    var source = Find(skyrim.Weapons, "SteelSword");
    var bounds = Bounds(Item("yulestar").GetProperty("bounds"));
    var firstPerson = skyrim.Statics.First(s => s.FormKey == source.FirstPersonModel.FormKey).Duplicate(Mine(0x8A1));
    firstPerson.EditorID = "1stPersonYulestar";
    firstPerson.Model = new Model { File = sharedDir + "yulestar.nif" };
    firstPerson.ObjectBounds = bounds;
    mod.Statics.Add(firstPerson);
    var bite = Effect("EnchFrostDamageFFContact", 0x8A5, "YulestarWintersBiteFFContact", "Winter's Bite",
        "The target takes <mag> points of frost damage to Health and Stamina.", m => { });
    var glow = Effect("EnchAbsorbHealthFFContact", 0x8A6, "YulestarHearthglowFFContact", "Hearthglow",
        "Absorb <mag> points of health.", m => { });
    var blessing = new ObjectEffect(Mine(0x8A4), release)
    {
        EditorID = "YulestarBlessingEnch",
        Name = "Yulestar's Blessing",
        EnchantType = ObjectEffect.EnchantTypeEnum.Enchantment,
        CastType = CastType.FireAndForget,
        TargetType = TargetType.Touch,
        Flags = ObjectEffect.Flag.NoAutoCalc,
        EnchantmentCost = 0,
        EnchantmentAmount = 0,
        Effects = new ExtendedList<Effect>
        {
            new Effect { BaseEffect = bite.ToNullableLink(), Data = new EffectData { Magnitude = 20, Area = 0, Duration = 0 } },
            new Effect { BaseEffect = glow.ToNullableLink(), Data = new EffectData { Magnitude = 10, Area = 0, Duration = 0 } },
        },
    };
    mod.ObjectEffects.Add(blessing);
    var weapon = source.Duplicate(Mine(0x8A0));
    weapon.EditorID = "Yulestar";
    weapon.Name = "Yulestar";
    weapon.Model = new Model { File = sharedDir + "yulestar.nif" };
    weapon.ObjectBounds = bounds;
    weapon.FirstPersonModel.SetTo(firstPerson.FormKey);
    weapon.BasicStats = new WeaponBasicStats { Damage = 14, Weight = 12f, Value = 2500 };
    weapon.Critical!.Damage = 7;
    weapon.Data!.Reach = 1.0f;
    weapon.Data.Speed = 1.0f;
    weapon.EnchantmentAmount = null;            // no charge (see above)
    weapon.ObjectEffect.SetTo(blessing);
    // the steel material keyword goes (no smithing perk shapes it); a unique weapon cannot be disenchanted
    var steelMaterial = Kw("WeapMaterialSteel").FormKey;
    var kws = weapon.Keywords!.Where(k => k.FormKey != steelMaterial).ToList();
    weapon.Keywords!.Clear();
    foreach (var k in kws) weapon.Keywords.Add(k);
    weapon.Keywords.Add(noEnchanting);
    mod.Weapons.Add(weapon);
    Recipe(0x8A2, "RecipeYulestar", weapon.FormKey, forge, new[] { (steel, 2), (gold, 1), (frostSalts, 1), (emerald, 1) });
    Recipe(0x8A3, "TemperYulestar", weapon.FormKey, sharpeningWheel, new[] { (steel, 1) });
}

mod.ModHeader.Stats.NextFormID = 0x8B0;
Directory.CreateDirectory(outDir);
var stalePatch = Path.Combine(outDir, patchKey.FileName);
if (!split && File.Exists(stalePatch)) File.Delete(stalePatch);
var outPath = Path.Combine(outDir, modKey.FileName);
mod.BeginWrite.ToPath(outPath).WithNoLoadOrder().Write();
Console.WriteLine($"WROTE {outPath} ({new FileInfo(outPath).Length} bytes)");
var written = new List<string> { outPath };
if (split)
{
    patch!.ModHeader.Stats.NextFormID = 0x830;
    var patchPath = Path.Combine(outDir, patchKey.FileName);
    patch.BeginWrite.ToPath(patchPath).WithNoLoadOrder().Write();
    Console.WriteLine($"WROTE {patchPath} ({new FileInfo(patchPath).Length} bytes)");
    written.Add(patchPath);
}

foreach (var path in written)
{
    using var back = SkyrimMod.CreateFromBinaryOverlay(path, release);
    Console.WriteLine($"HEADER {Path.GetFileName(path)} ESL={back.ModHeader.Flags.HasFlag(SkyrimModHeader.HeaderFlag.Small)} version={back.ModHeader.Stats.Version} next={back.ModHeader.Stats.NextFormID:X} records={back.ModHeader.Stats.NumRecords} masters={string.Join(",", back.ModHeader.MasterReferences.Select(m => m.Master.FileName))} author='{back.ModHeader.Author}'");
    foreach (var a in back.Armors)
        Console.WriteLine($"  ARMO {a.FormKey.ModKey.Name}:{a.FormKey.ID:X3} {a.EditorID}: '{a.Name?.String}' type={a.BodyTemplate?.ArmorType} slots={a.BodyTemplate?.FirstPersonFlags} AR={a.ArmorRating} W={a.Weight} V={a.Value} ench={a.ObjectEffect.FormKey.ID:X3} gnd={a.WorldModel?.Female?.Model?.File} kw={a.Keywords!.Count} addons={string.Join("+", a.Armature.Select(x => x.FormKey.ID.ToString("X3")))}");
    foreach (var aa in back.ArmorAddons)
        Console.WriteLine($"  ARMA {aa.FormKey.ID:X3} {aa.EditorID}: race={aa.Race.FormKey} +{aa.AdditionalRaces.Count} female={aa.WorldModel?.Female?.File} slider={aa.WeightSliderEnabled.Female} 1st={aa.FirstPersonModel?.Female?.File}");
    foreach (var w in back.Weapons)
        Console.WriteLine($"  WEAP {w.FormKey.ID:X3} {w.EditorID}: '{w.Name?.String}' anim={w.Data?.AnimationType} skill={w.Data?.Skill} dmg={w.BasicStats?.Damage} W={w.BasicStats?.Weight} V={w.BasicStats?.Value} speed={w.Data?.Speed} reach={w.Data?.Reach} crit={w.Critical?.Damage} ench={w.ObjectEffect.FormKey.ID:X3} charge={(w.EnchantmentAmount?.ToString() ?? "none")} model={w.Model?.File} kw={string.Join(",", w.Keywords!.Select(k => skyrim.Keywords.FirstOrDefault(y => y.FormKey == k.FormKey)?.EditorID ?? k.FormKey.ToString()))}");
    foreach (var c in back.ConstructibleObjects)
        Console.WriteLine($"  COBJ {c.FormKey.ID:X3} {c.EditorID}: creates={c.CreatedObject.FormKey.ID:X3} bench={c.WorkbenchKeyword.FormKey.ID:X6} items={string.Join("+", c.Items!.Select(i => $"{i.Item.Count}x{i.Item.Item.FormKey.ID:X6}"))} conditions={c.Conditions.Count}");
    foreach (var m in back.MagicEffects)
        Console.WriteLine($"  MGEF {m.FormKey.ID:X3} {m.EditorID}: '{m.Name?.String}' archetype={m.Archetype.Type} av={m.Archetype.ActorValue} flags={m.Flags}");
    foreach (var e in back.ObjectEffects)
        Console.WriteLine($"  ENCH {e.FormKey.ID:X3} {e.EditorID}: '{e.Name?.String}' {e.CastType}/{e.TargetType} cost={e.EnchantmentCost} flags={e.Flags} effects={string.Join(", ", e.Effects.Select(x => $"{x.BaseEffect.FormKey.ID:X}={x.Data?.Magnitude} c{x.Conditions.Count}"))}");
}
