import csv
import hashlib
import os
import shutil
from pathlib import Path

LORA_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = Path(os.environ.get("LORA_V1_SRC_DIR", str(LORA_ROOT / "originals")))
V1_ROOT = LORA_ROOT / "datasets" / "v1"

TRAIN_DIR = V1_ROOT / "train"
HOLDOUT_DIR = V1_ROOT / "holdout"
SMOKE_DIR = V1_ROOT / "smoke"

ITEMS = [
    # --- TRAIN (24) ---
    {
        "image_id": "flora-strawberry-pot-001",
        "family_id": "strawberry_pot",
        "category": "flora",
        "split": "train",
        "smoke": True,
        "src": "Hero-2048/strawberry_pot.png",
        "caption": "strawberryhollow. A terracotta pot sitting in a matching saucer with a strawberry plant growing from brown soil, broad scalloped green trifoliate leaves, two hanging ripe red strawberries, two white five-petal blossoms with yellow centers and two small buds, decorated with a painted red strawberry and two white flowers on the front of the pot, shown from an elevated three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-daisy-plug-001",
        "family_id": "daisy_plug",
        "category": "flora",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/daisy_plug.png",
        "caption": "strawberryhollow. Three white daisies with golden-yellow centers and curved green lobed leaves growing from a small tapered brown earthen root plug with fine light roots, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-lavender-plug-001",
        "family_id": "lavender_plug",
        "category": "flora",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/lavender_plug.png",
        "caption": "strawberryhollow. A clump of lavender with six slender stems of clustered purple flower buds and narrow sage-green leaves growing from a small tapered brown earthen root plug with fine roots, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-garden-base-001",
        "family_id": "garden_base",
        "category": "terrain",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/garden_base.png",
        "caption": "strawberryhollow. A shallow square garden ground tile topped with muted sage-green grass and scattered small grass tufts over a thin rounded brown earth base, shown from an elevated front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-roof-cover-001",
        "family_id": "roof_cover",
        "category": "architecture",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/roof_cover.png",
        "caption": "strawberryhollow. A standalone pitched cottage roof shell covered in overlapping rounded sage-green shingles with a curved ridge cap and warm honey wood rafters and eaves underneath, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-window-set-001",
        "family_id": "window_set",
        "category": "architecture",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/window_set.png",
        "caption": "strawberryhollow. A square four-pane honey wood cottage window frame with a round wooden latch knob, a turned wooden curtain rod with rings, and two cream textured curtains with dusty-rose hems tied back with dusty-rose bows, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-door-frame-001",
        "family_id": "door_frame",
        "category": "architecture",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/door_frame.png",
        "caption": "strawberryhollow. An upright rectangular honey wood open doorway frame with a thick pegged top lintel, two vertical posts and a low flush bottom sill, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-wall-set-001",
        "family_id": "wall_set",
        "category": "architecture",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/wall_set.png",
        "caption": "strawberryhollow. A straight rectangular cream plaster cottage wall segment with gently rounded edges and a low honey wood skirting board along the bottom, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-fence-bay-001",
        "family_id": "fence_kit",
        "category": "architecture",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/fence_bay.png",
        "caption": "strawberryhollow. A straight wooden garden fence section made of six rounded honey wood pickets fastened to two horizontal rails with round wooden pegs, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-fence-post-001",
        "family_id": "fence_kit",
        "category": "architecture",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/fence_post.png",
        "caption": "strawberryhollow. A single upright square honey wood fence post with wood grain and a beveled pyramid-capped top separated by a narrow groove, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-quilt-bed-001",
        "family_id": "quilt_bed",
        "category": "furniture",
        "split": "train",
        "smoke": True,
        "src": "Hero-2048/quilt_bed.png",
        "caption": "strawberryhollow. A child-sized honey wood four-poster bed with round ball finials, an arched headboard, a cream pillow, a small dusty-blue square cushion, and a puffy patchwork quilt with dusty-rose, sage gingham, floral and strawberry squares, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-writing-desk-001",
        "family_id": "writing_desk",
        "category": "furniture",
        "split": "train",
        "smoke": False,
        "src": "Hero-2048/writing_desk.png",
        "caption": "strawberryhollow. A small honey wood writing desk with four straight legs joined by low stretchers, a smooth planked tabletop, and a shallow front drawer apron carved with a recessed three-leaf clover motif, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-garden-bench-001",
        "family_id": "garden_bench",
        "category": "furniture",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/garden_bench.png",
        "caption": "strawberryhollow. A low backed honey wood garden bench with rounded vertical plank backrest, curved armrests, a painted motif of two red strawberries and a white blossom on the back, and a thin quilted patchwork seat pad in dusty rose, cream and sage, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-moving-crate-001",
        "family_id": "moving_crate",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/moving_crate.png",
        "caption": "strawberryhollow. A closed square slatted pine wood moving crate with corner posts, round wooden pegs, a flat planked lid and oval cut-out side hand holes, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-window-planter-001",
        "family_id": "window_planter",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/window_planter.png",
        "caption": "strawberryhollow. A rectangular warm cedar wood planter box with pegged corner posts and rich brown soil containing two neat round planting hollows, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-mushroom-lamp-001",
        "family_id": "mushroom_lamp",
        "category": "prop",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/mushroom_lamp.png",
        "caption": "strawberryhollow. A small bedside mushroom table lamp with a round wooden base, a bulbous turned wood stem and a scalloped domed amber patterned shade emitting a soft warm inner glow, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-watering-can-001",
        "family_id": "watering_can",
        "category": "prop",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/watering_can.png",
        "caption": "strawberryhollow. A muted dusty-blue enamel watering can with gentle brown chipped paint wear along the rims, an arched top handle, a rear grip, a cream perforated spout rose, and a painted white lily-of-the-valley sprig on the side, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-enamel-mug-001",
        "family_id": "enamel_mug",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/enamel_mug.png",
        "caption": "strawberryhollow. A lightly speckled cream enamel camping mug with a smooth rolled navy-blue rim and a curved side handle, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-cloth-book-001",
        "family_id": "cloth_book",
        "category": "prop",
        "split": "train",
        "smoke": True,
        "src": "Standard-1024/cloth_book.png",
        "caption": "strawberryhollow. A closed dusty-berry woven clothbound hardcover book lying flat with cream stitched border trim, an embossed red strawberry and green leaf emblem on the cover, thick cream pages and a blue ribbon bookmark, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-braided-rug-001",
        "family_id": "braided_rug",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/braided_rug.png",
        "caption": "strawberryhollow. An oval braided fabric rug lying flat, woven in concentric rings of straw, dusty rose, sage green, peach and cream strawberry-print cloth bands, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-picnic-cushion-001",
        "family_id": "picnic_cushion",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/picnic_cushion.png",
        "caption": "strawberryhollow. A plump square floor cushion upholstered in dusty-rose and cream gingham fabric with piped edges and four round fabric-covered tuft buttons, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-bentwood-tray-001",
        "family_id": "bentwood_tray",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/bentwood_tray.png",
        "caption": "strawberryhollow. An empty shallow oval bentwood tray made of warm honey wood with a planked base, curved overlapping pegged rim and two cut-out side handles, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-keepsake-print-001",
        "family_id": "keepsake_print",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/keepsake_print.png",
        "caption": "strawberryhollow. A standing rectangular honey wood picture frame displaying a pressed sage-green fern frond centered on textured ivory paper, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-picture-peg-001",
        "family_id": "picture_peg",
        "category": "prop",
        "split": "train",
        "smoke": False,
        "src": "Standard-1024/picture_peg.png",
        "caption": "strawberryhollow. A single small antique aged brass wall peg with a thick rounded circular head and a tapered cylindrical shaft, shown from a three-quarter angle against a plain warm ivory background.",
    },
    # --- HOLDOUT (6) ---
    {
        "image_id": "flora-daisy-vase-001",
        "family_id": "daisy_vase",
        "category": "flora",
        "split": "holdout",
        "smoke": False,
        "src": "Standard-1024/daisy_vase.png",
        "caption": "strawberryhollow. A small pear-shaped sage-green glazed ceramic bud vase with a painted white flower motif on the front, holding a single white daisy with a golden center and one green leaf, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-cubby-cabinet-001",
        "family_id": "cubby_cabinet",
        "category": "furniture",
        "split": "holdout",
        "smoke": False,
        "src": "Standard-1024/cubby_cabinet.png",
        "caption": "strawberryhollow. A low rectangular honey wood open cubby cabinet with a single wide empty compartment, planked back wall and four short stubby feet, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-round-stool-001",
        "family_id": "round_stool",
        "category": "furniture",
        "split": "holdout",
        "smoke": False,
        "src": "Standard-1024/round_stool.png",
        "caption": "strawberryhollow. A small round three-legged honey wood milking stool with a thick circular planked seat and three slightly splayed rounded wooden legs, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-room-floor-001",
        "family_id": "room_floor",
        "category": "architecture",
        "split": "holdout",
        "smoke": False,
        "src": "Standard-1024/room_floor.png",
        "caption": "strawberryhollow. A thin square wooden cottage floor tile made of pale honey birch planks with softly beveled edges, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-arrange-sign-001",
        "family_id": "arrange_signage",
        "category": "prop",
        "split": "holdout",
        "smoke": False,
        "src": "Standard-1024/arrange_sign.png",
        "caption": "strawberryhollow. A short freestanding wooden garden signpost with an angled brace and a hanging slatted wooden sign suspended by brass chains, featuring a carved blue-tipped paintbrush emblem, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-arrange-badge-001",
        "family_id": "arrange_signage",
        "category": "prop",
        "split": "holdout",
        "smoke": False,
        "src": "Standard-1024/arrange_badge.png",
        "caption": "strawberryhollow. A round wooden medallion plaque with a raised rim and a carved blue-handled paintbrush icon with cream bristles at the center, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
]

BENCHMARK_PROMPTS = [
    ("foxglove_sprig", "flora", "strawberryhollow. A woodland foxglove sprig with five dusty-pink bell blossoms and four broad sage-green leaves on a curved stem, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("blueberry_bush", "flora", "strawberryhollow. A compact woodland blueberry bush with three clusters of plump dusty-blue berries and oval sage-green leaves, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("mushroom_cluster", "flora", "strawberryhollow. A cluster of three rounded lavender-capped woodland mushrooms with cream gills and ivory stems connected by a small sage moss tuft, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("mossy_pebble", "terrain", "strawberryhollow. A low rounded cool slate creek boulder with one side blanketed in soft sage moss and tiny rounded moss tufts, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("seedpod_lantern", "prop", "strawberryhollow. A small acorn-and-seedpod hanging lantern with a pale gold translucent inset, curved wooden handle and soft inner warm glow, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("rootwood_stool", "furniture", "strawberryhollow. A small woodland stool with a gently concave cream wooden seat and three curved root-shaped honey wood legs with clear open space between them, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("leaf_roof_cottage", "architecture", "strawberryhollow. A small woodland garden workshop cottage with a curled sage-leaf shingled roof, cream plaster walls, and a single arched honey wood door, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("teacup_saucer", "prop", "strawberryhollow. A plump speckled cream ceramic teacup resting on a matching saucer with a painted dusty-rose wildflower motif on the side, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    for d in [
        TRAIN_DIR,
        HOLDOUT_DIR,
        SMOKE_DIR,
        LORA_ROOT / "benchmarks",
        LORA_ROOT / "runs",
        LORA_ROOT / "workflows" / "ui",
        LORA_ROOT / "workflows" / "api",
        LORA_ROOT / "releases",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    train_count = 0
    holdout_count = 0
    smoke_count = 0

    for item in ITEMS:
        src_path = SRC_ROOT / item["src"]
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source image: {src_path}")

        dest_dir = TRAIN_DIR if item["split"] == "train" else HOLDOUT_DIR
        dest_img = dest_dir / f"{item['image_id']}.png"
        dest_txt = dest_dir / f"{item['image_id']}.txt"

        shutil.copy2(src_path, dest_img)
        dest_txt.write_text(item["caption"], encoding="utf-8", newline="\n")

        if item["split"] == "train":
            train_count += 1
            if item["smoke"]:
                shutil.copy2(src_path, SMOKE_DIR / f"{item['image_id']}.png")
                (SMOKE_DIR / f"{item['image_id']}.txt").write_text(
                    item["caption"], encoding="utf-8", newline="\n"
                )
                smoke_count += 1
        else:
            holdout_count += 1

        manifest_rows.append(
            {
                "image_id": item["image_id"],
                "family_id": item["family_id"],
                "category": item["category"],
                "split": item["split"],
                "in_smoke": "yes" if item["smoke"] else "no",
                "source_type": "project_studio_plate",
                "source_relpath": f"scratchpad/training-data/{item['src']}",
                "dataset_relpath": str(dest_img.relative_to(LORA_ROOT)).replace("\\", "/"),
                "sha256": sha256_file(dest_img),
                "caption_preview": item["caption"][:80] + "...",
            }
        )

    manifest_path = V1_ROOT / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    prompts_path = LORA_ROOT / "benchmarks" / "prompts.csv"
    with prompts_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["asset_id", "category", "prompt_v1"])
        for row in BENCHMARK_PROMPTS:
            writer.writerow(row)

    print(f"Dataset v1 built successfully:")
    print(f"  train:   {train_count} image+caption pairs -> {TRAIN_DIR}")
    print(f"  holdout: {holdout_count} image+caption pairs -> {HOLDOUT_DIR}")
    print(f"  smoke:   {smoke_count} image+caption pairs -> {SMOKE_DIR}")
    print(f"  manifest -> {manifest_path}")
    print(f"  prompts  -> {prompts_path}")


if __name__ == "__main__":
    main()
