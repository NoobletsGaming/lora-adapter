import csv
import hashlib
import shutil
from pathlib import Path

LORA_ROOT = Path(__file__).resolve().parent.parent
ORIG_ROOT = LORA_ROOT / "originals"
V1_1_ROOT = LORA_ROOT / "datasets" / "v1.1"

TRAIN_DIR = V1_1_ROOT / "train"
HOLDOUT_DIR = V1_1_ROOT / "holdout"

ITEMS = [
    # =========================================================================
    # TRAIN — ARCHITECTURE & STRUCTURES (14)
    # =========================================================================
    {
        "image_id": "arch-roof-cover-001",
        "family_id": "roof_cover",
        "category": "architecture",
        "split": "train",
        "src": "architecture/roof-cover.png",
        "caption": "strawberryhollow. A standalone pitched cottage roof shell covered in overlapping rounded sage-green shingles with a curved ridge cap and warm honey wood rafters and eaves underneath, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-window-set-001",
        "family_id": "window_set",
        "category": "architecture",
        "split": "train",
        "src": "architecture/window-set.png",
        "caption": "strawberryhollow. A square four-pane honey wood cottage window frame with a round wooden latch knob, a turned wooden curtain rod with rings, and two cream textured curtains with dusty-rose hems tied back with dusty-rose bows, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-door-frame-001",
        "family_id": "door_frame",
        "category": "architecture",
        "split": "train",
        "src": "architecture/door-frame.png",
        "caption": "strawberryhollow. An upright rectangular honey wood open doorway frame with a thick pegged top lintel, two vertical posts and a low flush bottom sill, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-wall-set-001",
        "family_id": "wall_set",
        "category": "architecture",
        "split": "train",
        "src": "architecture/wall-set.png",
        "caption": "strawberryhollow. A straight rectangular cream plaster cottage wall segment with gently rounded edges and a low honey wood skirting board along the bottom, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-fence-bay-001",
        "family_id": "fence_kit",
        "category": "architecture",
        "split": "train",
        "src": "architecture/fence-bay.png",
        "caption": "strawberryhollow. A straight wooden garden fence section made of six rounded honey wood pickets fastened to two horizontal rails with round wooden pegs, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-fence-post-001",
        "family_id": "fence_kit",
        "category": "architecture",
        "split": "train",
        "src": "architecture/fence-post.png",
        "caption": "strawberryhollow. A single upright square honey wood fence post with wood grain and a beveled pyramid-capped top separated by a narrow groove, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-bumbleburrow-door-balcony-001",
        "family_id": "bumbleburrow_door_balcony",
        "category": "architecture",
        "split": "train",
        "src": "architecture/bumbleburrow-door-balcony.png",
        "caption": "strawberryhollow. A fairy hillside dwelling facade set into layered cool slate stone with golden-green moss, tiny red strawberries and white blossoms, featuring a round arched honey wood plank door with a brass ring handle, a glowing bee-motif arched balcony window with twig railings above, a hanging flower lantern, and a small side window box, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-curved-woodland-footbridge-001",
        "family_id": "curved_woodland_footbridge",
        "category": "architecture",
        "split": "train",
        "src": "architecture/curved-woodland-footbridge.png",
        "caption": "strawberryhollow. A small arched woodland footbridge made of warm honey wood planks with stepped approaches, rounded wooden posts lashed with twisted rope railings, and mossy clusters with tiny white blossoms tucked at the base corners, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-dew-spiderweb-ladder-001",
        "family_id": "dew_spiderweb_ladder",
        "category": "architecture",
        "split": "train",
        "src": "architecture/dew-spiderweb-ladder.png",
        "caption": "strawberryhollow. An open archway formed by two curving mossy brown woodland branches dotted with tiny white flowers and green leaves, spanning a delicate radiating silk spiderweb decorated with glistening dew droplets, shown from a front view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-garden-archway-trellis-001",
        "family_id": "garden_archway_trellis",
        "category": "architecture",
        "split": "train",
        "src": "architecture/garden-archway-trellis.png",
        "caption": "strawberryhollow. A freestanding arched wooden garden trellis built from warm honey wood slats and lattice side panels, draped across the top left curve with a lush trailing sage-green vine and broad leaves, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-leaf-shelter-001",
        "family_id": "leaf_shelter",
        "category": "architecture",
        "split": "train",
        "src": "architecture/leaf-shelter.png",
        "caption": "strawberryhollow. A giant arching woodland leaf forming a curved natural canopy shelter, supported by a thick rooted mossy stem and ribbed with warm golden-green and russet-tipped lobes, shown from a three-quarter side view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-lotus-pavilion-window-001",
        "family_id": "lotus_pavilion_window",
        "category": "architecture",
        "split": "train",
        "src": "architecture/lotus-pavilion-window.png",
        "caption": "strawberryhollow. A curved fairy bay pavilion window framed in carved dark walnut wood with translucent pale seafoam and dusty-pink lotus-petal glass panes topped by an overlapping lotus blossom dome, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-pitcher-plant-tunnel-001",
        "family_id": "pitcher_plant_tunnel",
        "category": "architecture",
        "split": "train",
        "src": "architecture/pitcher-plant-tunnel.png",
        "caption": "strawberryhollow. A whimsical fairy slide shaped like a giant dappled green-and-rose pitcher plant with an open curved pink riding chute, rolled rim, curled leafy hood overhead and a wide flared landing lip, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-root-shelf-fungus-staircase-001",
        "family_id": "root_shelf_fungus_staircase",
        "category": "architecture",
        "split": "train",
        "src": "architecture/root-shelf-fungus-staircase.png",
        "caption": "strawberryhollow. A curving dark bark woodland tree root dotted with golden-green moss and small green leaves, featuring five ascending warm orange-and-cream shelf mushrooms forming a spiral staircase, shown from an elevated three-quarter view against a plain warm ivory background.",
    },

    # =========================================================================
    # TRAIN — FURNITURE & CRAFTED PROPS (29)
    # =========================================================================
    {
        "image_id": "furn-quilt-bed-001",
        "family_id": "quilt_bed",
        "category": "furniture",
        "split": "train",
        "src": "furniture-props/quilt-bed.png",
        "caption": "strawberryhollow. A child-sized honey wood four-poster bed with round ball finials, an arched headboard, a cream pillow, a small dusty-blue square cushion, and a puffy patchwork quilt with dusty-rose, sage gingham, floral and strawberry squares, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-writing-desk-001",
        "family_id": "writing_desk",
        "category": "furniture",
        "split": "train",
        "src": "furniture-props/writing-desk.png",
        "caption": "strawberryhollow. A small honey wood writing desk with four straight legs joined by low stretchers, a smooth planked tabletop, and a shallow front drawer apron carved with a recessed three-leaf clover motif, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-garden-bench-001",
        "family_id": "garden_bench",
        "category": "furniture",
        "split": "train",
        "src": "furniture-props/garden-bench.png",
        "caption": "strawberryhollow. A low backed honey wood garden bench with rounded vertical plank backrest, curved armrests, a painted motif of two red strawberries and a white blossom on the back, and a thin quilted patchwork seat pad in dusty rose, cream and sage, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-strawberry-pot-001",
        "family_id": "strawberry_pot",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/strawberry-pot.png",
        "caption": "strawberryhollow. A terracotta pot sitting in a matching saucer with a strawberry plant growing from brown soil, broad scalloped green trifoliate leaves, two hanging ripe red strawberries, two white five-petal blossoms with yellow centers and two small buds, decorated with a painted red strawberry and two white flowers on the front of the pot, shown from an elevated three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-moving-crate-001",
        "family_id": "moving_crate",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/moving-crate.png",
        "caption": "strawberryhollow. A closed square slatted pine wood moving crate with corner posts, round wooden pegs, a flat planked lid and oval cut-out side hand holes, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-window-planter-001",
        "family_id": "window_planter",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/window-planter.png",
        "caption": "strawberryhollow. A rectangular warm cedar wood planter box with pegged corner posts and rich brown soil containing two neat round planting hollows, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-mushroom-lamp-001",
        "family_id": "mushroom_lamp",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/mushroom-lamp.png",
        "caption": "strawberryhollow. A small bedside mushroom table lamp with a round wooden base, a bulbous turned wood stem and a scalloped domed amber patterned shade emitting a soft warm inner glow, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-watering-can-001",
        "family_id": "watering_can",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/watering-can.png",
        "caption": "strawberryhollow. A muted dusty-blue enamel watering can with gentle brown chipped paint wear along the rims, an arched top handle, a rear grip, a cream perforated spout rose, and a painted white lily-of-the-valley sprig on the side, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-enamel-mug-001",
        "family_id": "enamel_mug",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/enamel-mug.png",
        "caption": "strawberryhollow. A lightly speckled cream enamel camping mug with a smooth rolled navy-blue rim and a curved side handle, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-cloth-book-001",
        "family_id": "cloth_book",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/cloth-book.png",
        "caption": "strawberryhollow. A closed dusty-berry woven clothbound hardcover book lying flat with cream stitched border trim, an embossed red strawberry and green leaf emblem on the cover, thick cream pages and a blue ribbon bookmark, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-braided-rug-001",
        "family_id": "braided_rug",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/braided-rug.png",
        "caption": "strawberryhollow. An oval braided fabric rug lying flat, woven in concentric rings of straw, dusty rose, sage green, peach and cream strawberry-print cloth bands, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-picnic-cushion-001",
        "family_id": "picnic_cushion",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/picnic-cushion.png",
        "caption": "strawberryhollow. A plump square floor cushion upholstered in dusty-rose and cream gingham fabric with piped edges and four round fabric-covered tuft buttons, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-bentwood-tray-001",
        "family_id": "bentwood_tray",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/bentwood-tray.png",
        "caption": "strawberryhollow. An empty shallow oval bentwood tray made of warm honey wood with a planked base, curved overlapping pegged rim and two cut-out side handles, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-keepsake-print-001",
        "family_id": "keepsake_print",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/keepsake-print.png",
        "caption": "strawberryhollow. A standing rectangular honey wood picture frame displaying a pressed sage-green fern frond centered on textured ivory paper, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-picture-peg-001",
        "family_id": "picture_peg",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/picture-peg.png",
        "caption": "strawberryhollow. A single small antique aged brass wall peg with a thick rounded circular head and a tapered cylindrical shaft, shown from a three-quarter angle against a plain warm ivory background.",
    },
    {
        "image_id": "prop-acorn-cup-upright-001",
        "family_id": "acorn_cup",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/acorn-cup-upright.png",
        "caption": "strawberryhollow. A small hollow bowl crafted from a warm chestnut acorn cup with overlapping carved woody scales, a smooth wood-grained interior and soft golden-green moss tucked along the rim, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-banded-snail-shell-001",
        "family_id": "snail_shell",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/banded-snail-shell.png",
        "caption": "strawberryhollow. An empty spiral woodland snail shell with warm amber, dusty-rose and cream swirling bands, a wide rounded hollow opening and tiny flecks of moss along its upper curve, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-berry-sling-slack-001",
        "family_id": "berry_sling",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/berry-sling-slack.png",
        "caption": "strawberryhollow. A woven pale-green and straw grass-fiber carrying sling shaped like a soft braided cradle with an arched rope handle and neat fiber lashings, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-carved-bark-cupboard-001",
        "family_id": "carved_bark_cupboard",
        "category": "furniture",
        "split": "train",
        "src": "furniture-props/carved-bark-cupboard.png",
        "caption": "strawberryhollow. A tiny woodland storage cupboard hollowed into a gnarled mossy tree bark trunk with tiny violet flowers, two warm carved interior shelves, and a hinged wooden door ajar with a painted strawberry motif and acorn knob, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-carved-tree-stump-seat-001",
        "family_id": "carved_tree_stump_seat",
        "category": "furniture",
        "split": "train",
        "src": "furniture-props/carved-tree-stump-seat.png",
        "caption": "strawberryhollow. A low wide sculpted tree stump seat with warm honey-brown wood grain rings on the flat top, flared fluted roots and two tiny cream bracket mushrooms growing on the side bark, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-drying-herb-bundle-001",
        "family_id": "drying_herb_bundle",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/drying-herb-bundle.png",
        "caption": "strawberryhollow. A small gathered bouquet of velvety sage leaves and soft lavender herb blossoms tied tightly around the stems with a twisted green grass twine bow, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-fairy-light-garland-001",
        "family_id": "fairy_light_garland",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/fairy-light-garland.png",
        "caption": "strawberryhollow. A curved festoon garland of twisted mossy green vine with looped ends and five hanging papery golden-peach seedpod lanterns emitting a soft warm inner glow, shown from a front view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-four-seasons-workbench-001",
        "family_id": "four_seasons_workbench",
        "category": "furniture",
        "split": "train",
        "src": "furniture-props/four-seasons-workbench.png",
        "caption": "strawberryhollow. A fairy woodland crafting workbench built from curved honey-brown timber legs and a smooth sculpted wood tabletop, topped with a carved arched backboard featuring four painted seasonal emblems of spring buds, summer acorn, autumn oak leaf and winter holly above small wooden tool pegs, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-ladybug-painting-station-001",
        "family_id": "ladybug_painting_station",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/ladybug-painting-station.png",
        "caption": "strawberryhollow. A whimsical woodland artist workstation built from woven mossy twigs with strawberry blossoms, featuring a round smooth gray stone work dish, three pink petal paint wells on the left, and small hollow reed brush cups along the back arch, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-moonlight-collector-001",
        "family_id": "moonlight_collector",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/moonlight-collector.png",
        "caption": "strawberryhollow. A scalloped pearlescent iridescent opal-white and pale-violet basin resting on a tripod stand of entwined dark plum woodland twigs accented with tiny white blossoms and green leaves, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-seed-planting-cradle-001",
        "family_id": "seed_planting_cradle",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/seed-planting-cradle.png",
        "caption": "strawberryhollow. A woven twig-and-leaf carrying cradle lashed with plant fibers and topped with an arched wooden handle, cradling a single large smooth striped chestnut-brown woodland seed, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-seedpod-garden-lantern-001",
        "family_id": "seedpod_garden_lantern",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/seedpod-garden-lantern.png",
        "caption": "strawberryhollow. A hanging fairy garden lantern crafted from a scaly brown acorn cap roof decorated with tiny white flowers and clover leaves, suspended by a curled wooden hook over a glowing translucent warm peach-gold ribbed seedpod bulb, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-socks-twig-line-001",
        "family_id": "socks_twig_line",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/socks-twig-line.png",
        "caption": "strawberryhollow. Two miniature knitted cream and dusty-rose patterned wool socks hanging to dry from a twine clothesline stretched between two upright mossy forked woodland twigs with tiny green leaves, shown from a front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-wicker-harvest-basket-001",
        "family_id": "wicker_harvest_basket",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/wicker-harvest-basket.png",
        "caption": "strawberryhollow. A round woven honey-colored wicker harvest basket with plump braided rim coils and an arching twisted wicker carrying handle, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-woven-leaf-satchel-001",
        "family_id": "woven_leaf_satchel",
        "category": "prop",
        "split": "train",
        "src": "furniture-props/woven-leaf-satchel.png",
        "caption": "strawberryhollow. A plump fairy shoulder satchel crafted from overlapping layered sage and olive green leaves stitched with pale grass cord along the scalloped flap, fastened with a carved wooden toggle button and a curved leaf strap, shown from a three-quarter view against a plain warm ivory background.",
    },

    # =========================================================================
    # TRAIN — FLORA & FUNGI (22)
    # =========================================================================
    {
        "image_id": "flora-daisy-plug-001",
        "family_id": "daisy_plug",
        "category": "flora",
        "split": "train",
        "src": "flora/daisy-plug.png",
        "caption": "strawberryhollow. Three white daisies with golden-yellow centers and curved green lobed leaves growing from a small tapered brown earthen root plug with fine light roots, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-lavender-plug-001",
        "family_id": "lavender_plug",
        "category": "flora",
        "split": "train",
        "src": "flora/lavender-plug.png",
        "caption": "strawberryhollow. A clump of lavender with six slender stems of clustered purple flower buds and narrow sage-green leaves growing from a small tapered brown earthen root plug with fine roots, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-bell-cup-hero-001",
        "family_id": "bell_cup",
        "category": "flora",
        "split": "train",
        "src": "flora/bell-cup-hero.png",
        "caption": "strawberryhollow. A single large nodding lavender-purple bellflower blossom with soft fluted petals and pale yellow stamens hanging from a curving green stem with two broad velvety leaves and a small mossy base tuft, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-blueberry-bush-001",
        "family_id": "blueberry_bush",
        "category": "flora",
        "split": "train",
        "src": "flora/blueberry-bush.png",
        "caption": "strawberryhollow. A compact woody woodland blueberry shrub with gnarled brown branching stems, rounded sage-green leaves with soft veins and clusters of plump dusty-blue blueberries with powdery wax bloom, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-buttercup-001",
        "family_id": "buttercup",
        "category": "flora",
        "split": "train",
        "src": "flora/buttercup.png",
        "caption": "strawberryhollow. A single woodland buttercup plant with a warm glossy golden-yellow five-petal flower, one small rounded side bud and three scalloped velvety green leaves on a thick curved stem, shown from a front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-carpet-clover-chickweed-001",
        "family_id": "ground_carpet",
        "category": "flora",
        "split": "train",
        "src": "flora/carpet-clover-chickweed.png",
        "caption": "strawberryhollow. A low irregular woodland groundcover patch combining velvety golden-green moss cushions, rounded three-leaf clovers and tiny white star-like chickweed blossoms, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-clover-creek-sweep-001",
        "family_id": "clover_plant",
        "category": "flora",
        "split": "train",
        "src": "flora/clover-creek-sweep.png",
        "caption": "strawberryhollow. A tall fairy-scale cluster of three-leaf woodland clovers with pale chevron markings, tiny glistening dew droplets on the heart-shaped leaves and a tuft of golden moss around the curved stems, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-curly-woodland-fern-001",
        "family_id": "woodland_fern",
        "category": "flora",
        "split": "train",
        "src": "flora/curly-woodland-fern.png",
        "caption": "strawberryhollow. A sculptural woodland fern clump with five arching feathery sage-green fronds ending in tightly curled fiddlehead spirals and a small clump of dark mossy roots at the base, shown from a front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-dandelion-full-puffball-001",
        "family_id": "dandelion",
        "category": "flora",
        "split": "train",
        "src": "flora/dandelion-full-puffball.png",
        "caption": "strawberryhollow. A tall fairy-scale dandelion seedhead featuring a plump spherical puffball of airy translucent white seed fluff atop a smooth curving stem with scalloped green basal leaves, shown from a front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-domed-moss-pillow-001",
        "family_id": "moss_pillow",
        "category": "flora",
        "split": "train",
        "src": "flora/domed-moss-pillow.png",
        "caption": "strawberryhollow. A plump rounded dome cushion of lush velvety golden-green woodland moss composed of fine overlapping mossy fronds, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-folded-dew-leaf-001",
        "family_id": "folded_dew_leaf",
        "category": "flora",
        "split": "train",
        "src": "flora/folded-dew-leaf.png",
        "caption": "strawberryhollow. A single cupped broad woodland leaf with rich olive-green veined surfaces and warm bronzed edges cradling a large clear glistening dewdrop in its hollow, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-foxglove-sprig-001",
        "family_id": "foxglove",
        "category": "flora",
        "split": "train",
        "src": "flora/foxglove-sprig.png",
        "caption": "strawberryhollow. A gracefully arching woodland foxglove sprig with six speckled dusty-pink tubular bell blossoms hanging along a curved stem above a rosette of broad velvety sage-green leaves, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-fungi-broad-cap-001",
        "family_id": "woodland_fungi",
        "category": "flora",
        "split": "train",
        "src": "flora/fungi-broad-cap.png",
        "caption": "strawberryhollow. A stout woodland mushroom with a broad undulating coral-red and warm amber cap draped with a patch of golden-green moss, ribbed cream gills underneath and a thick speckled cream stalk rooted in moss, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-grass-seed-head-001",
        "family_id": "woodland_grass",
        "category": "flora",
        "split": "train",
        "src": "flora/grass-seed-head.png",
        "caption": "strawberryhollow. A compact clump of arching sage-green woodland grass blades with two tall slender stalks topped by soft feathery golden wheat-like seed plumes, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-oak-leaf-curled-001",
        "family_id": "oak_leaf",
        "category": "flora",
        "split": "train",
        "src": "flora/oak-leaf-curled.png",
        "caption": "strawberryhollow. A single fallen autumn oak leaf curled upward into a shallow boat-like hollow with rounded lobes, warm russet-gold and amber wood-toned veins and a short curved stem, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-open-pinecone-001",
        "family_id": "pinecone",
        "category": "flora",
        "split": "train",
        "src": "flora/open-pinecone.png",
        "caption": "strawberryhollow. A plump standing woodland pinecone with thick splayed warm chestnut-brown woody scales layered radially upward, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-red-berry-bramble-001",
        "family_id": "red_berry_bramble",
        "category": "flora",
        "split": "train",
        "src": "flora/red-berry-bramble.png",
        "caption": "strawberryhollow. An arching reddish-brown woody woodland bramble bush with scalloped golden-green leaves and small hanging clusters of bright bumpy red raspberries, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-strawberry-runner-001",
        "family_id": "strawberry_runner",
        "category": "flora",
        "split": "train",
        "src": "flora/strawberry-runner.png",
        "caption": "strawberryhollow. A trailing wild strawberry plant with two rooted mossy crowns connected by a looping green runner stem, displaying broad toothed green leaves, a five-petal white blossom with a yellow center and a ripening blush-coral strawberry, shown from a front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-tiered-bracket-mushrooms-001",
        "family_id": "bracket_mushrooms",
        "category": "flora",
        "split": "train",
        "src": "flora/tiered-bracket-mushrooms.png",
        "caption": "strawberryhollow. Four layered warm amber-and-cream polypore bracket mushrooms with fine porous undersides growing in tiers from a vertical slab of furrowed dark oak bark accented with moss tufts, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-violet-sprig-001",
        "family_id": "violet_sprig",
        "category": "flora",
        "split": "train",
        "src": "flora/violet-sprig.png",
        "caption": "strawberryhollow. A small woodland wild violet clump with two open soft purple five-petal flowers with tiny golden centers, one drooping bud and heart-shaped olive-green leaves, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-whole-acorn-001",
        "family_id": "acorn",
        "category": "flora",
        "split": "train",
        "src": "flora/whole-acorn.png",
        "caption": "strawberryhollow. A single plump woodland acorn with a smooth warm satin-brown nut body, a thick scaly textured cap dusted with tiny moss flecks and a stubby woody stem, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-woodland-mushroom-cluster-001",
        "family_id": "lavender_mushroom_cluster",
        "category": "flora",
        "split": "train",
        "src": "flora/woodland-mushroom-cluster.png",
        "caption": "strawberryhollow. A cluster of three plump woodland mushrooms of varying heights with soft matte dusty-lavender caps, finely ribbed cream gills and thick ivory stalks nestled in a small cushion of sage-green moss, shown from an elevated three-quarter view against a plain warm ivory background.",
    },

    # =========================================================================
    # TRAIN — TERRAIN, STONE & WOOD (12)
    # =========================================================================
    {
        "image_id": "terrain-garden-base-001",
        "family_id": "garden_base",
        "category": "terrain",
        "split": "train",
        "src": "architecture/garden-base.png",
        "caption": "strawberryhollow. A shallow square garden ground tile topped with muted sage-green grass and scattered small grass tufts over a thin rounded brown earth base, shown from an elevated front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-ancient-trunk-001",
        "family_id": "ancient_trunk",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/ancient-trunk.png",
        "caption": "strawberryhollow. The massive fluted base of an ancient woodland oak trunk with warm furrowed brown bark, wide spreading buttress roots forming a dark cozy hollow arch and thick carpets of golden-green moss draped across the roots, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-balanced-pebble-cairn-001",
        "family_id": "pebble_cairn",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/balanced-pebble-cairn.png",
        "caption": "strawberryhollow. A stack of three smooth rounded river pebbles in muted lavender-slate and warm terracotta-brown tones with a bright tuft of velvety green moss nestled between the lower stones, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-bark-chip-curled-ribbon-001",
        "family_id": "bark_chip",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/bark-chip-curled-ribbon.png",
        "caption": "strawberryhollow. A single fallen strip of thick reddish-brown tree bark curled gracefully upward at one end, showing warm wood-grained inner fibers and rough layered outer bark, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-crest-and-arch-001",
        "family_id": "root_arch",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/crest-and-arch.png",
        "caption": "strawberryhollow. A natural woodland archway formed by gnarled twisted brown tree roots covered in lush moss cushions, tiny violet blossoms, small shelf mushrooms and a sprouting oak twig at the crest, shown from a front three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-curved-fallen-branch-001",
        "family_id": "fallen_branch",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/curved-fallen-branch.png",
        "caption": "strawberryhollow. An arched fallen woodland tree branch with warm textured brown bark, splintered pale-wood ends, a patch of velvety moss and a tiny sprouting green twig along the top, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-hollow-mossy-birch-log-001",
        "family_id": "birch_log",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/hollow-mossy-birch-log.png",
        "caption": "strawberryhollow. A short hollow silver-birch log tunnel with creamy peeling papery bark, dark horizontal lenticel markings, smooth warm honey-wood interior grain and a plush patch of golden-green moss on top, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-hollow-mossy-log-tunnel-001",
        "family_id": "mossy_log_tunnel",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/hollow-mossy-log-tunnel.png",
        "caption": "strawberryhollow. A thick hollow dark-oak log tunnel with furrowed warm brown bark, a smooth curved honey-wood interior passage and lush golden-green moss and small oak leaves carpeting the top, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-leaf-relief-stepping-stone-001",
        "family_id": "stepping_stone",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/leaf-relief-stepping-stone.png",
        "caption": "strawberryhollow. A flat rounded cool gray-slate garden stepping stone with gently weathered edges and a delicate recessed relief carving of a leafy botanical sprig across its smooth matte top surface, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-mossy-creek-boulder-001",
        "family_id": "mossy_creek_boulder",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/mossy-creek-boulder.png",
        "caption": "strawberryhollow. A low smooth rounded lavender-slate creek boulder topped with a plush velvety blanket of golden-green moss dotted with clover leaves and tiny white flowers, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-mossy-river-waystone-001",
        "family_id": "river_waystone",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/mossy-river-waystone.png",
        "caption": "strawberryhollow. An upright rounded weathered slate-gray standing stone marker carved with a clean three-leaf sprig emblem on the front and draped with bright green moss along its upper left shoulder, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-water-root-001",
        "family_id": "water_root",
        "category": "terrain",
        "split": "train",
        "src": "terrain-stone/water-root.png",
        "caption": "strawberryhollow. A sweeping gnarled woodland tree root arching downward with dark damp lower tips, lush golden-green moss along its spine, tiny purple flowers and small sprouting oak leaves, shown from an elevated three-quarter view against a plain warm ivory background.",
    },

    # =========================================================================
    # TRAIN — WOODLAND CREATURES (10)
    # =========================================================================
    {
        "image_id": "creature-bumblebee-001",
        "family_id": "bumblebee",
        "category": "creature",
        "split": "train",
        "src": "creatures/bumblebee.png",
        "caption": "strawberryhollow. A plump friendly woodland bumblebee with soft velvety golden-yellow and dark-brown striped fur, a cream rounded face with warm dark eyes and rosy cheeks, curved brown antennae, four segmented brown legs dusted with yellow pollen, and translucent veined iridescent wings, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-caterpillar-001",
        "family_id": "caterpillar",
        "category": "creature",
        "split": "train",
        "src": "creatures/caterpillar.png",
        "caption": "strawberryhollow. A chubby segmented soft sage-green woodland caterpillar with a pale cream side stripe, stubby rounded prolegs, gentle dark eyes and two short rounded antennae, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-creek-frog-001",
        "family_id": "creek_frog",
        "category": "creature",
        "split": "train",
        "src": "creatures/creek-frog.png",
        "caption": "strawberryhollow. A plump gentle sitting creek frog with soft matte sage-green and buttercream-yellow skin, faint olive back speckles, rounded webbed toes and large warm dark eyes with a friendly smile, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-damselfly-001",
        "family_id": "damselfly",
        "category": "creature",
        "split": "train",
        "src": "creatures/damselfly.png",
        "caption": "strawberryhollow. A slender stylized woodland damselfly with a segmented teal-and-cream striped abdomen, gentle large dark eyes, rounded jointed legs and delicate translucent veined iridescent wings angled back, shown from a three-quarter side view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-dew-spider-001",
        "family_id": "dew_spider",
        "category": "creature",
        "split": "train",
        "src": "creatures/dew-spider.png",
        "caption": "strawberryhollow. A friendly fuzzy woodland garden spider with a plump olive-and-lavender patterned abdomen topped with tiny moss tufts, soft striped fuzzy legs and gentle wide dark eyes, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-firefly-001",
        "family_id": "firefly",
        "category": "creature",
        "split": "train",
        "src": "creatures/firefly.png",
        "caption": "strawberryhollow. A cute rounded woodland firefly beetle with veined olive-green leaf-like wing cases, a warm honey-brown head and legs, curved segmented antennae, gentle dark eyes and a softly glowing pale yellow-green lantern abdomen underneath, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-jumping-spider-001",
        "family_id": "jumping_spider",
        "category": "creature",
        "split": "train",
        "src": "creatures/jumping-spider.png",
        "caption": "strawberryhollow. A tiny adorable fuzzy jumping spider covered in velvety plum-purple and cream striped fur, with rounded fuzzy leg tips and gleaming warm dark forward-facing eyes, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-ladybug-001",
        "family_id": "ladybug",
        "category": "creature",
        "split": "train",
        "src": "creatures/ladybug.png",
        "caption": "strawberryhollow. A plump friendly woodland ladybug with a glossy warm coral-red domed shell spotted with dark charcoal dots, a matte charcoal-and-cream rounded face with rosy cheeks and gentle dark eyes, curved antennae and six dark rounded legs, shown from an elevated three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-pond-skater-001",
        "family_id": "pond_skater",
        "category": "creature",
        "split": "train",
        "src": "creatures/pond-skater.png",
        "caption": "strawberryhollow. A graceful stylized woodland pond skater insect with a sleek olive-green and soft lavender body, delicate translucent folded wings, curved antennae, friendly dark eyes and long slender jointed legs poised for gliding, shown from a three-quarter side view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-silk-moth-001",
        "family_id": "silk_moth",
        "category": "creature",
        "split": "train",
        "src": "creatures/silk-moth.png",
        "caption": "strawberryhollow. A fluffy pastel woodland silk moth with a plush cream-white furry collar and body, feathery tan antennae, gentle dark eyes and broad velvety dusty-lavender wings patterned with pale crescent markings, shown from an elevated three-quarter view against a plain warm ivory background.",
    },

    # =========================================================================
    # HOLDOUT — FROZEN UNSEEN EVALUATION SET (12)
    # =========================================================================
    {
        "image_id": "flora-daisy-vase-001",
        "family_id": "daisy_vase",
        "category": "prop",
        "split": "holdout",
        "src": "furniture-props/daisy-vase.png",
        "caption": "strawberryhollow. A small pear-shaped sage-green glazed ceramic bud vase with a painted white flower motif on the front, holding a single white daisy with a golden center and one green leaf, shown from an elevated front view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-cubby-cabinet-001",
        "family_id": "cubby_cabinet",
        "category": "furniture",
        "split": "holdout",
        "src": "furniture-props/cubby-cabinet.png",
        "caption": "strawberryhollow. A low rectangular honey wood open cubby cabinet with a single wide empty compartment, planked back wall and four short stubby feet, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "furn-round-stool-001",
        "family_id": "round_stool",
        "category": "furniture",
        "split": "holdout",
        "src": "furniture-props/round-stool.png",
        "caption": "strawberryhollow. A small round three-legged honey wood milking stool with a thick circular planked seat and three slightly splayed rounded wooden legs, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "arch-room-floor-001",
        "family_id": "room_floor",
        "category": "architecture",
        "split": "holdout",
        "src": "architecture/room-floor.png",
        "caption": "strawberryhollow. A thin square wooden cottage floor tile made of pale honey birch planks with softly beveled edges, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-arrange-sign-001",
        "family_id": "arrange_signage",
        "category": "prop",
        "split": "holdout",
        "src": "furniture-props/arrange-sign.png",
        "caption": "strawberryhollow. A short freestanding wooden garden signpost with an angled brace and a hanging slatted wooden sign suspended by brass chains, featuring a carved blue-tipped paintbrush emblem, shown from a three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-arrange-badge-001",
        "family_id": "arrange_signage",
        "category": "prop",
        "split": "holdout",
        "src": "furniture-props/arrange-badge.png",
        "caption": "strawberryhollow. A round wooden medallion plaque with a raised rim and a carved blue-handled paintbrush icon with cream bristles at the center, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-bee-grooming-perch-001",
        "family_id": "bee_grooming_perch",
        "category": "prop",
        "split": "holdout",
        "src": "furniture-props/bee-grooming-perch.png",
        "caption": "strawberryhollow. A whimsical fairy woodland chair made from twisted twigs with a cupped sage-green leaf seat, a tiny carved wooden comb rack and cup along the back rest and strawberry blossoms at the tripod feet, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "prop-silk-weaving-frame-001",
        "family_id": "silk_weaving_frame",
        "category": "prop",
        "split": "holdout",
        "src": "furniture-props/silk-weaving-frame.png",
        "caption": "strawberryhollow. A small triangular A-frame fairy loom lashed from mossy woodland twigs holding a stretched cream silk weave decorated with a scalloped dusty-pink petal tapestry pattern, shown from a slight three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "flora-fallen-blossom-bowl-001",
        "family_id": "fallen_blossom_bowl",
        "category": "flora",
        "split": "holdout",
        "src": "flora/fallen-blossom-bowl.png",
        "caption": "strawberryhollow. A single wide upturned purple woodland bellflower blossom resting like a soft scalloped petal bowl with tiny pale yellow stamens inside, shown from an elevated three-quarter view against a plain warm ivory background.",
    },
    {
        "image_id": "terrain-twig-and-pebble-cairn-001",
        "family_id": "twig_pebble_cairn",
        "category": "terrain",
        "split": "holdout",
        "src": "terrain-stone/twig-and-pebble-cairn.png",
        "caption": "strawberryhollow. Three stacked rounded lavender-slate pebbles dotted with green moss and bound tightly with woven straw cord to an upright forked leafy woodland twig, shown from a three-quarter front view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-woodland-snail-001",
        "family_id": "woodland_snail",
        "category": "creature",
        "split": "holdout",
        "src": "creatures/woodland-snail.png",
        "caption": "strawberryhollow. A gentle woodland snail with a textured dusty-lavender and cream soft body, two upright eye stalks and a ribbed warm honey-brown coiled spiral shell, shown from a three-quarter side view against a plain warm ivory background.",
    },
    {
        "image_id": "creature-woodlouse-001",
        "family_id": "woodlouse",
        "category": "creature",
        "split": "holdout",
        "src": "creatures/woodlouse.png",
        "caption": "strawberryhollow. A cute rounded segmented slate-blue woodland woodlouse with overlapping matte armored shell plates, soft pale undersides, jointed legs, curved antennae and gentle dark eyes, shown from an elevated three-quarter front view against a plain warm ivory background.",
    },
]

# Completely unseen benchmark suite for v1.1 (mix of v1 carryovers + brand-new unseen subjects)
BENCHMARK_PROMPTS_V1_1 = [
    ("rootwood_stool", "furniture", "strawberryhollow. A small woodland stool with a gently concave cream wooden seat and three curved root-shaped honey wood legs with clear open space between them, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("leaf_roof_cottage", "architecture", "strawberryhollow. A small woodland garden workshop cottage with a curled sage-leaf shingled roof, cream plaster walls, and a single arched honey wood door, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("teacup_saucer", "prop", "strawberryhollow. A plump speckled cream ceramic teacup resting on a matching saucer with a painted dusty-rose wildflower motif on the side, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("mossy_mailbox", "prop", "strawberryhollow. A tiny fairy woodland mailbox carved from a curved honey wood log on a mossy twig post, topped with a shingled leaf lid and a tiny brass flag, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("blackberry_bramble", "flora", "strawberryhollow. A compact arching woodland blackberry bramble bush with velvety serrated sage-green leaves, two small pale pink blossoms and clusters of glossy deep plum-black blackberries, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("toadstool_teapot", "prop", "strawberryhollow. A plump ceramic storybook teapot shaped like a spotted cream-and-terracotta toadstool with a curved twig handle, short spout and small mossy leaf accent on the lid, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("arched_stone_gate", "architecture", "strawberryhollow. A small fairy garden archway built from stacked smooth cool slate stones draped with velvety golden-green moss and tiny lavender wildflowers, with a low arched honey wood gate slightly ajar, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
    ("spotted_garden_beetle", "creature", "strawberryhollow. A plump friendly woodland garden beetle with a satin-matte forest-green and amber speckled shell, gentle warm dark eyes, short curved antennae and six rounded brown legs, single complete asset, elevated three-quarter view against a plain warm ivory background, soft contact shadow."),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if V1_1_ROOT.exists():
        shutil.rmtree(V1_1_ROOT)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    (LORA_ROOT / "benchmarks").mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    counts = {"train": 0, "holdout": 0}
    cat_counts = {}

    seen_ids = set()
    for item in ITEMS:
        if item["image_id"] in seen_ids:
            raise ValueError(f"Duplicate image_id: {item['image_id']}")
        seen_ids.add(item["image_id"])

        src_path = ORIG_ROOT / item["src"]
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source image: {src_path}")

        dest_dir = TRAIN_DIR if item["split"] == "train" else HOLDOUT_DIR
        dest_img = dest_dir / f"{item['image_id']}.png"
        dest_txt = dest_dir / f"{item['image_id']}.txt"

        shutil.copy2(src_path, dest_img)
        dest_txt.write_text(item["caption"], encoding="utf-8", newline="\n")

        counts[item["split"]] += 1
        if item["split"] == "train":
            cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1

        manifest_rows.append(
            {
                "image_id": item["image_id"],
                "family_id": item["family_id"],
                "category": item["category"],
                "split": item["split"],
                "source_relpath": f"originals/{item['src']}",
                "dataset_relpath": str(dest_img.relative_to(LORA_ROOT)).replace("\\", "/"),
                "sha256": sha256_file(dest_img),
                "caption_preview": item["caption"][:80] + "...",
            }
        )

    manifest_path = V1_1_ROOT / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    prompts_path = LORA_ROOT / "benchmarks" / "prompts_v1_1.csv"
    with prompts_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["asset_id", "category", "prompt_v1_1"])
        for row in BENCHMARK_PROMPTS_V1_1:
            writer.writerow(row)

    print("Dataset v1.1 built successfully:")
    print(f"  train:   {counts['train']} image+caption pairs -> {TRAIN_DIR}")
    for cat in sorted(cat_counts):
        print(f"    - {cat}: {cat_counts[cat]}")
    print(f"  holdout: {counts['holdout']} image+caption pairs -> {HOLDOUT_DIR}")
    print(f"  manifest -> {manifest_path}")
    print(f"  prompts  -> {prompts_path}")


if __name__ == "__main__":
    main()
