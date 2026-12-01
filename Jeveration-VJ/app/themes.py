"""Subjects for the pictures between words. Per music style: its own list of about 50 to 70 (with the looks that suit
the style) and a few templates that turn any of the 500 creatures and things below into something of that style ('neon
fox', 'skeletal fox', 'fox wearing a gold chain'), so every style has thousands to draw from; with 15 to 20 per style
the same few came back again and again."""

import random

from words import CREATURE_WORDS


def article(phrase: str) -> str:
    """'axolotl' -> 'an axolotl', 'unicorn' -> 'a unicorn', 'hourglass' -> 'an hourglass', '8-bit fox' -> 'an 8-bit fox'"""
    vowel = (phrase[0] in "aeio8" or (phrase[0] == "u" and not phrase.startswith(("uni", "uku", "use")))
             or phrase.startswith(("hour", "11-", "18-")))
    return ("an " if vowel else "a ") + phrase


def plural(phrase: str) -> bool:
    """'strangers', 'glowing eyes': no 'a' in front ('glass', 'lotus', 'iris' are one)"""
    last = phrase.split()[-1] if phrase.split() else ""
    return last.endswith("s") and not last.endswith(("ss", "us", "is"))


def _words(text: str) -> list[str]:
    return [w.strip() for w in text.replace("\n", " ").split(",") if w.strip()]


def _a(text: str) -> list[str]:
    """'axolotl, red panda, hourglass' -> ['an axolotl', 'a red panda', 'an hourglass']"""
    return [article(w) for w in _words(text)]


# per music family: subjects and the looks that fit
THEMES = {
    "electronic": (["a pulsing neon ring", "a glowing wireframe tunnel", "a spinning neon cube", "laser beams in a grid",
                    "a glowing disco ball", "an explosion of colorful light", "a neon pyramid", "a chrome robot head",
                    "a holographic dolphin", "a neon jellyfish", "glowing equalizer bars of light",
                    "a crystal sphere with lightning inside", "a neon palm tree", "a glowing DJ turntable",
                    "a cyber dragon made of circuits", "a floating eye with neon rings", "a geometric neon flower",
                    "a glowing sound wave", "an astronaut with a neon visor", "a neon tiger"] + _a("""
        neon hummingbird, circuit board owl, holographic butterfly, neon koi fish, glowing synthesizer, dancing robot,
        cyber wolf, neon octopus, pair of glowing headphones, plasma ball, neon serpent, digital phoenix, glowing hexagon,
        neon rose, chrome skull with headphones, laser harp, neon panther, glowing flying saucer, light-up sneaker,
        tower of glowing speakers, glowing crystal shard, robotic hand, holographic whale, glowing mushroom,
        tree made of circuits, neon lightning bolt, fractal star, glowing DNA helix, neon stag, cyber samurai,
        neon fox, mirror ball planet, glowing cassette tape, neon cat with headphones, laser eye, chrome dolphin,
        glowing jellyfish of pixels, neon chameleon, glowing vinyl record, spinning galaxy of lights"""),
                   ["neon", "cyber", "holo", "electric", "chrome"]),
    "rock": (["a burning guitar", "lightning bolts", "a flaming skull", "an electric storm", "a roaring lion",
              "a motorcycle in flames", "a stone giant", "a screaming eagle", "a burning drum kit",
              "a wolf howling at the moon", "an erupting volcano", "a black raven", "a thunderbird", "a broken chain",
              "a crashing wave", "a rock tower struck by lightning", "a fire-breathing dragon", "a skull with wings",
              "a burning rose", "a wild horse in a storm"] + _a("""
        guitar amplifier on fire, leather jacket with spikes, skull with a bandana, vintage microphone stand,
        electric guitar with lightning, flaming motorcycle helmet, burning heart with a dagger, scorpion, rattlesnake,
        broken guitar, thundercloud, bull with burning horns, pirate flag, black panther, stack of amplifiers,
        burning match, muscle car, wolf made of lightning, tiger with lightning, diving falcon, pair of dice on fire,
        rose with thorns, bat, jukebox, old pickup truck, desert cactus, coyote howling, cobra, hand making the rock sign,
        drumstick on fire, iron horseshoe, eagle with spread wings, lion head, rusty anchor, steel chain heart"""),
             ["fire", "electric", "smoke", "photo", "chrome"]),
    "metal": (["a dragon of fire", "a flaming skull", "a burning sword", "a demon mask", "a knight in black armor",
               "a spiked iron crown", "a raven with burning eyes", "a skeleton warrior", "a hammer striking sparks",
               "a black castle in a storm", "a horned helmet", "a serpent of fire", "a burning anvil",
               "a war axe in flames", "a wolf skull"] + _a("""
        dark knight on a horse, gargoyle, hydra, minotaur, reaper with a scythe, throne of bones, cracked moon,
        iron gauntlet, dragon skull, hellhound, demon with horns, giant serpent, black wolf with red eyes,
        viking ship in a storm, viking warrior, dark sorcerer, winged demon, crown of bones, giant spider, werewolf,
        skull candle, cursed sword, phoenix of black fire, stone golem, war drum, medieval helmet, chained beast,
        kraken, skeleton king, lightning dragon, iron skull, burning tree, black stallion, volcano god, battle shield,
        sea serpent, raven skull, obsidian dagger, flaming chariot"""),
              ["fire", "electric", "smoke", "gold"]),
    "pop": (["a glowing heart", "colorful bubbles", "a neon star", "a glowing butterfly", "a pink flamingo",
             "a rainbow lollipop", "a heart-shaped balloon", "a sparkling crown", "a cute kitten", "a glitter shoe",
             "a colorful parrot", "a dancing girl silhouette", "a bouquet of roses", "a candy heart",
             "a glowing microphone", "a smiling sun", "a unicorn", "fireworks"] + _a("""
        strawberry, cupcake, donut with sprinkles, pink convertible, roller skate, cherry, pair of heart-shaped sunglasses,
        cotton candy cloud, gummy bear, bubble gum bubble, pink leopard, glitter star, teddy bear, lipstick,
        perfume bottle, peacock, swan, hot air balloon, mermaid, swarm of butterflies, rainbow, cherry blossom branch,
        tower of macarons, ice cream cone, watermelon slice, sunflower, kitten in a teacup, bunny, panda, dolphin,
        seashell, pearl necklace, ballet shoe, magic wand, fairy, star-shaped balloon, pink cloud, rainbow cat,
        pastel dragon, ferris wheel, carousel horse, pineapple with sunglasses, flower crown, koi fish, hummingbird,
        corgi puppy, llama, axolotl, narwhal, pegasus, bubble tea, lemon, peach, disco roller skate"""),
            ["diffuse", "holo", "crystal", "liquid", "ink"]),
    "hiphop": (["a golden crown", "a glowing boombox", "graffiti made of light", "a gold chain",
                "a basketball on fire", "a lowrider car", "a spray paint can", "a golden microphone",
                "a city skyline at night", "golden sneakers", "a lion with a crown", "a vinyl record", "a diamond",
                "stacks of golden coins"] + _a("""
        diamond ring, luxury watch, sports car, skateboard, graffiti wall, basketball hoop, crown of diamonds,
        chess king, panther with a gold chain, gorilla in sunglasses, cassette tape, spinning turntable, subway train,
        fire hydrant, street lamp, pair of headphones, bulldog, cobra, lion head, money bag, private jet, yacht,
        champagne bottle, golden trophy, hoodie, baseball cap, tower of sneakers, spray-painted rose, neon city sign,
        golden eagle, tiger in sunglasses, golden dice, boxing glove, golden grill, motorcycle, palm tree at sunset,
        taxi, rooftop water tower, pigeon on a street lamp"""),
               ["gold", "chrome", "neon", "photo"]),
    "jazz": (["a golden saxophone", "swirls of golden smoke", "a glowing trumpet", "a double bass",
              "a piano in the rain", "a cocktail glass", "a vintage microphone", "a black cat", "a red velvet curtain",
              "a fedora hat", "a moonlit city street", "a spinning vinyl record", "a glowing cello"] + _a("""
        clarinet, trombone, snare drum with brushes, martini glass, pocket watch, vintage car, top hat,
        cat in a hat, neon bar sign, raindrop on glass, street light in the rain, paper moon, gramophone, typewriter,
        tuxedo, pearl necklace, golden bow tie, old radio, vintage camera, jukebox, feather boa, stage spotlight,
        whiskey glass, rose on a piano, fountain pen, upright bass, vibraphone, flamingo in a bow tie, crescent moon,
        steam train, umbrella, old telephone, hourglass, silver flask, saxophone made of light, owl with glasses"""),
             ["liquid", "smoke", "gold", "ink"]),
    "classical": (["flowing silk ribbons of light", "a glowing violin", "a crystal chandelier", "a grand piano",
                   "a ballerina", "a marble statue", "a golden harp", "a swan on a lake", "a baroque palace",
                   "a cello", "a rose under a glass dome", "a butterfly of light", "a golden pocket watch"] + _a("""
        violin bow, conductor's baton, music sheet with flying notes, crystal swan, porcelain teacup, candelabra,
        angel statue, golden frame, ballet dancer in a tutu, peacock, white horse, fountain, marble column, hourglass,
        globe, quill pen, royal crown, rose window, pipe organ, golden carriage, lute, flute, french horn, harpsichord,
        crown on a velvet pillow, snow globe, music box ballerina, clockwork bird, chess queen, golden key,
        crystal glass, laurel wreath, lyre, porcelain vase, sleeping swan, golden bird cage"""),
                  ["liquid", "crystal", "gold", "diffuse"]),
    "ambient": (["a drifting nebula", "a glowing translucent jellyfish", "a floating crystal", "a spiral galaxy",
                 "a glowing moon", "a floating island", "a whale swimming through stars", "a glowing lotus flower",
                 "a ringed planet", "a waterfall of light", "a glowing tree", "a drifting feather", "an aurora",
                 "a glowing deer", "a crystal cave", "a lighthouse in the fog"] + _a("""
        nebula butterfly, glowing orb, comet, moon jellyfish, crystal lotus, manta ray in space, glowing koi,
        floating lantern, mountain in the mist, glowing fern, swarm of fireflies, dandelion, sleeping fox, white owl,
        glowing seashell, water drop, cloud whale, glowing mushroom, tree of light, frozen lake, iceberg, sand dune,
        crescent moon, constellation, floating rock, soap bubble, pearl, hourglass with stars, stack of stones,
        bonsai tree, paper crane, sea turtle, snow leopard, snowflake, glowing jellyfish swarm, nautilus shell,
        glass orb with a forest inside, polar bear on an ice floe"""),
                ["space", "cosmic", "diffuse", "crystal"]),
    "piano": (["glowing piano keys", "falling drops of light", "a moonlit feather", "a glowing grand piano",
               "a paper boat", "a candle flame", "rain on a window", "a pocket watch", "a white rose", "a snowflake",
               "a glowing music box", "a sleeping cat", "a dandelion seed", "a lantern on a lake"] + _a("""
        falling leaf, teacup, umbrella in the rain, hummingbird, swan, glowing book, quill, sheet of music,
        moon over water, snowy branch, single feather, glass of water, raindrop, paper airplane, cherry blossom,
        sleeping kitten, little bird, lighthouse, old clock, key, glowing letter, butterfly on a flower,
        dewdrop on a leaf, moth, winter cabin, frozen rose, glass heart, heart-shaped locket, violin, origami crane,
        robin, lily on a pond, star in a jar, open window with curtains"""),
              ["diffuse", "crystal", "ink", "smoke"]),
    "world": (["a glowing palm tree", "a colorful parrot", "a dancing flame", "a glowing flower",
               "a sunset over the ocean", "a toucan", "a wooden drum", "a sea turtle", "a hibiscus flower",
               "an elephant", "a tiger", "a hot air balloon", "a pineapple", "a lion", "a colorful mask"] + _a("""
        llama, camel, cactus, sombrero, pair of maracas, guitar with flowers, steel drum, coconut, macaw, chameleon,
        jaguar, hummingbird, lotus, sitar, djembe drum, mandala, dreamcatcher, totem pole, koi, paper lantern,
        sugar skull, tribal mask, monkey, giraffe, zebra, baobab tree, pyramid, sailing ship, banjo, cowboy boot,
        horseshoe, buffalo, sunflower, kangaroo, mango, accordion, dancing dragon, conch shell, bird of paradise"""),
              ["diffuse", "ink", "fire", "liquid"]),
    "game": (["a glowing pixel art spaceship", "a neon arcade joystick", "a retro pixel dragon", "glowing 8-bit stars",
              "a pixel art heart", "a retro game controller", "a pixel mushroom", "a pixel art knight",
              "a pixel alien", "a pixel coin", "a pixel ghost", "a retro rocket", "a pixel cat", "a pixel sword",
              "a pixel castle"] + _a("""
        pixel power-up star, pixel slime, pixel robot, pixel treasure chest, pixel potion, pixel bomb, pixel key,
        retro arcade cabinet, pixel flying saucer, pixel cloud, pixel tree, pixel crown, pixel shield, pixel wizard,
        pixel frog, pixel dinosaur, pixel penguin, pixel race car, pixel planet, pixel bat, pixel skull, pixel cherry,
        pixel diamond, pixel flower, pixel fish, pixel ninja, pixel dragon egg, game cartridge, handheld console,
        pixel octopus, pixel pirate ship, pixel fox, pixel heart container, pixel snake, pixel owl"""),
             ["neon", "cyber", "electric", "holo"]),
}

# the library: creatures and things, without "a"; the style templates put them into the style
CREATURES = _words("""
axolotl, chameleon, red panda, snow leopard, arctic fox, fennec fox, hedgehog, otter, sea otter, beaver, raccoon,
koala, sloth, lemur, meerkat, capybara, alpaca, llama, camel, giraffe, zebra, rhinoceros, hippo, elephant, mammoth,
bison, moose, reindeer, stag, gazelle, kangaroo, platypus, armadillo, pangolin, anteater, tapir, okapi, gorilla,
orangutan, chimpanzee, mandrill, tiger, lion, cheetah, jaguar, leopard, black panther, lynx, wolf, coyote, hyena,
grizzly bear, polar bear, panda, rabbit, hare, squirrel, chipmunk, mouse, hamster, bat, horse, pony, donkey, bull,
goat, ram, sheep, pig, wild boar, husky, dalmatian, corgi, pug, poodle, greyhound, golden retriever, shiba inu,
black cat, siamese cat, maine coon cat, sphynx cat, tabby kitten, frog, tree frog, salamander, gecko, iguana,
komodo dragon, crocodile, turtle, tortoise, cobra, python, t-rex, triceratops, stegosaurus, brachiosaurus,
pterodactyl, velociraptor, owl, snowy owl, eagle, hawk, falcon, raven, crow, magpie, peacock, flamingo, parrot, macaw,
cockatoo, toucan, hummingbird, kingfisher, swan, pelican, penguin, puffin, albatross, heron, crane, stork, ostrich,
emu, rooster, chick, duckling, goose, dove, robin, woodpecker, vulture, condor, whale, humpback whale, orca, dolphin,
narwhal, shark, hammerhead shark, manta ray, stingray, octopus, squid, nautilus, jellyfish, seahorse, starfish,
sea turtle, crab, lobster, shrimp, clownfish, pufferfish, anglerfish, koi fish, goldfish, swordfish, walrus, seal,
sea lion, butterfly, monarch butterfly, moth, luna moth, dragonfly, firefly, ladybug, bee, bumblebee, stag beetle,
scarab, grasshopper, praying mantis, ant, spider, scorpion, snail, caterpillar, dragon, baby dragon, unicorn, pegasus,
phoenix, griffin, kraken, hydra, sea serpent, mermaid, fairy, pixie, elf, dwarf, troll, goblin, ogre, cyclops,
centaur, minotaur, sphinx, yeti, werewolf, vampire, ghost, wizard, witch, sorceress, knight, samurai, ninja, pirate,
viking, astronaut, robot, android, cyborg, alien, golem, gargoyle, genie, mummy, skeleton, scarecrow, garden gnome,
angel, nine-tailed fox, thunderbird, chimera, jackalope, sea dragon, fire salamander, ice giant, forest spirit
""")
THINGS = _words("""
planet, ringed planet, moon, crescent moon, sun, comet, meteor, asteroid, galaxy, nebula, black hole, satellite,
space station, rocket, spaceship, flying saucer, astronaut helmet, telescope, lunar rover, oak tree,
cherry blossom tree, bonsai tree, palm tree, weeping willow, baobab tree, cactus, sunflower, rose, tulip, lotus, orchid,
lily, daisy, poppy, dandelion, fly agaric mushroom, fern, four-leaf clover, maple leaf, pine cone, acorn,
crystal cluster, amethyst geode, diamond, ruby, emerald, volcano, snowy mountain, iceberg, waterfall, rainbow,
thundercloud, lightning bolt, tornado, snowflake, raindrop, ocean wave, tropical island, coral reef, seashell,
strawberry, cherry, apple, pear, banana, pineapple, watermelon, lemon, orange, kiwi, bunch of grapes, mango, peach,
coconut, avocado, pumpkin, carrot, chili pepper, corn cob, cupcake, donut, croissant, pretzel, pizza, burger,
hot dog, taco, sushi roll, bowl of ramen, ice cream cone, popsicle, lollipop, candy cane, gummy bear, chocolate bar,
macaron, birthday cake, stack of pancakes, waffle, cookie, bucket of popcorn, cotton candy, milkshake, coffee cup,
teapot, bubble tea, honey jar, wedge of cheese, fried egg, cocktail, champagne glass, crown, tiara, treasure chest,
gold coin, key, padlock, hourglass, pocket watch, alarm clock, compass, globe, lantern, candle, oil lamp, chandelier,
disco ball, mirror, crystal ball, magic wand, potion bottle, spell book, scroll, treasure map, feather quill,
typewriter, gramophone, radio, television, camera, film camera, cassette tape, vinyl record, pair of headphones,
microphone, boombox, jukebox, arcade machine, game controller, toy robot, teddy bear, rubber duck, kite, balloon,
hot air balloon, paper plane, paper boat, origami crane, umbrella, top hat, cowboy hat, flower crown, venetian mask,
pair of sunglasses, sneaker, high heel, boot, ballet shoe, roller skate, skateboard, surfboard, bicycle, motorcycle,
vintage car, race car, monster truck, tractor, double-decker bus, tram, steam train, submarine, sailing ship,
pirate ship, viking ship, canoe, helicopter, biplane, airship, anchor, ship's wheel, lighthouse, windmill, castle,
tower, pyramid, temple, pagoda, igloo, treehouse, cottage, carousel, ferris wheel, roller coaster, fountain, statue,
bell, chess knight, chess queen, pair of dice, playing card, trophy, medal, shield, sword, bow and arrow, battle axe,
hammer, anvil, gear, light bulb, magnet, robot arm, drone, traffic light, fire hydrant, mailbox, phone booth,
street lamp, neon sign, snow globe, music box, piggy bank, bird cage, dreamcatcher, guitar, electric guitar,
bass guitar, violin, cello, double bass, harp, grand piano, pipe organ, accordion, trumpet, trombone, tuba,
saxophone, clarinet, flute, harmonica, drum kit, snare drum, bongo drums, tambourine, xylophone, synthesizer, banjo,
ukulele, sitar, bagpipes, gong, skull, heart, eye, hand, wing, feather, bone, tooth, rose bouquet, lotus lamp
""")
EVERYTHING = CREATURES + THINGS

# per style: templates for creatures and for things ("{}" is the word)
TEMPLATES = {
    "electronic": (["neon {}", "robotic {}", "holographic {}", "{} made of circuit boards", "cyber {} with glowing eyes",
                    "{} made of laser light", "wireframe {}", "chrome {}"],
                   ["neon {}", "holographic {}", "glowing wireframe {}", "{} made of laser light", "chrome {}",
                    "pixelated glowing {}", "{} made of circuit boards"]),
    "rock": (["{} with lightning around it", "flaming {}", "{} in a leather jacket", "roaring {}",
              "{} with a skull tattoo", "{} in a thunderstorm"],
             ["flaming {}", "{} struck by lightning", "burning {}", "{} wrapped in chains", "smashed {}",
              "{} with a skull painted on it"]),
    "metal": (["skeletal {}", "armored {}", "demonic {}", "{} with burning eyes", "undead {}", "{} made of black iron",
               "{} with horns"],
              ["spiked iron {}", "burning {}", "{} made of bones", "cursed {}", "obsidian {}", "{} wrapped in chains"]),
    "pop": (["cute {}", "sparkly {}", "{} with heart-shaped sunglasses", "pastel {}", "{} made of candy", "fluffy {}",
             "{} with a flower crown", "{} with a glitter bow"],
            ["sparkly {}", "pastel {}", "{} made of candy", "heart-shaped {}", "glittering pink {}",
             "{} with rainbow sprinkles", "{} covered in flowers"]),
    "hiphop": (["{} wearing a gold chain", "{} in sunglasses and a cap", "golden {}", "{} with a diamond grill",
                "{} on a skateboard", "graffiti {}", "{} with a crown"],
               ["golden {}", "diamond-studded {}", "graffiti-covered {}", "chrome {}", "{} with a gold chain",
                "spray-painted {}"]),
    "jazz": (["{} playing the saxophone", "{} in a tuxedo", "{} in a fedora hat", "smoky {}", "{} with a trumpet",
              "{} at a piano"],
             ["vintage {}", "golden {}", "{} in a smoky bar", "art deco {}", "{} under a spotlight", "brass {}"]),
    "classical": (["porcelain {}", "{} carved from marble", "golden {}", "{} with a crown", "crystal {}",
                   "{} in a golden frame"],
                  ["crystal {}", "porcelain {}", "gilded {}", "{} carved from marble", "baroque {}",
                   "{} under a glass dome"]),
    "ambient": (["glowing translucent {}", "{} floating in space", "{} made of stars", "ethereal {}", "{} made of mist",
                 "sleeping {}"],
                ["glowing translucent {}", "{} floating in space", "{} made of stars", "crystal {}",
                 "{} drifting in the clouds", "{} made of light"]),
    "piano": (["paper {}", "tiny {}", "{} in the rain", "{} made of glass", "sleeping {}", "origami {}"],
              ["paper {}", "tiny {}", "{} in the rain", "{} made of glass", "{} in the moonlight", "origami {}"]),
    "world": (["colorful painted {}", "{} with flowers", "{} with tribal patterns", "{} in a jungle",
               "{} decorated with beads"],
              ["colorful painted {}", "{} with flowers", "carved wooden {}", "{} with mandala patterns", "woven {}"]),
    "game": (["pixel art {}", "8-bit {}", "voxel {}", "retro arcade {}", "low poly {}"],
             ["pixel art {}", "8-bit {}", "voxel {}", "low poly {}", "retro arcade {}"]),
}


def scramble(subject: str, creature: bool) -> str:
    """the subject doing something or changed: 'a neon fox' -> 'a neon fox sleeping', 'a burning guitar' -> 'a broken
    burning guitar' (the same words gave nearly the same picture, these change it)"""
    if creature:
        return f"{subject} {random.choice(ACTIONS)}"
    first, _, rest = subject.partition(" ")
    return article(random.choice(STATES).format(rest if first in ("a", "an") and rest else subject))


def _is_creature(subject: str) -> bool:
    return any(w in CREATURES or w in CREATURE_WORDS or w.rstrip("s") in CREATURE_WORDS for w in subject.split())


def subject_for(family: str | None, avoid=(), seen=()) -> tuple[str, str]:
    """a subject for the music style and the thing it is about ('a neon fox', 'fox'): 30 % from the style's own list,
    45 % a style template on any creature or thing, 25 % any creature or thing as it is; 40 % of them also do
    something or are changed (scramble). Without a style, the templates of a style at random. The thing should not be
    among avoid (the last ones), so 'neon fox' and 'pixel fox' do not come right after each other, and the subject not
    among seen (all shown so far): the same subject never comes twice."""
    own = THEMES[family][0] if family in THEMES else []
    templates = TEMPLATES[family if family in TEMPLATES else random.choice(list(TEMPLATES))]
    for _ in range(24):
        r = random.random()
        if own and r < 0.30:
            subject = key = random.choice(own)
            creature = _is_creature(subject)
        elif r < 0.75:
            creature = random.random() < 0.55
            key = random.choice(CREATURES if creature else THINGS)
            subject = article(random.choice(templates[0 if creature else 1]).format(key))
        else:
            key = random.choice(EVERYTHING)
            subject, creature = article(key), key in CREATURES
        if random.random() < 0.4:
            subject = scramble(subject, creature)
        if key not in avoid and subject not in seen:
            break
    return subject, key


# Another way to show a thing that was recognized, so it looks different each time it comes: Jeveration draws nearly the
# same picture for the same words, also from other random states (a glowing dog leapt the same way four times), while
# these words changed the picture every time (tested on dog, eagle, guitar)
# three of the first eight states were breaking ("broken" came again and again): more that are not
ACTIONS = ["sleeping", "running", "sitting", "leaping", "curled up", "turning around", "dancing", "with its eyes closed",
           "playing", "walking", "looking up at the sky", "spinning around"]
STATES = ["broken {}", "melting {}", "{} wrapped in vines", "{} in a glass dome", "{} covered in flowers",
          "{} frozen in ice", "{} shattering into shards", "{} floating in pieces", "{} in a soap bubble",
          "{} surrounded by butterflies", "{} covered in snow", "{} dissolving into stars", "{} in a whirlwind of petals",
          "{} under water with bubbles", "{} wrapped in ribbons of light", "{} on a floating island"]


def depict(thing: str, family: str | None, creature: bool) -> str | None:
    """a recognized thing shown another way: a template of the music style ('a neon dog'), what it does ('a glowing dog
    sleeping') or what happened to it ('a glowing guitar in a glass dome'); None: as it is ('a glowing dog')"""
    r = random.random()
    if r < 0.3:
        return None
    a = (lambda p: p) if plural(thing) else article
    if r < 0.65:
        templates = TEMPLATES.get(family or "") or random.choice(list(TEMPLATES.values()))
        return a(random.choice(templates[0 if creature else 1]).format(thing))
    if creature:
        return a(f"glowing {thing} {random.choice(ACTIONS)}")
    return a(random.choice(STATES).format(f"glowing {thing}"))


def similar_thing(key: str, avoid=()) -> str:
    """another thing of the same kind for a morph ('fox' -> 'owl', 'guitar' -> 'trumpet'), or "" when key is none of
    the library's creatures and things (a style's own subjects such as 'a dragon of fire')"""
    pool = CREATURES if key in CREATURES else THINGS if key in THINGS else []
    pool = [x for x in pool if x != key and x not in avoid]
    return random.choice(pool) if pool else ""


def swap_thing(phrase: str, old: str, new: str) -> str:
    """'a crimson fox made of glass' with 'owl' for 'fox' -> 'a crimson owl made of glass' (the article fits the word
    after it), or "" when old is not a word of the phrase"""
    words = phrase.split(" ")
    n = len(old.split(" "))
    for i in range(len(words) - n + 1):
        if " ".join(words[i:i + n]).rstrip(",") == old:
            words[i:i + n] = new.split(" ")
            out = " ".join(words)
            first, _, rest = out.partition(" ")
            return article(rest) if first in ("a", "an") and rest else out
    return ""
