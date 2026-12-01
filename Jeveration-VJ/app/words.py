"""Word lists for Jeveration-VJ: which heard words can be drawn, English first (German in german.py).

A transcription becomes a subject only through these lists (or a short call of one or two words): Jeveration draws
words it does not know as things as strange letters. listen.py scores the things of a line and takes the most likely
one; this file only says what each word is.
"""

# words that are never a thing to draw
STOP = set("""a an the and or but if then so to of in on at by for with from into onto over under up down out off
again more most some any all each every no not only own same than too very just also is are was were be been being
am do does did doing have has had having i me my we our you your he him his she her it its they them their this that
these those what which who whom whose when where why how here there now yes yeah okay ok oh hey hello hi please thank
thanks well like can could will would shall should may might must let get got go going come came see look say said
one two three lot thing things something anything nothing everything really maybe quite much many little bit says tell
tells told make makes made goes went give gives gave take takes took want wants know knows knew think thinks mean means
need needs wanna gonna gotta feel feels felt believe remember forget try tried keep kept leave call called turn put
show find found hold held live lived stay stop start wait talk ask bring work everybody somebody nobody anybody
everyone someone anyone ever never always forever still yet though through about around away back inside outside
without within because cause till until while today tomorrow yesterday bad good best better great nice fine sweet
right wrong true real sure last first next other another enough way kind sort part side ooh whoa uh mm la na da
ah ha hmm huh alright anymore tonight's baby's girl's yo uh-huh ay ayy hm mmm ooh-ooh la-la na-na whoa-oh woah yeah-yeah
same such own both few less least lot lots plenty whole half everything's nothing's gonna wanna gotta tryna lemme
gimme ain't aint cuz cos coz ya yall y'all ma pa mama papa daddy honey sugar darling dear babe""".split())

# colour, size, material and mood: they stay with the thing after them ("big red rocket")
ADJECTIVES = set("""red blue green yellow orange purple violet pink black white golden gold silver grey gray brown
turquoise crimson scarlet emerald azure indigo magenta cyan beige ivory bronze copper rainbow neon glowing shiny
bright dark big small giant tiny huge little old young new ancient happy sad angry crystal wooden metal frozen magic
burning flaming broken polar electric cosmic glittering sparkling shining fiery icy wild sleeping dancing flying
floating spinning hungry lonely lost broken holy wicked evil cute fluffy furry tall short long round empty heavy
mechanical robotic invisible transparent glass stone iron steel plastic paper velvet silk diamond pixel retro
futuristic tropical arctic underwater haunted enchanted mystic mysterious royal tiny colorful colourful pastel""".split())

# What can be drawn: concrete things a picture can show. Singular forms; plurals are found by the code.
# First the animals, creatures and figures: they can also sleep, run or leap (themes.ACTIONS)
CREATURE_WORDS = set("""
ant fly antelope ape armadillo baboon badger bat bear beaver bee beetle bison boar buffalo bull bulldog bunny butterfly
camel canary cat caterpillar cheetah chick chicken chimpanzee chipmunk cobra cockatoo cow coyote crab crane cricket
crocodile crow deer dinosaur dodo dog dolphin donkey dove dragonfly duck eagle eel elephant elk falcon ferret finch
firefly fish flamingo fox frog gazelle gecko giraffe goat goldfish goose gorilla grasshopper gull hamster hare hawk
hedgehog hen heron hippo hippopotamus hornet horse hummingbird hyena iguana jaguar jellyfish kangaroo kitten koala
ladybug lamb lemur leopard lion lizard llama lobster lynx macaw magpie mammoth manatee meerkat mole mongoose monkey
moose mosquito moth mouse mule narwhal newt nightingale octopus orangutan orca ostrich otter owl ox oyster panda
panther parrot peacock pelican penguin pig pigeon piranha platypus pony porcupine poodle puma puppy python rabbit
raccoon ram rat raven reindeer rhino rhinoceros robin rooster salamander salmon scorpion seagull seahorse seal shark
sheep shrimp skunk sloth slug snail snake sparrow spider squid squirrel starfish stingray stork swan tadpole tiger
toad tortoise toucan trout tuna turkey turtle viper vulture walrus wasp weasel whale wolf wombat woodpecker worm yak
zebra calf pup cub foal kitty cuckoo owlet butterfly beetle
dragon unicorn phoenix griffin pegasus mermaid kraken hydra centaur minotaur sphinx yeti goblin troll ogre gnome pixie
fairy elf dwarf giant cyclops werewolf vampire zombie ghost ghoul demon devil angel witch wizard sorcerer warlock
knight king queen prince princess emperor empress pharaoh samurai ninja pirate viking cowboy astronaut robot android
cyborg alien monster clown jester mummy skeleton skull reaper superhero hero villain spirit genie golem gargoyle
""".split())
DRAWABLE = CREATURE_WORDS | set("""
acorn avalanche bamboo beach berry blossom boulder branch bush cactus canyon cave cliff cloud clover comet coral
crater crystal daisy desert dew dune earth eclipse fern field flame flower fog forest fountain galaxy geyser glacier
grass hail hill iceberg island ivy jungle lagoon lake lava leaf lightning lily lotus maple marsh meadow meteor mist
moon moss mountain mushroom nebula oak oasis ocean orchid palm peak pebble petal pine planet pond poppy prairie
puddle rain rainbow raindrop reef river rock root rose sand savanna sea seashell seed shell shore sky snow snowflake
snowman star stone storm stream sun sunflower sunrise sunset swamp thorn thunder tide tornado tree tulip twig
valley vine volcano waterfall wave willow wind aurora asteroid universe cosmos constellation supernova hurricane
blizzard snowstorm thunderstorm iceberg glacier ice fire smoke ash ember spark rainforest canyon waterfall
apple apricot avocado bacon bagel banana blueberry bread broccoli burger burrito butter cabbage cake candy carrot
cereal cheese cherry chili chocolate coconut coffee cookie corn croissant cucumber cupcake donut doughnut dumpling
egg eggplant fries garlic grape grapefruit hamburger hotdog icecream jam jelly juice kiwi lemon lemonade lettuce lime
lollipop mango melon milk milkshake muffin noodle nut olive omelette onion orange pancake pasta peach peanut pear
pepper pickle pie pineapple pizza plum popcorn potato pretzel pudding pumpkin raspberry rice salad sandwich sausage
soup spaghetti steak strawberry sushi taco tea toast tomato waffle watermelon wine beer cocktail champagne whiskey
soda honey candy marshmallow macaron cherry
accordion airplane alarm anchor anvil apron armor arrow axe backpack bag ball balloon banjo barrel basket bathtub
battery bell belt bench bicycle bike binoculars blanket boat bone book boomerang boot bottle bowl box bracelet brick
bridge briefcase broom brush bubble bucket bulb bus button cage calculator calendar camera candle cannon canoe cap
car card carpet cart castle chain chair chalice chandelier chess chest chimney clock coin comb compass computer cone
crayon crown cup cupboard curtain cushion dagger desk diamond dice disc doll door drill drum dumbbell easel elevator
envelope fan feather fence flag flashlight flute fork frame gem gift glass glasses globe glove goblet guitar hammer
hammock harp hat headphones helicopter helmet horn hourglass jar jacket jewel joystick kettle key keyboard kite knife
ladder lamp lantern laptop lasso lens lighthouse lock locomotive magnet map mask medal microphone microscope mirror
motorcycle mug necklace needle net notebook oar orb paddle paintbrush pan paper parachute pen pencil piano pillow
pipe plate pot present prism puppet purse puzzle pyramid quill radio rake robot rocket rope rug ruler saddle sail
sailboat satellite saxophone scarf scissors scooter scroll sculpture shield ship shoe shovel skateboard ski
skyscraper sled sneaker snowboard sock sofa spaceship spear speaker spoon statue submarine suitcase sword
synthesizer table tablet tank teapot teddy telephone telescope television tent throne ticket toaster torch tower toy
tractor trampoline treasure trophy truck trumpet tuba typewriter ufo umbrella vase violin wagon wallet wand wheel
whistle windmill xylophone yacht yoyo zeppelin vinyl turntable cassette boombox jukebox disco laser hologram portal
amplifier tambourine cello clarinet cymbal gong harmonica lute mandolin oboe organ trombone ukulele bagpipe
cape cloak coat dress earring gown hoodie jeans kimono mitten pajamas robe sandal shirt skirt suit sunglasses
sweater tiara tie tuxedo uniform veil vest wig sneakers heels crown
airport apartment arcade arena attic bakery barn cabin cafe cathedral church circus city classroom colosseum cottage
diner dungeon factory farm fortress garage garden greenhouse harbor hospital hotel hut igloo kingdom labyrinth library
mansion market maze mill monastery mosque museum observatory palace pier playground restaurant ruins school shrine
stadium stage station subway supermarket temple theater town treehouse tunnel university village zoo nightclub
dancefloor rooftop alley house building skyline street road highway railway bridge
artist athlete baker ballerina bride chef clown dancer detective diver doctor drummer explorer farmer firefighter
fisherman gardener guitarist hunter juggler magician miner monk musician nurse painter pilot poet sailor scientist
singer skater soldier surfer teacher warrior dj rapper boxer racer climber skier
ambulance blimp bulldozer cab carriage convertible ferry firetruck glider jeep jet kayak limousine motorbike plane
raft racecar spacecraft starship taxi train tram van
eye hand heart lips mouth face skull bone brain tooth fist footprint fingerprint wing horn claw tail fang paw beard
circle cube sphere spiral triangle hexagon ring vortex mandala fractal ribbon confetti fireworks sparkle glitter
bubble explosion pixel kaleidoscope
basketball baseball football frisbee golf hockey racket soccer surfboard tennis volleyball controller trophy
man woman boy girl child children baby people person kid lady guy family couple crowd
bird animal insect water phone window watch bow pearl drone gun mother father brother sister friend grandma grandpa
soldier army queen
""".split())

# The pictures of abstract words, each with alternatives: the engine draws one of them every time the word comes (not
# one of the last half of them again): "feelings" came as butterflies every time, "voices" as a microphone. The
# recognition counts the key; the alternatives are only what is drawn. A key that is itself a thing to draw ('fire',
# 'rain', 'storm') only holds ways of showing that very thing; an abstract word with a symbol of its own gets a key of
# its own ('voice', 'wisdom'), so a sung 'microphone' or 'owl' stays what it is.
VARIANTS = {
    "heart": ["heart", "red roses", "swans forming a heart", "heart-shaped balloon", "lovebirds", "heart made of roses"],
    "colorful butterflies": ["colorful butterflies", "heart", "northern lights", "fireflies", "blooming lotus",
                             "swirling rainbow ribbons"],
    "starry night sky": ["starry night sky", "full moon", "city skyline at night", "shooting star", "crescent moon",
                         "night owl"],
    "dreamy clouds": ["dreamy clouds", "floating island", "dreamcatcher", "castle in the clouds", "hot air balloon"],
    "rays of light": ["rays of light", "lighthouse", "lantern", "prism with a rainbow", "candle flame"],
    "glowing spirit": ["glowing spirit", "phoenix", "angel wings", "lotus flower", "ghostly figure"],
    "clock": ["clock", "hourglass", "pocket watch", "melting clock"],
    "tree of life": ["tree of life", "blooming flower", "sprouting seedling", "butterfly leaving its cocoon"],
    "planet earth": ["planet earth", "globe", "planet with rings"],
    "musical notes": ["musical notes", "vinyl record", "headphones", "electric guitar", "piano keys", "boombox"],
    "fireworks": ["fireworks", "confetti", "sparklers", "party balloons"],
    "confetti": ["confetti", "disco ball", "party balloons", "fireworks"],
    "flying bird": ["flying bird", "eagle in flight", "open birdcage", "paper plane", "kite"],
    "broken heart": ["broken heart", "shattered glass heart", "wilted rose"],
    "teardrop": ["teardrop", "rain on a window", "crying eye"],
    "dark shadows": ["dark shadows", "raven", "haunted house", "black smoke"],
    "golden clouds": ["golden clouds", "stairway into the clouds", "angel", "pearly gates"],
    "lightning": ["lightning", "plasma ball", "tesla coil"],
    "magic sparkles": ["magic sparkles", "magic wand", "crystal ball", "wizard hat"],
    "red lips": ["red lips", "lipstick", "kissing lips"],
    "golden coins": ["golden coins", "treasure chest", "stack of dollar bills", "diamond"],
    "sun": ["sun", "sunflower", "sunrise over the sea"],
    "sunrise": ["sunrise", "rooster", "steaming coffee cup"],
    # "minds" came as the brain every time
    "human brain": ["human brain", "maze", "light bulb", "spiral galaxy", "chess pieces", "thought bubbles"],
    # "voices" came as a microphone every time, only shown another way
    "voice": ["microphone", "face with an open mouth singing", "open mouth singing", "singing red lips",
              "singer with closed eyes", "sound waves coming out of a mouth", "singing bird", "choir of singers",
              "gramophone horn", "megaphone", "opera singer", "lips whispering into an ear", "parrot", "vintage radio"],
    "rhythm": ["drum", "drum kit", "drumsticks", "metronome", "dancing feet", "speaker with pulsing rings"],
    "bass": ["speaker", "bass guitar", "subwoofer", "double bass", "speaker with pulsing rings"],
    "sound waves": ["sound waves", "speaker", "gramophone", "headphones", "ripples on water", "tuning fork"],
    "dance": ["dancer", "ballet dancer", "breakdancer", "couple dancing tango", "disco dancer", "dancing shoes",
              "dance floor with colored lights"],
    "club": ["nightclub", "disco ball", "two turntables", "dance floor with laser beams", "crowd with raised hands"],
    "drink": ["cocktail", "champagne glasses", "whisky glass with ice", "colorful cocktails", "beer mug"],
    "wisdom": ["owl", "old books", "wise old man with a long beard", "ancient tree", "oil lamp", "crystal ball"],
    "old books": ["old books", "library", "owl", "light bulb", "globe", "telescope"],
    "chance": ["dice", "playing cards", "roulette wheel", "spinning coin", "wheel of fortune"],
    "game": ["dice", "game controller", "chess board", "playing cards", "arcade machine"],
    "four leaf clover": ["four leaf clover", "horseshoe", "lucky cat statue", "shooting star", "ladybug"],
    "death": ["skull", "grim reaper", "black rose", "raven on a gravestone", "hourglass running out", "withered tree"],
    "hell": ["flames", "river of lava", "devil mask", "fiery cave", "burning gates"],
    "red liquid splash": ["red liquid splash", "red ink swirling in water", "single red drop", "red paint splatter"],
    "red flames": ["red flames", "rose on fire", "tango dancers", "burning heart", "red silk"],
    "fire": ["fire", "campfire", "burning torch", "wall of flames", "fire tornado", "burning match"],
    "rain": ["rain", "rain on a window", "rainy street at night", "umbrella in the rain", "raindrops on leaves"],
    "thunder": ["thunder", "lightning over the sea", "dark thunderclouds", "thunderstorm over a city"],
    "storm": ["storm", "stormy sea with high waves", "tornado", "storm clouds over a field", "lighthouse in a storm"],
    "swirling storm": ["swirling storm", "tornado", "exploding paint", "shattered glass", "tangled wires"],
    "swirling vortex": ["swirling vortex", "melting clock", "top hat with playing cards", "kaleidoscope pattern",
                        "spinning carousel"],
    "moonlight": ["moon", "full moon over the sea", "moonlit lake", "wolf howling at the moon",
                  "moonlight through a window"],
    "starlight": ["stars", "shooting stars", "milky way", "starry sky over mountains", "fireflies"],
    "outer space": ["galaxy", "astronaut floating in space", "planet with rings", "nebula", "rocket in space",
                    "space station"],
    "starry sky": ["starry sky", "northern lights", "waterfall", "glowing jellyfish", "child looking at the stars"],
    "sunny sky": ["sunny sky", "sunflower field", "blue sky with white clouds", "sunny meadow"],
    "sunset": ["sunset", "sunset over the sea", "sunset in the desert", "sunset behind palm trees", "city at sunset"],
    "rising sun": ["rising sun", "sprouting seedling", "rainbow after the rain", "paper lanterns rising into the sky",
                   "single candle in the dark"],
    "smiling sun": ["smiling sun", "sunflowers", "balloons in the sky", "rainbow", "person jumping at sunset"],
    "smiling face": ["smiling face", "laughing child", "smiling sun", "smiling flower", "laughing friends"],
    "crescent moon": ["crescent moon", "sleeping cat", "bed with soft pillows", "dreamcatcher", "moon wearing a nightcap"],
    "sunny beach": ["sunny beach", "ice cream cone", "beach umbrella", "surfboard", "watermelon slice",
                    "pool with an inflatable flamingo"],
    "snowy forest": ["snowy forest", "snowman", "snowflakes", "frozen lake", "cabin in the snow"],
    "autumn leaves": ["autumn leaves", "pumpkins", "foggy autumn forest", "maple leaf", "acorns"],
    "palm beach": ["palm beach", "hammock between palm trees", "cocktail on the beach", "airplane over the sea",
                   "tropical island"],
    "tropical island": ["tropical island", "waterfall in a jungle", "white sand beach", "pink flamingos in a lagoon"],
    "white dove": ["white dove", "olive branch", "calm lake at dawn", "lotus flower", "zen garden"],
    "cozy house": ["cozy house", "warm lit window at night", "fireplace", "little cottage", "house keys"],
    "family portrait": ["family portrait", "family of ducks", "family picnic", "bird nest with chicks"],
    "two lovers": ["two lovers", "couple holding hands", "couple kissing in the rain", "two silhouettes at sunset",
                   "swans forming a heart"],
    "two hands": ["two hands", "friends around a campfire", "friendship bracelets", "two dogs playing", "high five"],
    "two figures hugging": ["two figures hugging", "two bears hugging", "teddy bear", "mother hugging her child"],
    "red roses": ["red roses", "candle-lit dinner", "couple dancing under the stars", "gondola in venice",
                  "box of chocolates"],
    "blooming rose": ["blooming rose", "peacock", "cherry blossoms", "butterfly wings", "swan on a lake"],
    "rain clouds": ["rain clouds", "rain on a window", "wilted flower", "lonely bench in the rain", "grey ocean"],
    "a lone tree": ["a lone tree", "empty bench", "lone wolf", "single boat on a lake", "lighthouse alone at sea"],
    "waving hand": ["waving hand", "train leaving the station", "ship sailing away", "empty bench",
                    "paper boat drifting away"],
    "open door": ["open door", "welcome mat", "open arms", "lit porch at night"],
    "treasure map": ["treasure map", "compass", "explorer with a backpack", "pirate ship", "jungle temple",
                     "hot air balloon over mountains"],
    "winding road": ["winding road", "old suitcase", "train on a mountain track", "sailing ship",
                     "footprints in the sand"],
    "highway at night": ["highway at night", "neon highway", "light trails of cars", "open desert road"],
    "speeding car": ["speeding car", "motorcycle", "rocket", "racing horse", "bullet train", "running cheetah"],
    "futuristic city": ["futuristic city", "robot", "flying car", "hologram", "space colony"],
    "old clock": ["old clock", "old photographs", "dusty attic", "vintage gramophone", "sepia street"],
    "old photograph": ["old photograph", "polaroid photos on a string", "music box", "childhood toy", "film reel"],
    "ancient ruins": ["ancient ruins", "pyramids", "old map", "knight in armor", "roman columns"],
    "ancient palace": ["ancient palace", "roman colosseum", "golden throne", "castle on a hill", "emperor statue"],
    "battlefield": ["battlefield", "crossed swords", "knight in armor", "burning castle", "warrior with a shield"],
    "boxing gloves": ["boxing gloves", "boxer in the ring", "crossed swords", "martial artist kicking", "clenched fists"],
    "raised fist": ["raised fist", "crowd with torches", "broken chains", "megaphone"],
    "golden trophy": ["golden trophy", "gold medal", "laurel wreath", "winners podium", "confetti over a stadium"],
    "golden crown": ["golden crown", "laurel wreath", "golden throne", "king on a throne", "golden statue"],
    "golden star": ["golden star", "red carpet", "spotlight on a stage", "camera flashes", "microphone on a big stage"],
    "gold bars": ["gold bars", "golden coins", "gold nugget", "golden treasure"],
    "sparkling gold jewelry": ["sparkling gold jewelry", "diamond ring", "gold chain", "diamond", "golden watch"],
    "glowing candle": ["glowing candle", "praying hands", "stained glass window", "lighthouse in a storm",
                       "dove of light"],
    "golden rays of light from the clouds": ["golden rays of light from the clouds", "stained glass window",
                                             "glowing halo", "angel", "mountain top above the clouds"],
    "shining light": ["shining light", "mirror", "open eye", "magnifying glass", "scales of justice", "clear crystal"],
    "infinity symbol": ["infinity symbol", "endless staircase", "mirror tunnel", "spiral galaxy",
                        "snake biting its tail"],
    "locked box": ["locked box", "keyhole", "golden key", "hidden door in a bookshelf", "envelope with a wax seal"],
    "foggy forest": ["foggy forest", "magnifying glass", "hooded figure", "maze in the fog", "crystal ball"],
    "police lights": ["police lights", "police car at night", "handcuffs", "detective with a magnifying glass",
                      "searchlight"],
    "warning lights": ["warning lights", "rattlesnake", "cliff edge", "burning fuse", "shark fin"],
    "falling apple": ["falling apple", "astronaut floating", "planet in orbit", "falling feather", "skydiver"],
    "neon lights": ["neon lights", "city lights at night", "fairy lights", "laser beams", "glowing lanterns"],
    "angel wings": ["angel wings", "eagle wings", "butterfly wings", "dragon wings", "feathered wings"],
    "christmas tree": ["christmas tree", "santa claus", "snowman", "gift boxes", "reindeer", "gingerbread house"],
    "birthday cake": ["birthday cake", "gift boxes", "party balloons", "cupcake with a candle"],
    "wedding cake": ["wedding cake", "wedding rings", "bridal bouquet", "wedding arch with flowers"],
    "jack o lantern": ["jack o lantern", "witch hat", "ghost", "bats in front of a full moon", "haunted house"],
    # sung often and missing before: "We are human after all" never brought a picture
    "human": ["glowing human silhouette", "humanoid robot", "human face", "open human hand", "dancing human figure",
              "robot and human holding hands"],
    "destiny": ["red thread between two hands", "crossroads under the stars", "hourglass", "wheel of fortune",
                "stars aligning in a row"],
    "promise": ["two hands with linked little fingers", "golden ring", "sealed envelope", "rising sun over the sea"],
    # frequent song words that were missing too (30 of 340 checked)
    "spring": ["cherry blossoms", "blooming meadow", "spring flowers in the sun", "bird nest with chicks",
               "butterfly on a flower"],
    "rooftop at night": ["rooftop at night", "city rooftops under the stars", "cat on a roof"],
    "prison bars": ["prison bars", "open birdcage", "broken chains", "prison cell window with light"],
    "picture frame": ["picture frame", "polaroid photos on a string", "painting on an easel"],
    "sealed envelope": ["sealed envelope", "envelope with a wax seal", "paper plane"],
    "storybook": ["open storybook", "old books", "book with glowing pages", "castle rising out of a book"],
    "silence": ["calm lake at night", "empty room with a single chair", "full moon over still water",
                "snowy forest at night"],
    "enemy": ["masked villain", "two crossed swords", "dark knight", "snake in the grass"],
    "superstar": ["rock star on stage", "spotlight on a stage", "golden star", "crowd with raised hands"],
    "ink swirling in water": ["ink swirling in water", "ink drops on paper", "fountain pen", "octopus in a cloud of ink"],
    "cracked earth": ["cracked earth", "crumbling stone wall", "split mountain", "falling rocks"],
    "golden statue of a hero": ["golden statue of a hero", "dragon", "knight in armor", "ancient temple"],
}

# Abstract words from songs and speech -> something to draw
PICTURES = {
    # often sung, missing before; plurals count by themselves
    "feeling": "colorful butterflies", "emotion": "colorful butterflies", "mind": "human brain",
    "love": "heart", "lover": "two lovers", "lovers": "two lovers", "romance": "red roses", "passion": "red flames",
    "desire": "red flames", "kiss": "red lips", "kisses": "red lips", "hug": "two figures hugging",
    "heartbreak": "broken heart", "tears": "teardrop", "tear": "teardrop", "sadness": "rain clouds",
    "sorrow": "rain clouds", "pain": "broken heart", "loneliness": "a lone tree", "happiness": "smiling sun",
    "joy": "fireworks", "fun": "confetti", "party": "confetti", "celebration": "fireworks", "freedom": "flying bird",
    "peace": "white dove", "war": "battlefield", "battle": "battlefield", "victory": "golden trophy",
    "money": "golden coins", "cash": "golden coins", "dollar": "golden coins", "dollars": "golden coins",
    "fame": "golden star", "glory": "golden crown", "power": "lightning", "energy": "lightning",
    "magic": "magic sparkles", "spirit": "glowing spirit", "soul": "glowing spirit", "faith": "glowing candle",
    "hope": "rising sun", "dream": "dreamy clouds", "dreams": "dreamy clouds", "nightmare": "dark shadows",
    "fear": "dark shadows", "darkness": "dark shadows", "shadow": "dark shadows", "shadows": "dark shadows",
    "light": "rays of light", "sunshine": "sun", "moonlight": "moonlight", "starlight": "starlight",
    "midnight": "starry night sky", "night": "starry night sky", "tonight": "starry night sky", "day": "sunny sky",
    "morning": "sunrise", "evening": "sunset", "summer": "sunny beach", "winter": "snowy forest",
    "autumn": "autumn leaves", "time": "clock", "eternity": "infinity symbol", "infinity": "infinity symbol",
    "life": "tree of life", "death": "death", "heaven": "golden clouds", "hell": "hell",
    "paradise": "tropical island", "world": "planet earth", "music": "musical notes", "song": "musical notes",
    "songs": "musical notes", "melody": "musical notes", "rhythm": "rhythm", "beat": "rhythm", "bass": "bass",
    "sound": "sound waves", "voice": "voice", "noise": "sound waves", "memory": "old photograph",
    "memories": "old photograph", "past": "old clock", "future": "futuristic city", "history": "ancient ruins",
    "journey": "winding road", "adventure": "treasure map", "home": "cozy house", "family": "family portrait",
    "friendship": "two hands", "truth": "shining light", "secret": "locked box", "secrets": "locked box",
    "mystery": "foggy forest", "wonder": "starry sky", "beauty": "blooming rose", "wisdom": "wisdom",
    "knowledge": "old books", "luck": "four leaf clover", "chance": "chance", "game": "game", "games": "game",
    "crime": "police lights", "danger": "warning lights", "speed": "speeding car", "gravity": "falling apple",
    "space": "outer space", "chaos": "swirling storm", "madness": "swirling vortex", "revolution": "raised fist",
    "rebellion": "raised fist", "empire": "ancient palace", "dance": "dance", "heartbeat": "heart",
    "storms": "storm", "skies": "sky", "summertime": "sunny beach", "christmas": "christmas tree",
    "birthday": "birthday cake", "halloween": "jack o lantern", "wedding": "wedding cake", "holiday": "palm beach",
    "vacation": "palm beach", "goodbye": "waving hand", "farewell": "waving hand", "welcome": "open door",
    "sleep": "crescent moon", "dreaming": "dreamy clouds", "rain": "rain", "thunder": "thunder", "fire": "fire",
    "smile": "smiling face", "smiles": "smiling face", "god": "golden rays of light from the clouds",
    "blood": "red liquid splash", "club": "club", "police": "police lights", "fight": "boxing gloves",
    "fighter": "boxer", "champion": "golden trophy", "champions": "golden trophy", "highway": "highway at night",
    "lights": "neon lights", "wings": "angel wings", "gold": "gold bars", "bling": "sparkling gold jewelry",
    "buddha": "golden buddha statue", "chopstick": "chopsticks", "chopsticks": "chopsticks",
    "boogie": "dance", "loco": "swirling vortex", "crazy": "swirling vortex", "drink": "drink",
    "drinks": "drink", "human": "human", "humans": "human", "humanity": "human", "destiny": "destiny",
    "fate": "destiny", "promise": "promise", "promises": "promise", "gloom": "rain clouds", "bills": "golden coins",
    "woods": "foggy forest", "spring": "spring", "roof": "rooftop at night", "prison": "prison bars",
    "picture": "picture frame", "pictures": "picture frame", "letter": "sealed envelope", "letters": "sealed envelope",
    "story": "storybook", "stories": "storybook", "pages": "storybook", "ink": "ink swirling in water",
    "thoughts": "human brain", "neon": "neon lights", "silence": "silence", "echo": "sound waves", "echoes": "sound waves",
    "heartache": "broken heart", "earthquake": "cracked earth", "enemy": "enemy", "enemies": "enemy",
    "legend": "golden statue of a hero", "idol": "superstar", "icon": "superstar", "superstar": "superstar",
    "rockstar": "superstar", "lucky": "four leaf clover",
}

# common in songs and little to draw on their own: a more particular thing in the same line wins
GENERIC = set("""man woman boy girl child children baby people person kid lady guy family couple crowd face head hand
eye eyes lips mouth heart body sky sun moon star stars fire water road street city town car house room door window bed
phone light night day world time home life love animal mother father brother sister friend grandma grandpa""".split())
# of those, the ones that mostly address someone in a song ("oh baby", "hey girl"): never a picture of their own; the
# other common things ('head', 'eyes', 'sky') come now and then (listen.COMMON_CHANCE)
ADDRESS = set("""man woman boy girl child children baby people person kid lady guy family couple crowd body animal
mother father brother sister friend grandma grandpa""".split())

# also verbs: they only count after an article or a describing word ("a bear"), or said alone ("bear")
VERBISH = set("""bear duck fly bat ring watch rock match park train wave kiss dance fire rain light swing fall spring
saw star shine cry smile rose bark roar seal drum ball box fan fence file pen pipe plant play record row ship sink
slide spark spray stamp stick strike tank tie toast top trip trumpet whistle wind wing bowl bow lead pet brush comb
cook dress drill hammer iron jam jet kick lock mask nail paddle paint pitch race rake ram rule sail sled ski skate
storm surf swim tear thunder tire walk water yoyo jump run climb sleep dream hope love hug shoot shot fight head
""".split())
# of those, the ones whose picture fits the verb as well: they count without an article ('I love you': the heart,
# 'I know I should sleep': the moon); before, the most sung word 'love' came only as a noun ('my love')
VERB_PICTURES = set("""love kiss hug dream dance smile sleep rain hope fight""".split())
DETERMINERS = set("""a an the my your his her its our their this that these those some every no one two three four
five many few several each another""".split())

# A word from a song the lists do not know is carried by one of these things, at random: 'a glowing promise' came as
# glowing letters in half of the cases (story, destiny, anthem, fortune too), 'a glowing lantern of promise' as a
# picture every time (10 of 10)
CARRIERS = ["lantern", "open book", "comet", "phoenix", "crystal ball", "feather", "hourglass", "compass", "golden key",
            "rose", "glass jar", "candle", "music box", "paper boat", "kite", "dreamcatcher", "jellyfish", "lighthouse",
            "butterfly", "crystal tree"]

# Words after 'the', 'my', 'a' that are no thing to draw: in a song any other unknown word there becomes the picture
NOT_A_THING = set("""end ends rest stuff point points reason reasons name names word words line lines place places
moment moments minute minutes hour hours year years week weeks step steps lie lies problem problems question questions
answer answers sense idea ideas plan plans help shame fault mistake mistakes number numbers matter fact case deal while
edge middle bottom beginning ending other others best worst first last only next same whole half most more less least
yeah yea ooh whoa hey mmm uh ah oh na la da ya yo
course vain front top doubt purpose general spite between order return touch reach sight control tune common
particular advance charge style view""".split())
# after these, as after an article, a word the lists do not know is most likely a thing ("of strangers", "with
# fire"); the fixed phrases ("of course", "in vain", "much in common") are in NOT_A_THING. Not "on", "in", "over",
# "around": they belong to the verb too often ("your light shines on, brightens each day")
PREPOSITIONS = set("""of with from into through under inside within without upon beneath beyond against""".split())

# animal sounds and other noises said as words ("Woof!")
ONOMATOPOEIA = {
    **dict.fromkeys(["woof", "woofwoof", "bark", "barking", "arf", "ruff", "yap"], "dog"),
    **dict.fromkeys(["meow", "miaow", "purr"], "cat"), "quack": "duck", "moo": "cow", "oink": "pig", "baa": "sheep",
    **dict.fromkeys(["tweet", "chirp", "cheep"], "bird"), "neigh": "horse", **dict.fromkeys(["roar", "grr", "grrr"], "lion"),
    "ribbit": "frog", **dict.fromkeys(["buzz", "bzz", "bzzz"], "bee"), "hoot": "owl",
    **dict.fromkeys(["awoo", "howl"], "wolf"), "hiss": "snake", "cuckoo": "cuckoo", "honk": "car",
    **dict.fromkeys(["boom", "bang", "kaboom"], "explosion"), "choo": "steam train", **dict.fromkeys(["ding", "dong"], "bell"),
}

# another name for a thing that can be drawn ('coco' in a song is a coconut)
SYNONYMS = {"coco": "coconut", "cocos": "coconuts", "kitty": "cat", "kitties": "cats", "doggy": "dog", "doggie": "dog",
            "puppies": "puppies", "bunnies": "bunnies", "birdie": "bird", "choo-choo": "steam train"}

# two words that are one thing (the second is often also a verb or a common word): read as one
COMPOUNDS = {
    "coco nut": "coconut", "cocoa nut": "coconut", "coco nuts": "coconuts", "cocoa nuts": "coconuts",
    "pirate ship": "pirate ship", "space ship": "spaceship", "rocket ship": "rocket", "star ship": "starship",
    "war ship": "warship", "teddy bear": "teddy bear", "polar bear": "polar bear", "fire truck": "fire truck",
    "fire engine": "fire truck", "fire dragon": "fire dragon", "ice cream": "ice cream", "hot dog": "hot dog",
    "disco ball": "disco ball", "crystal ball": "crystal ball", "snow ball": "snowball", "fire ball": "fireball",
    "sea horse": "seahorse", "star fish": "starfish", "jelly fish": "jellyfish", "sword fish": "swordfish",
    "gold fish": "goldfish", "dragon fly": "dragonfly", "butter fly": "butterfly", "fire fly": "firefly",
    # often sung, and Whisper writes them apart now and then
    "heart beat": "heartbeat", "sun shine": "sunshine", "moon light": "moonlight", "star light": "starlight",
    "butter flies": "butterflies", "fire flies": "fireflies",
    "light house": "lighthouse", "tree house": "treehouse", "dog house": "doghouse", "snow man": "snowman",
    "sun flower": "sunflower", "rain bow": "rainbow", "skate board": "skateboard", "sky scraper": "skyscraper",
    "space station": "space station", "black hole": "black hole", "shooting star": "shooting star",
    "rock star": "rock star", "pop star": "pop star", "movie star": "movie star", "christmas tree": "christmas tree",
    "palm tree": "palm tree", "roller coaster": "roller coaster", "ferris wheel": "ferris wheel",
    "hot air": "hot air balloon", "air balloon": "hot air balloon", "time machine": "time machine",
    "magic carpet": "magic carpet", "treasure chest": "treasure chest", "treasure map": "treasure map",
    "city lights": "city lights at night", "neon lights": "neon lights", "street lights": "street lights",
    "disco lights": "disco lights", "race car": "race car", "sports car": "sports car", "police car": "police car",
    "steam train": "steam train", "ghost train": "ghost train", "bullet train": "bullet train",
    "war tank": "tank", "fish tank": "aquarium", "drum kit": "drum kit", "music box": "music box",
    "juke box": "jukebox", "boom box": "boombox", "jack in the box": "jack in the box", "golden ring": "golden ring",
    "wedding ring": "wedding ring", "boxing ring": "boxing ring", "fighter jet": "fighter jet",
    "paper plane": "paper plane", "paper boat": "paper boat", "spider web": "spider web",
    "killer whale": "orca", "blue whale": "blue whale", "great white": "great white shark",
}
DRAWABLE |= set(COMPOUNDS.values())
# common things that were missing altogether: 'voices in my head' could never bring the head
DRAWABLE |= {"head", "bed", "room"}
# common in songs and missing as well (found by checking 230 frequent song words against the lists)
DRAWABLE |= {"ashes", "blade", "bomb", "bullet", "cigarette", "dust", "feet", "fingers", "machine", "photo", "screen",
             "spotlight", "stranger", "target", "teeth", "tongue", "wall", "captain", "ruby", "emerald"}

# words after which a describing word says how something is, not which thing ('the stars are shining bright')
COPULA = set("""is are was were be been being am seem seems seemed look looks looked feel feels felt become becomes
became get gets got turn turns turned stay stays stayed keep keeps kept grow grows grew go goes went remain remains
""".split())
