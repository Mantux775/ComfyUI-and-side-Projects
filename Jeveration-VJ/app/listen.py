"""Listening for Jeveration-VJ: words and sounds from the microphone, the music style from the music.

Two inputs, each kept as the last 30 s at 48 kHz (the rate CLAP expects; Whisper gets 16 kHz):
- voice: the microphone. It always listens, also while music from the PC plays: spoken words become
  the subject (faster-whisper, English only), and so do sounds such as a barking dog (CLAP).
- music: what plays (the sound of this PC, recorded by capture.py, or the microphone in the room): its style
  (techno, jazz, ambient ...) chooses subjects and look (CLAP).

Both models run on the graphics card when there is one: on an 8-core CPU Whisper small took 6-8 s for a sentence and
CLAP 0.5-1.1 s per check, too slow for live. Whisper only runs when the voice activity detector (Silero, on the CPU, a
few milliseconds) hears speech, and then on that one utterance: silence and music cost no graphics time, and a word
does not come back with the next one. CLAP runs in fp16 without its text tower once the labels are encoded.
"""
from __future__ import annotations

import collections
import difflib
import math
import random
import re
import threading
import time
import traceback
import unicodedata
from pathlib import Path

import numpy as np

import models as modelfiles
from words import (ADDRESS, ADJECTIVES, COMPOUNDS, COPULA, DETERMINERS, DRAWABLE, GENERIC, NOT_A_THING, ONOMATOPOEIA,
                   PICTURES, PREPOSITIONS, STOP, SYNONYMS, VERB_PICTURES, VERBISH)

RATE = 48000
KEEP_S = 30
VAD_RATE = 16000
LYRIC_EVERY = 3.0    # a thing sung stays at least this long (1 s felt too fast)
LYRIC_STALE = 4.0    # a thing sung that had to wait longer than this is dropped: rather the next one than a late one
COMMON_CHANCE = 1 / 3  # a common thing sung ('head', 'eyes', 'sky') comes with this chance per reading
THEME_CHANCE = 0.5     # a line without a thing of its own brings the song's theme only every other time

# a sound label (what CLAP hears) -> the subject to draw
SOUNDS = {
    "a dog barking": "a dog", "a cat meowing": "a cat", "a bird singing": "a bird", "a rooster crowing": "a rooster",
    "a cow mooing": "a cow", "a horse neighing": "a horse", "a duck quacking": "a duck", "a lion roaring": "a lion",
    "a frog croaking": "a frog", "bees buzzing": "a bee", "a car horn honking": "a car",
    "a police siren": "a police car with flashing lights", "a train passing": "a steam train",
    "an airplane flying over": "an airplane", "a helicopter": "a helicopter", "a motorcycle engine": "a motorcycle",
    "thunder": "a lightning storm", "rain falling": "rain clouds", "ocean waves": "an ocean wave",
    "wind blowing": "swirling wind", "fire crackling": "a campfire", "knocking on a door": "a wooden door",
    "hands clapping": "clapping hands", "a baby crying": "a baby", "people laughing": "a laughing face",
    "a bell ringing": "a golden bell", "a telephone ringing": "an old telephone", "glass breaking": "shattering glass",
    "an explosion": "an explosion", "fireworks": "fireworks", "a clock ticking": "a clock", "footsteps": "footprints",
    "a whistle": "a whistle", "a cough": "a smoke cloud",
}
# animals rank above other noises: like a spoken word they may follow each other quickly; any other noise only counts
# when nobody has spoken or made an animal sound for a while
ANIMALS = {"a dog barking", "a cat meowing", "a bird singing", "a rooster crowing", "a cow mooing", "a horse neighing",
           "a duck quacking", "a lion roaring", "a frog croaking", "bees buzzing"}
# what is not an event: talking, singing, music, silence, noise (a synthetic voice counted as "a duck quacking" while only
# four of these existed, so speech gets several labels)
QUIET = ["people talking", "a man speaking", "a woman speaking", "a computer voice speaking", "someone singing",
         "music playing", "drums playing", "a drum machine beat", "electronic music", "silence", "background noise",
         "a microphone hum"]
# Music families from plain labels: CLAP knows "house music" well, but not long descriptions (with "electronic dance
# music with a steady four on the floor beat" house music came out as "pop"). The probabilities of a family's labels are
# added up.
FAMILIES = {
    "electronic": ["techno music", "house music", "electronic dance music", "trance music", "drum and bass music",
                   "dubstep music"],
    "rock": ["rock music", "punk rock music"], "metal": ["heavy metal music"], "pop": ["pop music"],
    "hiphop": ["hip hop music", "rap music"], "jazz": ["jazz music", "funk music", "soul music", "blues music"],
    "classical": ["classical music", "orchestral music"], "ambient": ["ambient music", "chill out music"],
    "piano": ["piano music"], "world": ["reggae music", "latin music", "folk music", "country music"],
    "game": ["video game music", "chiptune music"],
}
GENRES = {label: fam for fam, labels in FAMILIES.items() for label in labels}
# a colour and a material at random on top, so the same subject comes back in another form
COLORS = ["neon pink", "electric blue", "golden", "emerald green", "violet", "crimson", "silver", "turquoise", "amber",
          "ice blue", "rainbow colored", "white hot", "deep purple", "lime green"]
MATERIALS = ["made of glass", "made of liquid metal", "made of light", "made of smoke", "made of crystal",
             "made of fire", "made of neon tubes", "made of ice", "made of gold", "made of water", "made of stars",
             "made of circuits", "made of paper", "made of lava"]
# Whisper writes these into silence or noise
HALLUCINATED = {"thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
                "subscribe", "you", "bye", "goodbye", "see you", "okay", "music", "applause", "silence", "hmm", "uh",
                "um", "ah", "oh"}
SUBTITLES = re.compile(r"subtitle|amara|copyright|www\.|\.com|transcri|translated by|untertitel|zdf|swr\b")

# ---------------------------------------------------------------- from heard words to the one thing to draw

def _drawable(w: str) -> str:
    """the thing to draw for a word, or "" (plurals count: 'rockets', 'stars', 'butterflies')"""
    if w in SYNONYMS:
        return SYNONYMS[w]
    if w in PICTURES:
        return PICTURES[w]
    if w in DRAWABLE:
        return w
    for cut, add in (("ies", "y"), ("ves", "f"), ("es", ""), ("s", "")):
        if w.endswith(cut) and len(w) > len(cut) + 2:
            base = w[: -len(cut)] + add
            if base in PICTURES:
                return PICTURES[base]
            if base in DRAWABLE:
                return w
    return ""


def _adjective(w: str) -> str:
    return w if w in ADJECTIVES else ""


def _soundex(w: str) -> str:
    """the English sound key: 'rocket' and 'rakita' are both R230"""
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"), "l": "4",
             **dict.fromkeys("mn", "5"), "r": "6"}
    if not w:
        return ""
    out, last = w[0].upper(), codes.get(w[0], "")
    for ch in w[1:]:
        c = codes.get(ch, "")
        if c and c != last:
            out += c
        if ch not in "hw":
            last = c
    return (out + "000")[:4]


VOCAB = sorted(DRAWABLE | set(PICTURES))
_ABSTRACT = set(PICTURES.values())      # what abstract words become ('tonight' -> starry night sky)
_SOUNDEX = {}
for _w in DRAWABLE | set(PICTURES):
    if len(_w) > 2 and " " not in _w:
        _SOUNDEX.setdefault(_soundex(_w), []).append(_w)


def _guess(words: list[str]) -> str:
    """a misheard known word of a short call: similar spellings and similar sounds vote by what they mean; sound counts
    a little more, since mishearing keeps the sound ('hunt' is mostly a misheard Hund, not a hut; 'rakita' a rocket).
    Three letters say little about the sound ('fly' became 'foal'): then only a close spelling counts ('kat' is a cat)."""
    for w in reversed(words):
        votes = {}
        for m in difflib.get_close_matches(w, VOCAB, n=3, cutoff=0.8):
            meaning = _drawable(m)
            votes[meaning] = votes.get(meaning, 0.0) + difflib.SequenceMatcher(None, w, m).ratio()
        need = 0.66 if len(w) < 4 else 0.45
        for c in set(_SOUNDEX.get(_soundex(w), [])):
            r = difflib.SequenceMatcher(None, w, c).ratio()
            if r >= need:
                meaning = _drawable(c)
                votes[meaning] = votes.get(meaning, 0.0) + r + 0.15 + (0.05 if c in DRAWABLE else 0.0)
        if votes and max(votes.values()) >= 0.6:
            return max(votes, key=votes.get)
    return ""


def clean_text(text: str, marks: bool = False) -> str:
    """lower case, umlauts as ae/oe/ue/ss, only letters and apostrophes; with marks the ends of sentences and clauses
    stay as ' . ', so a describing word never reaches over them ('shining bright. Pirate ship')"""
    t = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()     # café -> cafe
    if marks:
        t = re.sub(r"[.,!?;:]+", " . ", t)
    return " ".join(re.sub(r"[^a-z'. ]" if marks else r"[^a-z' ]", " ", t).split())


def _compounds(words: list[str]) -> list[str]:
    """two words that are one thing become one ('pirate ship', 'teddy bears', 'space ship' is a spaceship)"""
    out, i = [], 0
    while i < len(words):
        if i + 1 < len(words):
            pair = f"{words[i]} {words[i + 1]}"
            if pair in COMPOUNDS:
                out.append(COMPOUNDS[pair])
                i += 2
                continue
            if pair.endswith("s") and pair[:-1] in COMPOUNDS:
                out.append(COMPOUNDS[pair[:-1]] + "s")
                i += 2
                continue
        out.append(words[i])
        i += 1
    return out


def _key(noun: str) -> str:
    """the singular a thing is counted by: 'ninjas' and 'ninja' are one thing, 'stars' is as common as 'star'"""
    for cut, add in (("ies", "y"), ("ves", "f"), ("es", ""), ("s", "")):
        if noun.endswith(cut) and noun[: -len(cut)] + add in DRAWABLE:
            return noun[: -len(cut)] + add
    return noun


def _specific(key: str) -> bool:
    """a particular thing ('ninja', 'dragon'), not a common one ('girl', 'sky') or the picture of an abstract word"""
    return key not in GENERIC and key not in _ABSTRACT


def proper_names(text: str) -> set:
    """the words Whisper writes with a capital letter in the middle of a sentence: names ('Becky Haskell', 'LeBron');
    a word the lists do not know is then no thing to draw"""
    toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[.!?]", text)
    return {t.lower() for i, t in enumerate(toks) if i and t[0].isupper() and toks[i - 1] not in ".!?"
            and t != "I" and not t.startswith("I'")}


def candidates(text: str, strict: bool = False, animals: bool = True,
               names: set = frozenset()) -> list[tuple[str, float, str, int]]:
    """the things of a line that can be drawn, each with a score: (phrase, score, key, times), key is the thing in
    the singular and times how often it came in the line. Concrete things score above abstract ones ('love' is a
    heart), particular ones above common ones ('ninja' above 'girl'), described ones a bit more ('red dragon').
    Words that are also verbs ('bear', 'fly') only count after an article or a describing word, or said alone.
    A short call of one or two words may also be a misheard or unknown word."""
    words = re.findall(r"[a-z]+(?:'[a-z]+)?|\.", text.lower())
    words = [ONOMATOPOEIA.get(w, w) for w in words] if animals else [w for w in words if w not in ONOMATOPOEIA]
    words = _compounds(words)
    content = [w for w in words if w not in STOP and "'" not in w and w != "."]
    short = len(content) <= 2          # a short call: an unknown or misheard word may count
    alone = len({w for w in words if w != "."}) == 1     # said alone, a word that is also a verb is the thing ('Bear!')
    out, unknown, pending, times = [], [], [], {}
    prev_direct, prev, prev2, saying = False, "", "", False
    det = False                        # the last word before the describing ones was 'the', 'my', 'a' ...
    for i, w in enumerate(words):
        prev2 = words[i - 2] if i >= 2 else ""      # 'a good rock': the article two words back
        after_is = prev in COPULA or prev.endswith(("'re", "'s", "'m"))
        nxt = words[i + 1] if i + 1 < len(words) else "."
        if "'" in w or w == ".":     # there's, i'm, don't; the end of a sentence
            pending, prev_direct, prev, det = [], False, w, False
            saying = w.endswith(("'re", "'s", "'m"))
            continue
        adj = _adjective(w)
        if adj and (w in PICTURES or w in DRAWABLE) and (nxt == "." or nxt in STOP):
            adj = ""                 # nothing follows: 'Gold!', 'Crystal!' are the thing itself
        if adj:
            saying = saying or prev in COPULA          # 'the stars are shining bright': how they are, not which
            if not saying:
                pending.append(adj)
            prev_direct, prev = False, w
            continue
        saying = False
        noun = known = _drawable(w)
        if noun and w in VERBISH and w not in VERB_PICTURES and not (prev in DETERMINERS or prev2 in DETERMINERS
                                                                     or pending or alone):
            noun = ""                # 'I can't bear', 'fly away'
        key = _key(noun)
        direct = bool(noun) and noun == w and _specific(key)     # the word itself, a particular thing
        if noun:
            times[key] = times.get(key, 0) + 1
        if direct and prev_direct and not pending and out and " " not in out[-1][0] and out[-1][2] != key:
            phrase, score, _ = out[-1]
            out[-1] = (f"{phrase} {noun}", score + 0.2, key)        # two things in a row are one: pirate ship
        elif noun:
            phrase = " ".join(pending + [noun])
            score = 1.2 if w in PICTURES else 2.0
            if key in GENERIC or w in GENERIC:
                score -= 0.8
            if pending:
                score += 0.3
            score += min(0.4, 0.04 * max(0, len(noun.split()[-1]) - 4))
            if all(o[0] != phrase for o in out):
                out.append((phrase, score, key))
        elif (strict and det and not known and w.isalpha() and len(w) > 3 and w not in STOP and w not in NOT_A_THING
              and w not in GENERIC and not w.endswith(("ly", "ed", "ing")) and w not in names
              and (nxt == "." or nxt in STOP or nxt in COPULA or "'" in nxt)):
            # (no name, and the end of the phrase: with another word right after it, it describes that one, 'a major
            # influence')
            # (not the common words the lists hold back, 'head', 'face'; not '-ing' forms: 'the feeding' came live)
            # in a song, a word the lists do not know right after 'the', 'my', 'a' or 'of', 'in', 'with' (maybe with
            # describing words in between) is most likely a thing too ('the gloom', 'of strangers'): Jeveration draws it,
            # the lists frame the pictures less; it is drawn carried by a thing (unknown_thing, words.CARRIERS)
            phrase = " ".join(pending + [w])
            times[w] = times.get(w, 0) + 1
            if all(o[0] != phrase for o in out):
                out.append((phrase, 1.0, w))
        elif (not known and w not in STOP and len(w) > 2 and not after_is      # 'you're beautiful' is not a thing
              and not (len(w) > 5 and w.endswith(("ing", "ed", "ly")))):
            unknown.append(" ".join(pending + [w]))
        prev_direct, prev, pending, det = direct, w, [], w in DETERMINERS or w in PREPOSITIONS
    if not out and not strict and short and unknown:
        found = _guess([w for w in content if not _adjective(w)])
        phrase = found or " ".join(unknown)      # a short call: 'vacuum cleaner' stays one thing
        return [(phrase, 1.5, phrase, 1)]
    return [(phrase, score, key, times.get(key, 1)) for phrase, score, key in out]


class Recent:
    """what was sung lately, halving every 30 s: what the chorus repeats is what the song is about; and what the
    reading before had, so the thing just sung can be told from the one still in the overlapping window"""

    def __init__(self, half_life: float = 30.0, per_reading: float = 1.0):
        # per_reading: how much one reading counts; the song is read in overlapping windows, so each sung word is in
        # several readings (window / step of them)
        self.half_life, self.per_reading, self.seen, self.last = half_life, per_reading, {}, set()

    def _count(self, key: str, now: float) -> float:
        c, t = self.seen.get(key, (0.0, now))
        return c * 0.5 ** ((now - t) / self.half_life)

    def add(self, key: str, now: float, weight: float = 1.0) -> None:
        self.seen[key] = (self._count(key, now) + weight, now)
        if len(self.seen) > 300:     # a long evening: forget what has faded
            self.seen = {k: v for k, v in self.seen.items() if self._count(k, now) > 0.1}

    def fresh(self, keys: set) -> set:
        """the things of this reading that the reading before did not have: just sung"""
        new, self.last = keys - self.last, keys
        return new

    def bonus(self, key: str, now: float) -> float:
        return math.log2(1.0 + self._count(key, now))

    def theme(self, now: float) -> str:
        """the particular thing sung most often lately (twice within about 15 s, or more), or "" """
        best, most = "", 1.5
        for key in self.seen:
            n = self._count(key, now)
            if n >= most and _specific(key):
                best, most = key, n
        return best


def subject_from(text: str, strict: bool = False, animals: bool = True, recent: Recent | None = None,
                 now: float | None = None) -> str:
    """the one thing to draw for a line, or "".
    Speech: simply the first thing named (the microphone is a companion: what one says should come as said).
    Song (recent given): among the particular things the one just sung wins, of those the one the song had less of
    (something new comes onto the screen); a line with only common things ('girl', 'fire', 'tonight') keeps the
    song's theme, the particular thing sung most often lately ('ninja', 'coconut')."""
    c = candidates(text, strict, animals)
    if not c:
        return ""
    if recent is None:
        return c[0][0]
    now = time.time() if now is None else now
    keys = {key: n for _, _, key, n in c}
    new = recent.fresh(set(keys))
    for key, n in keys.items():
        recent.add(key, now, recent.per_reading * n)
    specific = [x for x in c if _specific(x[2])]
    if specific:
        # the thing just sung, and of those the one the song had less of: something new sung comes onto the screen,
        # the song's theme fills the lines without a thing of their own (below)
        return max(specific, key=lambda x: x[1] + (1.5 if x[2] in new else 0.0) - 0.3 * recent.bonus(x[2], now))[0]
    # no particular thing: a picture for a word just sung ('bling' is gold jewelry, 'love' a heart) before the theme;
    # only common things ('girl', 'sky'): the song's theme
    pictures = [x for x in c if x[2] in new and x[2] in _ABSTRACT and x[2] not in GENERIC]
    if pictures:
        return max(pictures, key=lambda x: x[1] - 0.3 * recent.bonus(x[2], now))[0]
    theme = recent.theme(now)
    if theme:
        return theme
    return max(c, key=lambda x: x[1] + (1.5 if x[2] in new else 0.0) + 0.6 * recent.bonus(x[2], now))[0]


def unknown_thing(phrase: str) -> bool:
    """a thing the word lists do not know ('promise', 'golden horizon'): taken from a song because it came after 'the',
    'my', 'a'; drawn carried by a thing (words.CARRIERS), not as it is"""
    if not phrase or phrase in _ABSTRACT:
        return False
    head = phrase.split()[-1]
    return not _drawable(head) and head not in DRAWABLE


def said_word(text: str, phrase: str, key: str) -> str:
    """the word that was sung or said for a thing: 'tonight' for the picture 'starry night sky' (the popup showed only
    the picture, and the user looked for it in the song in vain); a thing that is itself a word stays as it is"""
    if key not in _ABSTRACT:
        return phrase
    for w in re.findall(r"[a-z]+", text.lower()):
        if _key(_drawable(w) or "-") == key:
            return w
    return phrase


# the words a compound is made of ('heartbeat': heart, beat): a compound sung counts when one of its words is new
_PARTS = {}
for _pair, _one in COMPOUNDS.items():
    _PARTS.setdefault(_one, set()).update(_pair.split())


def _sung_now(text: str, phrase: str, key: str, new: set) -> bool:
    """a thing of the line whose word was sung since the last reading (the windows overlap: the rest of the line
    came before and only gives the context)"""
    words = set(phrase.split()) | {said_word(text, phrase, key).split()[-1] if phrase else ""}
    for w in list(words):
        words |= _PARTS.get(w, set()) | _PARTS.get(w.rstrip("s"), set())
    return bool(words & new)


def things_sung(text: str, animals: bool = True, recent: Recent | None = None,
                now: float | None = None, new: set | None = None, names: set = frozenset()) -> list[tuple[str, str]]:
    """every thing of a sung line that can be drawn, in random order, as (thing, the word sung for it): the particular
    things, the pictures of abstract words ('voices': a voice) and the common things: always when nothing more
    particular is sung, beside it now and then (COMMON_CHANCE: 'voices in my head' brought the voice every time, never
    the head); never someone addressed ('baby', 'girl'); a line with
    nothing else brings the song's theme every other time (THEME_CHANCE), the particular thing sung most often lately
    (word "": nothing new was sung): a word misheard twice ('egg') came back with every such line. Otherwise nothing,
    and the music's subjects go on. Before, a reading gave one thing and the others were lost: live about half of the
    things heard never became a picture.
    new: the words sung since the last reading. text is then the whole line Whisper heard, for the context ('the' and
    'gloom' came in two readings, and the words of the second alone held no thing: 'gloom' was lost), and only the
    things of new words count."""
    c = candidates(text, strict=True, animals=animals, names=names)
    if new is not None:
        c = [x for x in c if _sung_now(text, x[0], x[2], new)]
        if not c:
            return []
    if not c:
        return []
    now = time.time() if now is None else now
    if recent is not None:
        for key, n in {key: n for _, _, key, n in c}.items():
            recent.add(key, now, recent.per_reading * n)
    # a common thing ('heart' for love, 'sun', 'eyes') comes whenever the line has nothing more particular (before,
    # 'I love you' brought no picture at all), beside a particular one now and then ('voices in my head': the head
    # too); someone addressed ('baby', 'girl') never
    particular = any(key not in GENERIC for _, _, key, _ in c)
    out = []
    for phrase, _, key, _ in c:
        if key in GENERIC and (key in ADDRESS or (particular and random.random() >= COMMON_CHANCE)):
            continue
        if phrase not in [p for p, _ in out]:
            out.append((phrase, said_word(text, phrase, key)))
    if out:
        # chance decides which of them comes first, not the order sung: the newest line replaces what waits, so the
        # first one was nearly always the only one shown
        random.shuffle(out)
        return out
    theme = recent.theme(now) if recent is not None else ""
    return [(theme, "")] if theme and random.random() < THEME_CHANCE else []


def _drowned(ring: "Ring", win: np.ndarray, start: int, s0: int, s1: int) -> bool:
    """True when what Silero took for speech is not clearly louder than the sound in the 1.5 s before it: then the
    microphone only hears music or noise from the room, nobody calling a word (a German rave from the speakers gave
    'Street.'). The loudest part of the call against the quiet part before it, in 50 ms steps."""
    utt = win[s0 * 3: s1 * 3]
    bg, _ = ring.since(start + s0 * 3 - int(1.5 * RATE))    # from 1.5 s before the call up to now
    bg = bg[: int(1.4 * RATE)]
    if len(utt) < RATE // 10 or len(bg) < RATE // 2:
        return False
    step = RATE // 20

    def levels(x):
        n = len(x) // step
        return np.sqrt(np.mean(np.square(x[: n * step].reshape(n, step), dtype=np.float64), axis=1))

    floor = float(np.percentile(levels(bg), 30))
    return floor > 0.002 and float(np.percentile(levels(utt), 80)) < 3.0 * floor


def to16k(x: np.ndarray) -> np.ndarray:
    """48 kHz -> 16 kHz: the mean of three samples is enough of a low-pass for speech"""
    n = len(x) // 3 * 3
    return x[:n].reshape(-1, 3).mean(1).astype(np.float32)


class Ring:
    """the last KEEP_S seconds of one input at 48 kHz"""

    def __init__(self):
        self.buf = np.zeros(RATE * KEEP_S, np.float32)
        self.pos = 0            # samples written in total
        self.level = 0.0        # RMS of the last piece
        self.at = 0.0           # when the last piece came
        self.lock = threading.Lock()

    def push(self, x: np.ndarray) -> None:
        with self.lock:
            if len(x) >= len(self.buf):
                x = x[-len(self.buf):]
            n = len(x)
            i = self.pos % len(self.buf)
            first = min(n, len(self.buf) - i)
            self.buf[i:i + first] = x[:first]
            self.buf[: n - first] = x[first:]
            self.pos += n
            self.level = float(np.sqrt(np.mean(x * x))) if n else 0.0
            self.at = time.time()

    def since(self, pos: int, max_s: float = KEEP_S) -> tuple[np.ndarray, int]:
        """the samples written after position pos (at most max_s seconds) and the position the first of them has"""
        with self.lock:
            n = max(0, min(self.pos - pos, int(max_s * RATE), len(self.buf)))
            end = self.pos % len(self.buf)
            if n <= end:
                a = self.buf[end - n:end].copy()
            else:
                a = np.concatenate([self.buf[len(self.buf) - (n - end):], self.buf[:end]])
            return a, self.pos - n

    def last(self, seconds: float) -> np.ndarray:
        return self.since(0, seconds)[0]


class Ears:
    def __init__(self, models: Path, device: str = "cpu"):
        self.models = models
        self.device = device         # "cuda" or "cpu"
        self.voice, self.music = Ring(), Ring()
        self.lock = threading.Lock()
        self.state = {"speech": "off", "sounds": "off", "heard": "", "word": "", "word_at": 0.0,
                      "sound": "", "sound_label": "", "sound_p": 0.0, "sound_at": 0.0, "music": "", "music_p": 0.0,
                      "sound_rank": 1, "speech_ms": None, "song_ms": None, "clap_ms": None, "speech_at": 0.0, "sung": "",
                      "lyric": "", "lyric_at": 0.0, "lyric_word": "", "word_said": "",
                      "raw": {"voice": "", "music": ""}, "counts": {}}
        self.voice_at = 0.0          # the voice activity detector last heard speech (no noise events while talking)
        self.beat_at = 0.0           # the last beat of the music (set by the engine): no noise events while it plays
        self.wanted = {"voice": False, "sounds": True, "music": False, "lyrics": False}
        self._genre_p = None         # smoothed probabilities of the music families
        self._song = Recent()        # things sung lately, each sung word once
        self._sung = []              # (time, words) of the words counted in the song lately
        self._lyric_queue = collections.deque(maxlen=12)   # (time sung, thing, word sung) waiting to be shown
        self._mic_reading = False
        self._song_ear = None        # lyrics.SongEar: the voice split off the music, read by Whisper
        self._whisper = None
        self._clap = None
        self._whisper_lock, self._clap_lock = threading.Lock(), threading.Lock()
        # the microphone and the song each in their own thread: in one thread a reading of the song (0.3 to 0.7 s next
        # to Jeveration) held up a word called into the microphone, and the other way round
        threading.Thread(target=self._speech_loop, args=("voice",), daemon=True, name="whisper-mic").start()
        threading.Thread(target=self._speech_loop, args=("music",), daemon=True, name="whisper-song").start()
        threading.Thread(target=self._clap_loop, daemon=True, name="clap").start()

    # ---- input
    def push(self, pcm: bytes, rate: int, kind: str = "voice") -> None:
        """16-bit PCM from the page; kind: voice (microphone), music or both"""
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], np.int16).astype(np.float32) / 32768.0
        self.push_float(x, rate, kind)

    def push_float(self, x: np.ndarray, rate: int, kind: str = "voice") -> None:
        if not len(x):
            return
        if rate != RATE and 8000 <= rate <= 192000:
            n = int(round(len(x) * RATE / rate))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        if kind in ("voice", "both"):
            self.voice.push(x)
        if kind in ("music", "both"):
            self.music.push(x)

    @property
    def reading(self) -> bool:
        """Whisper reads the song or a call into the microphone right now, or the voice is being split off the music:
        the engine waits a moment with its next picture, so the words come sooner (next to Jeveration a reading took
        0.8 s, alone 0.25 s; the separation next to Jeveration at 8 pictures/s 0.45 to 0.85 s per reading)"""
        return self._mic_reading or bool(self._song_ear and self._song_ear.reading)

    def want(self, voice: bool, music: bool, sounds: bool = True, lyrics: bool = False) -> None:
        """voice: words from the microphone; sounds: noises from it; music: the music style; lyrics: words sung in the
        system audio"""
        self.wanted.update(voice=voice, music=music, sounds=sounds, lyrics=lyrics)

    def snapshot(self) -> dict:
        self._advance_lyrics(time.time())
        with self.lock:
            d = dict(self.state)
            d["raw"] = dict(d["raw"])
            d["counts"] = {k: {x: v[x] for x in ("vad", "hits", "read")} for k, v in d["counts"].items()}
        now = time.time()
        d["voice_level"] = round(self.voice.level, 4) if now - self.voice.at < 1.0 else 0.0
        d["music_level"] = round(self.music.level, 4) if now - self.music.at < 1.0 else 0.0
        return d

    def _set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    # ---- loading
    def preload(self) -> None:
        """Whisper, the voice separation and CLAP right away: their graphics memory has to be in place before
        Jeveration decides where its word table goes, and the first word should not wait for CUDA to set up its
        kernels"""
        for name, load in (("Whisper", self._load_whisper), ("voice separation", lambda: self._song_reader().load()),
                           ("CLAP", self._load_clap)):
            try:
                load()
            except Exception as e:   # one that does not load does not stop the others; the page shows why
                traceback.print_exc()
                self._set(ear_error=f"{name}: {type(e).__name__}: {e}"[:300])

    def _song_reader(self):
        """the reader of the song's words (created on first use)"""
        if self._song_ear is None:
            from lyrics import SongEar
            self._song_ear = SongEar(modelfiles.ear_dirs(self.models)["separator"],
                                     whisper=lambda: self._whisper or self._load_whisper(), device=self.device)
        return self._song_ear

    @property
    def song_log(self):
        """the last readings of the song (GET /lyrics): what Whisper heard, the words counted and dropped, and why"""
        return self._song_ear.log if self._song_ear else []

    def _load_whisper(self):
        with self._whisper_lock:
            if self._whisper is None:
                self._set(speech="loading")
                from faster_whisper import WhisperModel
                from faster_whisper.vad import get_speech_timestamps
                gpu = self.device == "cuda"
                model = WhisperModel(str(modelfiles.ear_dirs(self.models)["whisper"]), device="cuda" if gpu else "cpu",
                                     compute_type="int8_float16" if gpu else "int8", cpu_threads=4)
                noise = (np.random.default_rng(0).standard_normal(VAD_RATE) * 0.01).astype(np.float32)
                get_speech_timestamps(noise)
                list(model.transcribe(noise, task="transcribe", language="en", beam_size=1, vad_filter=False,
                                      without_timestamps=True)[0])
                self._whisper = model
                self._set(speech="listening")
            return self._whisper

    def _load_clap(self) -> dict:
        with self._clap_lock:
            if self._clap is None:
                self._set(sounds="loading")
                import torch
                from transformers import ClapModel, ClapProcessor

                path = str(modelfiles.ear_dirs(self.models)["clap"])
                dev = torch.device(self.device)
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                model = ClapModel.from_pretrained(path, dtype=dtype).eval().to(dev)
                proc = ClapProcessor.from_pretrained(path)
                c = {"torch": torch, "model": model, "proc": proc, "dev": dev, "dtype": dtype,
                     "scale": float(model.logit_scale_a.exp()) if hasattr(model, "logit_scale_a") else 100.0}
                with torch.inference_mode():
                    def texts(labels):
                        inp = proc(text=[f"This is a sound of {x}." for x in labels], return_tensors="pt",
                                   padding=True).to(dev)
                        return _unit(torch, model.get_text_features(**inp)).float()
                    c["sound_emb"] = texts(list(SOUNDS) + QUIET)
                    c["genre_emb"] = texts(list(GENRES))
                    # only the audio side is needed from now on
                    model.text_model, model.text_projection = None, None
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                    self._audio_emb(c, np.zeros(RATE, np.float32))
                self._clap = c
                self._set(sounds="listening")
            return self._clap

    def drop_whisper(self) -> None:
        """let go of Whisper (its graphics memory) while no words are wanted; it loads again when they are"""
        with self._whisper_lock:
            if self._whisper is None:
                return
            self._whisper = None
        if self._song_ear:
            self._song_ear.drop()
        self._set(speech="off")

    def park(self) -> None:
        """let go of Whisper, the voice separation and CLAP (their graphics memory); preload() brings them back"""
        with self._whisper_lock:
            self._whisper = None
        if self._song_ear:
            self._song_ear.drop()
        with self._clap_lock:
            self._clap = None
        self._set(speech="off", sounds="off")

    @staticmethod
    def _audio_emb(c: dict, a: np.ndarray):
        inp = c["proc"](audio=[a], sampling_rate=RATE, return_tensors="pt").to(c["dev"])
        if "input_features" in inp:
            inp["input_features"] = inp["input_features"].to(c["dtype"])
        return _unit(c["torch"], c["model"].get_audio_features(**inp)).float()

    # ---- words
    def _sung_words(self, words: list[dict]) -> None:
        """words counted in the song (lyrics.SongEar): the thing to draw from the line just sung, or the song's
        theme between verses"""
        ear, now = self._song_ear, time.time()
        text = ear.text if ear else ""
        with self.lock:
            self.state["raw"]["music"] = text[:120]
        if text:
            self._set(sung=text, sung_at=now)
        if not words:
            return
        new = {w["word"] for w in words}
        self._sung = [x for x in self._sung if now - x[0] < 12.0] + [(now, new)]
        # the things from the whole line heard (the context), counted only for the words sung since the last reading
        line = text or " ".join(w["word"] for w in words)
        phrases = things_sung(clean_text(line, marks=True), animals=self.wanted["sounds"], recent=self._song, now=now,
                              new=new, names=proper_names(line))
        if ear and ear.log:
            ear.log[-1]["picked"] = [p for p, _ in phrases]
        with self.lock:
            # the same thing again within a few seconds (a repeated line) is not queued again
            fresh = [(p, w) for p, w in phrases if not (p == self.state["lyric"]
                                                         and now - self.state["lyric_at"] < LYRIC_STALE)]
            new = [x for x in fresh if x[1]]
            if new:
                # the newest line wins:
                # what earlier lines left waiting goes, with a thing shown 3 s it would only come late
                self._lyric_queue.clear()
                self._lyric_queue.extend((now, p, w) for p, w in new)
            elif fresh and not self._lyric_queue:
                # only the song's theme (nothing new sung): it keeps the subject, without pushing anything away
                self._lyric_queue.append((now, *fresh[0]))
        self._advance_lyrics(now)

    def _advance_lyrics(self, now: float) -> None:
        """the next thing sung, one per LYRIC_EVERY seconds, in the order sung; one that waited too long is dropped"""
        with self.lock:
            if not self._lyric_queue or now - self.state["lyric_at"] < LYRIC_EVERY:
                return
            while self._lyric_queue and now - self._lyric_queue[0][0] > LYRIC_STALE:
                self._lyric_queue.popleft()
            if self._lyric_queue:
                _, self.state["lyric"], self.state["lyric_word"] = self._lyric_queue.popleft()
                self.state["lyric_at"] = now

    def _heard(self, text: str, source: str = "voice") -> None:
        """a transcription from the microphone: a spoken word (the song's words come through _sung_words)"""
        clean = clean_text(text)
        with self.lock:
            self.state["raw"][source] = text[:120]
        if not clean or clean in HALLUCINATED or SUBTITLES.search(text.lower()):
            return
        now = time.time()
        marked = clean_text(text, marks=True)
        if self._sung and any(set(clean.split()) & words - STOP for t, words in self._sung):
            # the microphone heard the song (it was in the system sound a moment ago): not the user's own word
            with self.lock:
                self.state["raw"][source] = "(" + text[:110] + ")"
            return
        phrase = subject_from(marked, animals=self.wanted["sounds"])
        self._set(heard=text, speech_at=now)
        if phrase:   # also the same word again: it comes back when the music had taken over in between
            self._set(word=phrase, word_at=now, word_said=said_word(marked, phrase, _key(phrase)))

    def _read(self, model, vad, ring: Ring, k: dict, partial_every: float):
        """the next utterance of one input, or None: Whisper only runs when the voice activity detector hears speech
        (or singing), on that utterance; a long one is read in between, every partial_every seconds"""
        from faster_whisper.vad import get_speech_timestamps

        pos = ring.pos
        if pos - k["checked"] < RATE // 5:
            return None
        k["checked"] = pos
        win, start = ring.since(max(k["done"], pos - 5 * RATE))
        if len(win) < RATE // 4:
            return None
        peak = float(np.abs(win).max())
        if peak < 0.004:          # silence
            return None
        a16 = to16k(win) * min(0.5 / peak, 30.0)
        spans = get_speech_timestamps(a16, vad)
        k["vad"] += 1
        if not spans:
            return None
        k["hits"] += 1
        if ring is self.voice:
            self.voice_at = time.time()
        s0, s1 = spans[0]["start"], spans[-1]["end"]
        ended = len(a16) - s1 >= 0.3 * VAD_RATE
        if not ended and (s1 - s0 < 1.5 * VAD_RATE or time.time() - k["partial_at"] < partial_every):
            return None
        if ring is self.voice and _drowned(ring, win, start, s0, s1):
            # the microphone hears the music from the speakers: what Silero takes for speech there is not louder than
            # the sound before it, so it is nobody talking to the picture
            k["done"] = start + min(len(a16), s1) * 3
            k["drowned"] = k.get("drowned", 0) + 1
            return None
        # a short call from the microphone (a word or two) is read more carefully: beam search and more quiet around
        # it; long ones and singing stay fast. No list of likely words as a hint: on unclear sound Whisper wrote
        # the first of them ('Dragon.') again and again.
        call = ring is self.voice and s1 - s0 < 2.0 * VAD_RATE
        pad = int((0.35 if call else 0.15) * VAD_RATE)
        clip = a16[max(0, s0 - pad): s1 + pad]
        opts = {"beam_size": 5} if call else {"beam_size": 1}
        t = time.perf_counter()
        self._mic_reading = True
        try:
            segs, _ = model.transcribe(clip, task="transcribe", language="en", vad_filter=False,
                                       without_timestamps=True, condition_on_previous_text=False, **opts)
            text = " ".join(x.text.strip() for x in segs if x.no_speech_prob < 0.6).strip()
        finally:
            self._mic_reading = False
        k["read"] += 1
        self._set(speech_ms=round((time.perf_counter() - t) * 1000))
        if ended:
            k["done"] = start + min(len(a16), s1 + pad) * 3
        else:
            k["partial_at"] = time.time()
        return text

    def _speech_loop(self, name: str) -> None:
        """one input: the microphone (checked every 0.2 s, Silero, then Whisper on the utterance) or the song (the
        reader decides when its next step is due; checked every 0.1 s)"""
        from faster_whisper.vad import VadOptions

        vad = VadOptions(threshold=0.45, min_speech_duration_ms=120, min_silence_duration_ms=250, speech_pad_ms=100)
        ring, every, partial_every = (self.voice, 0.2, 1.0) if name == "voice" else (self.music, 0.1, 0.0)
        k = {"checked": 0, "done": 0, "partial_at": 0.0, "vad": 0, "hits": 0, "read": 0}
        with self.lock:
            self.state["counts"][name] = k
        while True:
            time.sleep(every)
            try:
                on = self.wanted["voice"] if name == "voice" else self.wanted["lyrics"]
                if not on:
                    k["checked"] = k["done"] = ring.pos
                    if name == "music" and self._song_ear:
                        self._song_ear.last_pos = None      # start fresh when the song comes back
                    continue
                if name == "music":
                    words = self._song_reader().step(ring)
                    if words is not None:
                        k["read"] += 1
                        e = self._song_ear.log[-1] if self._song_ear.log else {}
                        self._set(song_ms=e.get("ms_split", 0) + e.get("ms_read", 0))
                        self._sung_words(words)
                    continue
                model = self._whisper or self._load_whisper()
                text = self._read(model, vad, ring, k, partial_every)
                if text is not None:
                    self._heard(text, name)
            except Exception as e:
                traceback.print_exc()
                self._set(speech="error: " + str(e)[:200])
                time.sleep(5)

    # ---- sounds and music style
    def _clap_loop(self) -> None:
        next_music = 0.0
        while True:
            time.sleep(0.75 if self.device == "cuda" else 1.5)
            if not (self.wanted["voice"] or self.wanted["music"]):
                continue
            try:
                c = self._clap or self._load_clap()
                torch = c["torch"]
                now = time.time()
                with torch.inference_mode():
                    # sounds: from the microphone, the last 2 s
                    if self.wanted["voice"] and self.wanted["sounds"] and now - self.voice.at < 1.0:
                        a = self.voice.last(2.0)
                        if len(a) >= RATE // 2 and float(np.sqrt(np.mean(a * a))) > 0.003:
                            t = time.perf_counter()
                            p = torch.softmax(self._audio_emb(c, a) @ c["sound_emb"].T * c["scale"], -1)[0]
                            self._set(clap_ms=round((time.perf_counter() - t) * 1000))
                            i = int(p.argmax())
                            labels = list(SOUNDS) + QUIET
                            quiet = float(p[len(SOUNDS):].max())
                            # An event must clearly beat talking, music and silence. While someone talks only an
                            # animal counts, and a surer one: a clap, a cough or footsteps then were the speaker.
                            # While music plays, only an animal counts as well: CLAP took a hi-hat for "a clock
                            # ticking" again and again.
                            talking = now - self.voice_at < 2.5 or now - self.state["speech_at"] < 3.0
                            music = now - self.beat_at < 3.0
                            animal = i < len(SOUNDS) and labels[i] in ANIMALS
                            if animal:
                                need = 0.6 if (talking or music) else 0.45
                            else:
                                need = None if (talking or music) else 0.6
                            if (need is not None and i < len(SOUNDS) and float(p[i]) > need
                                    and float(p[i]) > 1.5 * quiet):
                                self._set(sound=SOUNDS[labels[i]], sound_label=labels[i], sound_rank=2 if animal else 1,
                                          sound_p=round(float(p[i]), 2), sound_at=now)
                    # music style: from what plays, every 5 s on the last 10 s
                    if self.wanted["music"] and now >= next_music and now - self.music.at < 2.0:
                        next_music = now + 5.0
                        a = self.music.last(10.0)
                        if len(a) >= 3 * RATE and float(np.sqrt(np.mean(a * a))) > 0.003:
                            p = torch.softmax(self._audio_emb(c, a) @ c["genre_emb"].T * c["scale"], -1)[0]
                            p = p.cpu().numpy()
                            fams = list(FAMILIES)
                            fam_p = np.zeros(len(fams), np.float32)
                            for label, prob in zip(GENRES, p):
                                fam_p[fams.index(GENRES[label])] += prob
                            # smoothed over the checks, so one odd window does not switch the look
                            self._genre_p = fam_p if self._genre_p is None else 0.65 * self._genre_p + 0.35 * fam_p
                            i = int(self._genre_p.argmax())
                            self._set(music=fams[i], music_p=round(float(self._genre_p[i]), 2))
            except Exception as e:
                traceback.print_exc()
                self._set(sounds="error: " + str(e)[:200])
                time.sleep(5)


def _unit(torch, out):
    """transformers 5 returns an output object whose pooler_output is the projected vector; normalized here"""
    x = out.pooler_output if hasattr(out, "pooler_output") else out
    return torch.nn.functional.normalize(x, dim=-1)
