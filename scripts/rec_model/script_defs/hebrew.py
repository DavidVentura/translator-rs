import random

from script import Fonts, Member, Script, Text

LETTERS = "".join(chr(c) for c in range(0x05D0, 0x05EB))
# Word-final only. They reach labels through real corpus words and nothing else.
FINALS = "ךםןףץ"


def _letters(rng: random.Random, n: int) -> str:
    return "".join(rng.choice([c for c in LETTERS if c not in FINALS]) for _ in range(n))


def _geresh(text: Text, rng: random.Random) -> str:
    return f"{_letters(rng, 1)}׳ {text.word(rng)}"


def _gershayim(text: Text, rng: random.Random) -> str:  # acronyms: before the last letter
    return f"{_letters(rng, rng.randint(1, 2))}״{_letters(rng, 1)} {text.word(rng)}"


def _maqaf(text: Text, rng: random.Random) -> str:
    return f"{text.word(rng)}־{text.word(rng)}"


_FONTS = Fonts(
    print=(
        "Noto Sans Hebrew", "Google Sans", "Arimo", "Assistant", "Heebo", "Open Sans", "Rubik", "IBM Plex Sans Hebrew",
        "Alef", "Cousine", "Lunasima", "Varela Round", "Miriam Libre", "Miriam CLM", "Miriam Mono CLM", "Nachlieli CLM",
        "Simple CLM", "M PLUS 1p", "Rounded Mplus 1c", "Fredoka",
    ),
    # David and Frank Ruehl are what Hebrew print looks like. Noto alone confused ס/ם and מ/ח.
    book=(
        "David Libre", "David CLM", "Frank Ruhl Libre", "Frank Ruehl CLM", "Hadasim CLM", "Drugulin CLM", "Keter YG", "Shofar", "Tinos",
        "Noto Serif Hebrew", "Libertinus Serif", "Bona Nova", "Cardo", "Ezra SIL", "Ezra SIL SR", "Bellefair",
    ),
    sign=(
        "Aharoni CLM", "Secular One", "Suez One", "Karantina", "Amatic SC", "Rubik Bubbles", "Rubik Dirt",
        "Rubik Spray Paint",
    ),
    other=(
        "Gveret Levin", "Playpen Sans Hebrew", "Solitreo", "Ellinia CLM", "Yehuda CLM", "Stam Ashkenaz CLM",
        "Stam Sefarad CLM", "Noto Rashi Hebrew", "Cascadia Mono", "Handjet", "Rubik Distressed", "Rubik Wet Paint",
        "Rubik Vinyl",
    ),
)

_LOOKALIKES = (("ס", "ם"), ("מ", "ח"), ("ב", "כ"), ("ד", "ר"), ("ה", "ח"), ("ו", "ז"), ("ו", "ן"))


SCRIPT = Script(
    name="hebrew",
    members=(Member("hebrew", _FONTS, _LOOKALIKES, blocks=((0x05D0, 0x05EA),)),),
    corpus=("leipzig:heb_wikipedia_2021_100K", "leipzig:heb_news_2020_100K"),
    letters=LETTERS,
    symbols="־׳״",
    # Vowel points and cantillation, which modern text omits. U+05BE is the maqaf.
    strip="".join(chr(c) for c in range(0x0591, 0x05C8) if c != 0x05BE),
    currency="₪€$",
    dial="+972",
    tld="co.il",
    apt_fonts=("culmus", "fonts-sil-ezra", "fonts-noto-core"),
    google_fonts=("hebrew",),
    rtl=True,
    place={"׳": _geresh, "״": _gershayim, "־": _maqaf},
)
