"""Georgian. See GEORGIAN.md.

All-caps text is written in Mtavruli, a separate codepoint range with its own shapes. It
gets its own classes and the label keeps what is on the page.
"""

import random
from functools import lru_cache

import freetype

import recgen
from script import Caps, Fonts, Member, Script, Text

MKHEDRULI = "".join(chr(c) for c in range(0x10D0, 0x10F1))  # the modern alphabet

# Letters whose small form descends below the baseline. Capitals sit on it.
_CAPS_PROBE = "ბგდვზჟპყჭჯჰ"
_CAPS_PROBE_PX = 44


@lru_cache(maxsize=None)
def _descent(path: str) -> int:
    face = recgen._ft_face(path)
    face.set_pixel_sizes(0, _CAPS_PROBE_PX)
    deepest = 0
    for ch in _CAPS_PROBE:
        if face.get_char_index(ord(ch)):
            face.load_char(ch, freetype.FT_LOAD_RENDER)
            deepest = max(deepest, face.glyph.bitmap.rows - face.glyph.bitmap_top)
    return deepest


def _caps_faces(fonts: tuple[str, ...]) -> dict:
    """Faces that draw capitals at the small letters' codepoints, mapped onto Mtavruli.

    BPG's Caps families predate Unicode 11. Left alone they would teach capital shapes under
    small-letter labels. They are recognised by how they draw, since a face named Caps may
    be a titling face."""
    letters = [chr(c) for c in range(0x10D0, 0x10FB)]
    remap = tuple([(ch.upper(), ch) for ch in letters] + [(ch, None) for ch in letters])
    return {
        p: remap for p in fonts
        if recgen._ft_face(p).get_char_index(0x10D0)
        and not recgen._ft_face(p).get_char_index(0x1C90)
        and _descent(p) <= _CAPS_PROBE_PX // 20
    }


def _separator(text: Text, rng: random.Random) -> str:
    return f"{text.word(rng)} ჻ {text.word(rng)}"


# BPG is what Georgian print and signs use. BPG DedaEna Block draws a grid over the letters.
_FONTS = Fonts(
    print=(
        "Noto Sans Georgian", "Google Sans", "BPG DejaVu Sans 2011 GNU-GPL",
        "BPG Glaho GPL&GNU", "BPG Ingiri GPL&GNU", "BPG Algeti GPL&GNU", "BPG Sans Modern GPL&GNU",
        "BPG Sans Regular GPL&GNU", "BPG Sans Medium GPL&GNU", "BPG Courier GPL&GNU", "BPG Courier S GPL&GNU",
        "BPG Excelsior GPL&GNU", "BPG Excelsior Condencerd GPL&GNU",
    ),
    book=(
        "Noto Serif Georgian", "BPG Serif GPL&GNU", "BPG Serif Modern GPL&GNU", "BPG Chveulebrivi GPL&GNU",
        "BPG Elite GPL&GNU", "BPG Gorda GPL&GNU", "BPG Nino Medium GPL&GNU", "BPG Nino Medium Cond GPL&GNU",
    ),
    sign=(
        "BPG Mrgvlovani Caps GNU&GPL", "BPG Mrgvlovani GPL&GNU", "BPG Excelsior Caps GPL&GNU", "BPG Nateli Caps GPL&GNU",
        "BPG Sans GPL&GNU",
    ),
    other=("BPG Nateli GPL&GNU", "BPG Nateli Condenced GPL&GNU",),
)

# Measured from the fonts: how much two letters overlap when drawn. See GEORGIAN.md.
_LOOKALIKES = (
    ("ს", "ხ"), ("Ს", "Ხ"), ("მ", "ძ"), ("Მ", "Ძ"), ("ე", "ქ"), ("ე", "ვ"), ("ო", "რ"), ("ნ", "ხ"),
    ("ძ", "d"), ("ხ", "b"), ("ნ", "6"), ("ი", "o"),
)

SCRIPT = Script(
    name="georgian",
    members=(Member("georgian", _FONTS, _LOOKALIKES, blocks=((0x10D0, 0x10FA), (0x1C90, 0x1CBA))),),
    corpus=(
        "leipzig:kat_wikipedia_2021_100K", "leipzig:kat_news_2020_100K", "leipzig:kat-ge_web_2019_100K",
    ),
    letters=MKHEDRULI + MKHEDRULI.upper(),
    symbols="჻",
    currency="₾€$",
    dial="+995",
    tld="ge",
    # Debian's Noto has no Latin and no digits.
    apt_fonts=("fonts-bpg-georgian", "fonts-noto-core", "fonts-noto-extra"),
    google_fonts=("georgian",),
    caps=Caps(line=0.12, word=0.08, target=8000),
    place={"჻": _separator},
    font_remap=_caps_faces,
)
