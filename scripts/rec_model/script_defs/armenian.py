import recgen
from script import Caps, Fonts, Member, Script

SMALL = "".join(chr(c) for c in range(0x0561, 0x0588))  # ա..և
CAPITAL = "".join(chr(c) for c in range(0x0531, 0x0557))


def _upper(text: str) -> str:
    # Unicode capitalises և as ԵՒ, the classical spelling. Armenia writes ԵՎ.
    return text.replace("և", "ԵՎ").upper()


# Faces that draw a pomegranate ornament or a placeholder at the dram sign.
_NO_DRAM = ("GHEA", "GAA ", "Rursus")


def _wrong_dram(fonts: tuple[str, ...]) -> dict:
    return {p: (("֏", None),) for p in fonts if recgen._ft_face(p).family_name.decode().startswith(_NO_DRAM)}


_FONTS = Fonts(
    print=(
        "Noto Sans Armenian", "Noto Serif Armenian", "Google Sans", "Arian AMU", "Arian AMU Mono", "DejaVu Sans",
        "DejaVu Sans Mono", "DejaVu Serif", "FreeSans", "GHEA Grapalat", "GAA Gayane", "Mardoto", "Montserrat arm",
        "Webstart", "Iosevka Charon", "Iosevka Charon Mono", "JetBrains Mono Armenian", "OpenMono", "Catrinity",
        "Simple CLM", "Nortar", "Arm Hmk's Light",
    ),
    book=("Arian Grqi", "GHEA Mariam", "Arian AMU Serif", "FreeSerif", "MPH 2B Damase", "Kelvinch", "Nin"),
    sign=(
        "Armenian Road Sign Font", "Arm Hmk's Bebas Neue", "Atyan Dsegh", "Har8 Black Ops One", "Oldtimer",
        "Nikkyou Sans", "Nishiki-teki", "Bokonique", "Kurland", "Yerevanyan", "Braind Gyumri", "Braind Republic",
        "Braind Yerevan",
    ),
    other=(
        "EminScript", "SetoFont", "Bainsley", "Nicolo", "OptimaModoki", "Arti Porto v01", "Braind Amanor", "Calama",
        "Grqalir", "OpenGOST type A", "OpenGOST type B", "FreeMono", "Handjet", "Tiny5", "Tiny5 Duo",
    ),
)

_LOOKALIKES = (
    ("Ս", "Ա"), ("Մ", "Ա"), ("Ց", "Յ"), ("Ւ", "Ի"), ("հ", "Հ"), ("հ", "ի"), ("շ", "չ"), ("բ", "ր"), ("դ", "ղ"),
    ("ե", "ն"), ("գ", "զ"), ("զ", "ղ"), ("և", "ե"), ("լ", "յ"),
    ("ո", "n"), ("ս", "u"), ("հ", "h"), ("օ", "o"), ("ց", "g"), ("Ս", "U"), ("Օ", "O"), ("Տ", "S"),
)


SCRIPT = Script(
    name="armenian",
    members=(Member("armenian", _FONTS, _LOOKALIKES, blocks=((0x0531, 0x058F),)),),
    # Western Armenian keeps the spelling that everything printed before 1922 has.
    corpus=("wiki:hy", "wiki:hyw"),
    letters=SMALL + CAPITAL,
    symbols="՛՜՝՞«»",  # the first four sit inside or after the word they mark
    sentence_end="։",
    currency="֏€$",
    dial="+374",
    tld="am",
    apt_fonts=("fonts-noto-core", "fonts-noto-extra"),
    google_fonts=("armenian",),
    # Prose has capitals at the start of words, so signs need less help than in Georgian.
    caps=Caps(line=0.15, word=0.05, target=3000, upper=_upper),
    font_remap=_wrong_dram,
    tracked_frac=0.15,
    # Books and newspapers are set in faces like Grqi, slanted or upright, whose ե ն հ ր
    # are easily confused by a model that has only seen modern type.
    family_weights={"Arian Grqi": 10, "GHEA Mariam": 3, "Armenian Road Sign Font": 3, "Noto Sans Armenian": 3, "Noto Serif Armenian": 3},
)
