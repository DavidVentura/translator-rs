"""Burmese. Text in the older Zawgyi font encoding uses the same codepoints for other
letters, so lines that are not well-formed Unicode Burmese are dropped."""

import re

from script import Fonts, Member, Script

_LETTER = "\u1000-\u102a\u103f\u104e"
_MARKS = "(?:\u1039[\u1000-\u1021]|[\u102b-\u1038\u103a-\u103e])"
_SYLLABLE = re.compile(f"([{_LETTER}])({_MARKS}*)")
_MARK = re.compile(_MARKS)
_RANK = {c: i for i, c in enumerate("\u103b\u103c\u103d\u103e\u1031\u102d\u102e\u1032\u102f\u1030\u102b\u102c\u1036\u1037\u103a\u1038", 2)}
_BAD = "\u1039"


def _syllable(match: re.Match) -> str:
    """One letter and its marks in storage order. An impossible set becomes a lone virama."""
    base, marks = match[1], _MARK.findall(match[2])
    if len(set(marks)) < len(marks):
        return _BAD
    # A killed letter can still carry a medial: ယောက်ျား.
    killed = marks[:1] if marks[:1] == ["\u103a"] and len(marks) > 1 and marks[1][0] in "\u1039\u103b" else []
    return base + "".join(killed + sorted(marks[len(killed):], key=lambda m: _RANK.get(m, 1)))


def _normalize(line: str) -> str:
    line = re.sub("[\u200b\u200c\u200d\u2060\u00ad]", "", line)
    if re.search("[\u102b-\u103e]", _SYLLABLE.sub("", line)):
        return ""
    line = _SYLLABLE.sub(_syllable, line)
    if re.search(f"{_BAD}(?![\u1000-\u1021])", line):
        return ""
    line = line.replace("\u1025\u103a", "\u1009\u103a").replace("\u1025\u102e", "\u1026").replace("၄င်း", "၎င်း")
    line = line.replace("\u101e\u103c\u1031\u102c\u103a", "\u102a").replace("\u101e\u103c", "\u1029")
    # Zero and the letter Wa are drawn the same, and so are often typed for each other.
    line = re.sub("(?<=[\u1040-\u1049])\u101d(?![\u102b-\u103e])", "\u1040", line)
    return re.sub("(?<![\u1040-\u1049.,])\u1040(?![\u1040-\u1049.,])", "\u101d", line)


SCRIPT = Script(
    name="burmese",
    members=(
        Member(
            "burmese",
            Fonts(
                print=(
                    "Noto Sans Myanmar", "Pyidaungsu", "TharLon", "Ours-Unicode", "PangLong", "Hopone", "Myanmar Census", "Shan", "ThanLwin",
                    "Myanmar Jojar Pro", "Masterpiece Uni Sans", "Masterpiece Uni Round", "Masterpiece Uni Type", "Myanmar Sanpya",
                    "Myanmar Sagar", "Myanmar Tagu", "Myanmar Pauklay", "Myanmar Sabae", "Myanmar Gantgaw", "Myanmar Chatu Light",
                ),
                book=(
                    "Noto Serif Myanmar", "Padauk", "Padauk Book", "Padauk Sagar", "Myanmar3", "MON3 Anonta 1", "NK SSmart2", "Masterpiece Uni Serif",
                ),
                sign=(
                    "Myanmar Kuttar", "Myanmar Khyay", "Myanmar Waso", "Myanmar Yinmar", "Myanmar Ponenyet", "Myanmar Nayone", "Myanmar Chatu",
                    "Myanmar Phetsot", "Myanmar Njaun", "Myanmar Thuriya", "Masterpiece Daung", "Masterpiece Daung Round", "Masterpiece VOval",
                    "Masterpiece Taw Win", "Masterpiece Stadium", "SM02_KanBaung", "SM04_Moon", "SM06_LaikPyar", "SM07_Virus", "SM08_AntiVirus",
                    "SM09_BeeZee", "MM Bagan", "Myanmar Flower", "KengTawng.002", "Inle Geometric", "Sagaing Square", "Taunggyi Wide",
                    "Thanlwin Black", "Kawthaung Corsair",
                ),
                other=(
                    "Masterpiece Yay Chan Zin", "Masterpiece Parabaik", "Masterpiece Uni HandScript", "Masterpiece Lakwel", "SM01_WaTokeLay",
                    "Masterpiece Spring Revolution", "SM03_KaWai", "Masterpiece CTL", "Myanmar Phiksel", "Myanmar Phiksel Smooth",
                    "OT Free02_mmDot", "OT Free01_ChiangMai",
                ),
            ),
            (
                ("င", "ဂ"), ("ပ", "ဎ"), ("ဗ", "ပ"), ("ဟ", "ဘ"), ("ထ", "ယ"), ("ဆ", "ထ"), ("ရ", "ခ"), ("သ", "ယ"), ("စ", "ဓ"), ("ဒ", "အ"),
                ("ည", "ဉ"), ("ာ", "ါ"), ("ိ", "ီ"), ("ိ", "ံ"), ("ု", "ူ"), ("့", "း"), ("ွ", "ှ"), ("ျ", "ြ"), ("ဲ", "်"), ("၇", "ရ"), ("၁", "၂"),
                ("၃", "၄"), ("၅", "၉"), ("န", "ဏ"),
            ),
            blocks=((0x1000, 0x104F),),
        ),
    ),
    corpus=("wiki:my",),
    symbols="".join(chr(0x1040 + i) for i in range(10)) + "၌၍၎၏",
    sentence_end="။၊",
    syllable=f"[{_LETTER}](?:{_MARKS}|[\u1000-\u1021](?=\u1037?\u103a|\u1039))*|[\u1040-\u1049]+|[\u104c-\u104f]",
    normalize=_normalize,
    stretch=1.5,
    currency="$",
    dial="+95",
    tld="mm",
    apt_fonts=("fonts-sil-padauk", "fonts-noto-core", "fonts-noto-extra"),
    google_fonts=("myanmar",),
    reorder=True,
    family_weights={
        "Noto Sans Myanmar": 3, "Pyidaungsu": 4, "Shan": 2, "Masterpiece Uni Type": 0.3, "Myanmar3": 2, "Padauk": 2, "Noto Serif Myanmar": 2,
        "Inle Geometric": 0.3, "Sagaing Square": 0.3, "Taunggyi Wide": 0.3, "Thanlwin Black": 0.3, "Kawthaung Corsair": 0.3,
        "Masterpiece CTL": 0.3, "Myanmar Phiksel": 0.3, "Myanmar Phiksel Smooth": 0.3, "OT Free02_mmDot": 0.3, "OT Free01_ChiangMai": 0.3,
        "SM03_KaWai": 0.3, "Masterpiece Spring Revolution": 0.5, "Masterpiece Yay Chan Zin": 2, "Masterpiece Parabaik": 2,
    },
)
