"""Amharic, with Tigrinya text for the letters only it uses. One syllable is one character.

The lookalikes are the letters that overlap most when drawn, measured from the fonts.
"""

import re

from script import Fonts, Member, Script

LETTER = "[\u1200-\u135a]"


def _normalize(line: str) -> str:
    """Ethiopic punctuation typed as colons, put back to the sign it is drawn as."""
    line = re.sub(r"[፡:]\s?[፡:]", "።", line)
    line = re.sub(f"(?<={LETTER}) ?[፡:]-", "፦", line)
    return re.sub(f"(?<={LETTER}):(?={LETTER})", "፡", line)


SCRIPT = Script(
    name="amharic",
    members=(
        Member(
            "amharic",
            Fonts(
                print=(
                    "Noto Sans Ethiopic", "Google Sans", "Menbere", "Droid Sans Ethiopic", "Ethiopic Abay", "Ethiopic Sadiss",
                    "Ethiopic LeTewahedo", "Shiromeda", "Shiromeda Serif", "Meaza", "Neteru", "Godana", "Entoto", "Tsehay Slab",
                    "A0 Addis Abeba Unicode", "A0 Tesfa Unicode", "ዋልድባ - ህዋእ", "ዋልድባ - ውቂያኖስ", "ዋልድባ - ዘላን",
                    "Hibur Mono", "HH Lemd Mono", "Geez_Gofa_mono_C",
                ),
                book=(
                    "Noto Serif Ethiopic", "Abyssinica SIL", "FreeSerif", "Ethiopic Lessan", "Ethiopic WashRa Bold",
                    "Ethiopic WashRa SemiBold", "ዋልድባ - ጅረት", "Brana", "GF Zemen Unicode", "Tayitu", "A0 Desta Unicode", "Abba Garima",
                ),
                sign=(
                    "SurGraphics", "Ethiopic Addis", "Adwa", "Adwa Sans Serif", "ዋልድባ - የብሰ", "ዋልድባ - ፋንትዋ", "Addis-Sans",
                    "Addis-Sans-Italic", "Geez_Gofa_C", "Jegena-zamaric", "JegenaTitle-zamaric", "SELAM", "ADIL", "ketefa", "Agbalumo", "Tera",
                ),
                other=(
                    "Geʾez Handwriting", "Chiret", "zamaric emegua", "Ethiopic Dire Dawa", "ዋልድባ - ጥንት", "ዋልድባ - ይገዙ ብሥራት ጎቲክ",
                    "ዋልድባ - ይገዙ ብሥራት ጎፈር", "Kiros",
                ),
            ),
            (
                ("ጠ", "ጢ"), ("ጠ", "ጡ"), ("ሰ", "ስ"), ("ጨ", "ጩ"), ("ጨ", "ጪ"), ("ጀ", "ጅ"), ("ሐ", "ሑ"), ("ጸ", "ጽ"), ("ሸ", "ሹ"),
                ("ዐ", "ዑ"), ("ፀ", "ፁ"), ("ሀ", "ሁ"), ("ከ", "ክ"), ("ከ", "ኩ"), ("ደ", "ድ"), ("በ", "ቡ"), ("ወ", "ው"), ("ው", "ዉ"),
                ("የ", "ዮ"), ("ዕ", "ፅ"), ("ዐ", "ፀ"), ("ሂ", "ሃ"), ("ሚ", "ማ"), ("ዊ", "ዋ"), ("ዲ", "ዳ"), ("ኋ", "ኃ"), ("ሏ", "ላ"),
                ("ቁ", "ቀ"), ("ቦ", "ሶ"), ("፡", ":"),
            ),
            blocks=((0x1200, 0x137F),),
        ),
    ),
    corpus=("wiki:am", "wiki:ti"),
    symbols="፩፪፫፬፭፮፯፰፱፲፳፴፵፶፷፸፹፺፻፼፡፣፤፥፦«»",
    sentence_end="።፧",
    normalize=_normalize,
    currency="$€",
    dial="+251",
    tld="et",
    apt_fonts=("fonts-sil-abyssinica", "fonts-noto-core", "fonts-noto-extra"),
    google_fonts=("ethiopic",),
    family_weights={
        "ዋልድባ - ይገዙ ብሥራት ጎፈር": 0.3, "Kiros": 0.3, "Abba Garima": 0.3, "Noto Sans Ethiopic": 2, "Noto Serif Ethiopic": 2,
        "Abyssinica SIL": 2, "Ethiopic Dire Dawa": 2, "Geʾez Handwriting": 2, "Geez_Gofa_mono_C": 0.3, "HH Lemd Mono": 0.5,
        "Hibur Mono": 0.5, "Tera": 0.5,
    },
)
