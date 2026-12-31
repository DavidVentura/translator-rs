"""Punjabi (Gurmukhi), Odia and Sinhala in one recognizer.

The lookalikes are the letters that overlap most when drawn, measured from the fonts.
"""

from script import Fonts, Member, Script


def _digits(zero: int) -> str:
    return "".join(chr(zero + i) for i in range(10))


SCRIPT = Script(
    name="indic2",
    members=(
        Member(
            "punjabi",
            Fonts(
                print=("Noto Sans Gurmukhi", "Google Sans", "Mukta Mahee", "Anek Gurmukhi", "Lohit Gurmukhi"),
                book=("Noto Serif Gurmukhi", "Tiro Gurmukhi", "Saab"),
                sign=("Braah One", "Langar", "Baloo Paaji 2"),
                other=("BhuTuka Expanded One",),
            ),
            (
                ("ਸ", "ਮ"), ("ਪ", "ਧ"), ("ਥ", "ਧ"), ("ਖ", "ਥ"), ("ਖ", "ਪ"), ("ਠ", "ਨ"), ("ਰ", "ਹ"), 
                ("ਉ", "ਓ"), ("ਚ", "ਦ"), ("ਥ", "ਬ"), ("ਉ", "ਊ"), ("ਸ਼", "ਸ"), ("ਜ਼", "ਜ"), ("ਫ਼", "ਫ"),
            ),
            blocks=((0x0A00, 0x0A7F),),
        ),
        Member(
            "odia",
            Fonts(
                print=("Noto Sans Oriya", "Google Sans", "Anek Odia", "Lohit Odia"),
                book=("Noto Serif Oriya", "ori1Uni"),
                sign=("Alkatra", "Baloo Bhaina 2"),
            ),
            (
                ("ଡ", "ତ"), ("ପ", "ଫ"), ("ପ", "ଷ"), ("ପ", "ଯ"), ("ଉ", "ଊ"), ("ଋ", "ର"), ("ଖ", "ଗ"), ("ଗ", "ର"),
                ("ଦ", "ବ"), ("ଢ", "ତ"), ("କ", "ଳ"), ("କ", "ଜ"), ("ଡ", "ଡ଼"), ("ଢ", "ଢ଼"),
            ),
            blocks=((0x0B00, 0x0B7F),),
        ),
        # LKLUG draws the vowel signs over the letters.
        Member(
            "sinhala",
            Fonts(
                print=("Noto Sans Sinhala", "Google Sans", "Yaldevi"),
                book=(
                    "Noto Serif Sinhala", "Abhaya Libre", "Abhaya Libre Medium", "Abhaya Libre SemiBold", "Maname",
                ),
                sign=("Gemunu Libre", "Stick No Bills", "Abhaya Libre ExtraBold"),
            ),
            (
                ("භ", "හ"), ("ඝ", "ස"), ("ච", "ව"), ("එ", "ඵ"), ("ග", "ශ"), ("ප", "ෂ"), ("ඡ", "ජ"), ("ඛ", "බ"),
                ("ට", "ව"), ("ඩ", "ධ"), ("ත", "න"), ("ථ", "එ"), ("ය", "ස"), ("ඇ", "ඈ"), ("අ", "ආ"),
            ),
            blocks=((0x0D80, 0x0DFF),),
        ),
    ),
    corpus=("wiki:pa", "wiki:or", "wiki:si"),
    symbols=_digits(0x0A66) + _digits(0x0B66),
    sentence_end="।॥",
    joins_after="\u0dca",  # the Sinhala al-lakuna: ශ්‍රී with a ZWJ, ශ්රී without
    currency="₹",
    dial="+91",
    tld="in",
    apt_fonts=("fonts-guru", "fonts-orya", "fonts-noto-core", "fonts-noto-extra"),
    google_fonts=("gurmukhi", "oriya", "sinhala"),
    reorder=True,
)
