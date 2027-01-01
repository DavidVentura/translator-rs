"""Vietnamese. Latin letters, with up to two marks on a vowel: one that makes it another
vowel and one for the tone. The marks are what the stock Latin recognizers have no output for.

Google Fonts has hundreds of families with these letters, so this is a pick of each style.
"""

import unicodedata as ud

from script import Caps, Fonts, Member, Script

_VOWELS = "aăâeêioôơuưy"
_TONES = ("", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323")
_SMALL = "".join(ch for v in _VOWELS for t in _TONES if not (ch := ud.normalize("NFC", v + t)).isascii()) + "đ"

_FONTS = Fonts(
    print=(
        "Roboto", "Google Sans", "Inter", "Open Sans", "Montserrat", "Arimo", "Roboto Condensed", "Noto Sans", "Nunito", "Nunito Sans",
        "Manrope", "Plus Jakarta Sans", "Raleway", "Work Sans", "IBM Plex Sans", "Barlow", "Mulish", "Source Sans 3", "Saira", "Quicksand",
        "Be Vietnam Pro", "Lexend", "Fira Sans", "Public Sans", "Josefin Sans", "Cabin", "Exo 2", "Dosis", "Asap", "Overpass", "Maven Pro",
        "Varela Round", "Encode Sans", "Sarabun", "Signika", "Carlito", "Jura", "Roboto Mono", "JetBrains Mono", "Cousine", "Inconsolata",
    ),
    book=(
        "Tinos", "Noto Serif", "Merriweather", "Lora", "Playfair Display", "EB Garamond", "Source Serif 4", "Bitter", "Crimson Pro",
        "Cormorant Garamond", "Roboto Slab", "Spectral", "IBM Plex Serif", "Vollkorn", "Literata", "Alegreya", "Prata", "Old Standard TT",
        "STIX Two Text", "Aleo", "Rokkitt", "Libre Bodoni", "Gelasio", "Noticia Text", "Gentium Plus", "Charis SIL", "Andada Pro", "Judson",
    ),
    sign=(
        "Oswald", "Anton", "Barlow Condensed", "Archivo Narrow", "Fjalla One", "League Gothic", "Francois One", "Saira ExtraCondensed",
        "Encode Sans Condensed", "Fira Sans Extra Condensed", "Yanone Kaffeesatz", "Alfa Slab One", "Black Ops One", "Bungee", "Lobster",
        "Baloo 2", "Comfortaa", "Dela Gothic One", "Bangers", "Rowdies", "Yeseva One", "Goldman", "Unica One", "Playball", "Big Shoulders",
        "Lemonada", "Calistoga", "MuseoModerno", "Tektur", "Paytone One", "Lalezar", "Bevan", "Sigmar One", "Phudu", "Vina Sans",
        "Freeman", "Coiny", "Alumni Sans", "Philosopher", "Chonburi", "Red Rose", "Kanit", "Prompt",
    ),
    other=(
        "Dancing Script", "Pacifico", "Great Vibes", "Amatic SC", "Patrick Hand", "Itim", "Alex Brush", "Merienda", "Bad Script", "Sriracha",
        "Mali", "Pangolin", "Playpen Sans", "Charm", "Mansalva", "Sedgwick Ave", "Handjet", "VT323", "Grandstander", "Shantell Sans",
    ),
)

_LOOKALIKES = (
    # The tone alone.
    ("ả", "á"), ("ả", "à"), ("ã", "à"), ("ạ", "a"), ("ẻ", "é"), ("ẽ", "è"), ("ẹ", "e"), ("ỉ", "í"), ("ĩ", "ì"), ("ị", "i"), ("ỏ", "ó"),
    ("õ", "ò"), ("ọ", "o"), ("ủ", "ú"), ("ũ", "ù"), ("ụ", "u"), ("ỷ", "ý"), ("ỹ", "ỳ"), ("ỵ", "y"),
    # The tone over another mark.
    ("ấ", "ầ"), ("ẩ", "ấ"), ("ẫ", "ầ"), ("ậ", "â"), ("ắ", "ằ"), ("ẳ", "ắ"), ("ẵ", "ằ"), ("ặ", "ă"), ("ế", "ề"), ("ể", "ế"), ("ễ", "ề"),
    ("ệ", "ê"), ("ố", "ồ"), ("ổ", "ố"), ("ỗ", "ồ"), ("ộ", "ô"), ("ớ", "ờ"), ("ở", "ớ"), ("ỡ", "ờ"), ("ợ", "ơ"), ("ứ", "ừ"), ("ử", "ứ"),
    ("ữ", "ừ"), ("ự", "ư"),
    # The vowel.
    ("ă", "â"), ("ơ", "ô"), ("ơ", "o"), ("ư", "u"), ("đ", "d"), ("Đ", "D"), ("ắ", "ấ"), ("ặ", "ậ"), ("ợ", "ộ"), ("ớ", "ố"),
)

SCRIPT = Script(
    name="vietnamese",
    # The rest of Latin-1 is for foreign names, which the corpus keeps if it has enough.
    members=(Member("vietnamese", _FONTS, _LOOKALIKES, blocks=((0x1EA0, 0x1EF9), (0x00C0, 0x00D6), (0x00D8, 0x00F6), (0x00F8, 0x00FF), (0x0102, 0x0103), (0x0110, 0x0111), (0x0128, 0x0129), (0x0168, 0x0169), (0x01A0, 0x01A1), (0x01AF, 0x01B0))),),
    corpus=("wiki:vi",),
    letters=_SMALL + _SMALL.upper(),
    latin_alphabet=True,
    currency="₫$€",
    dial="+84",
    tld="vn",
    apt_fonts=("fonts-noto-core",),
    google_fonts=("vietnamese",),
    latin_frac=0.15,
    # Signs are mostly capitals, whose marks are squeezed above the line.
    caps=Caps(line=0.3, word=0.08, target=3000),
    tracked_frac=0.1,
    family_weights={"Roboto": 3, "Arimo": 4, "Tinos": 4, "Noto Sans": 2, "Be Vietnam Pro": 2, "Oswald": 2, "Anton": 2, "Roboto Condensed": 2},
)
