"""Bengali, Gujarati, Kannada and Malayalam in one recognizer.

Weak spots seen on real photos (Kannada 0.2% CER, Bengali 1.1%, Malayalam 3.9%):
- stylized shop-sign titles garble while plain text on the same sign reads perfectly;
  that needs heavy and display faces, not stroke dilation
- Gujarati drops the rakar (ત્ર -> તર), and similar vowel signs get swapped
- old letterpress Gujarati is out of scope (20% CER)
"""

from script import Fonts, Member, Script


def _digits(zero: int) -> str:
    return "".join(chr(zero + i) for i in range(10))


SCRIPT = Script(
    name="indic",
    members=(
        Member(
            "bengali",
            Fonts(
                print=("Noto Sans Bengali", "Google Sans", "Hind Siliguri", "Anek Bangla", "Mina", "Lohit Bengali"),
                book=("Noto Serif Bengali", "Tiro Bangla", "Akaash", "Mukti", "Likhan", "Jamrul"),
                sign=("Galada", "Alkatra", "Baloo Da 2", "Atma"),
                other=("Ani", "Mitra"),
            ),
            (("ব", "র"), ("ন", "ল"), ("ষ", "য"), ("ঘ", "য")),
            blocks=((0x0980, 0x09FF),),
        ),
        Member(
            "gujarati",
            Fonts(
                print=("Noto Sans Gujarati", "Google Sans", "Mukta Vaani", "Hind Vadodara", "Anek Gujarati", "Lohit Gujarati", "aakar"),
                book=("Noto Serif Gujarati", "Rasa", "Samyak Gujarati", "Rekha"),
                sign=("Shrikhand", "Mogra", "Baloo Bhai 2", "padmaa", "padmaa-Bold.1.1"),
                other=("Farsan",),
            ),
            (("ત્ર", "તર"), ("ર", "૨"), ("ધ", "ઘ"), ("પ", "ષ")),
            blocks=((0x0A80, 0x0AFF),),
        ),
        Member(
            "kannada",
            Fonts(
                print=("Noto Sans Kannada", "Google Sans", "Anek Kannada", "Hind Mysuru", "Lohit Kannada", "Gubbi"),
                book=("Noto Serif Kannada", "Tiro Kannada", "Benne", "Navilu"),
                sign=("Baloo Tamma 2", "Akaya Kanadaka", "Padyakke Expanded One"),
                other=("Hubballi",),
            ),
            (("ಪ", "ಷ"), ("ಬ", "ಭ"), ("ದ", "ಧ"), ("ಪ", "ವ")),
            blocks=((0x0C80, 0x0CFF),),
        ),
        Member(
            "malayalam",
            Fonts(
                print=(
                    "Noto Sans Malayalam", "Google Sans", "Anek Malayalam", "Manjari", "Gayathri", "Lohit Malayalam",
                    "RaghuMalayalamSans",
                ),
                book=("Noto Serif Malayalam", "Rachana", "Meera", "AnjaliOldLipi", "Suruma", "Samyak Malayalam"),
                sign=("Keraleeyam", "Dyuthi", "Uroob", "Baloo Chettan 2"),
                other=("Chilanka", "Karumbi", "Arima"),
            ),
            (("ഗ", "ശ"), ("ഖ", "വ"), ("ത", "ന"), ("ഡ", "ധ")),
            blocks=((0x0D00, 0x0D7F),),
        ),
    ),
    corpus=(
        "leipzig:ben_wikipedia_2021_100K", "leipzig:ben_newscrawl_2017_100K",
        "leipzig:guj_wikipedia_2021_100K", "leipzig:kan_wikipedia_2021_100K",
        "leipzig:mal_wikipedia_2021_100K",
    ),
    symbols="".join(_digits(zero) for zero in (0x09E6, 0x0AE6, 0x0CE6, 0x0D66)),
    sentence_end="।॥",
    currency="₹৳૱",
    dial="+91",
    tld="in",
    apt_fonts=("fonts-indic", "fonts-samyak", "fonts-noto-core", "fonts-noto-extra", "fonts-smc"),
    google_fonts=("bengali", "gujarati", "kannada", "malayalam"),
    reorder=True,
)
