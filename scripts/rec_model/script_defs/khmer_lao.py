"""Khmer and Lao in one recognizer. Neither puts spaces between words.

The lookalikes are the letters that overlap most when drawn, measured from the fonts.
"""

import re

from script import Fonts, Member, Script

_KHMER = re.compile("([\u1780-\u17b3])((?:\u17d2[\u1780-\u17b3]|[\u17b6-\u17d1\u17d3\u17dd])*)")
_KHMER_MARK = re.compile("\u17d2[\u1780-\u17b3]|[\u17b6-\u17d1\u17d3\u17dd]")
_STRAY_KHMER = re.compile("[\u17b4-\u17d3\u17dd]")
_COENG_TA, _COENG_DA, _COENG_RO = "\u17d2\u178f", "\u17d2\u178a", "\u17d2\u179a"
_KHMER_VOWELS = frozenset(map(chr, range(0x17B6, 0x17C6)))

_LAO_RUN = re.compile("[\u0eb1\u0eb4-\u0eb9\u0ebb\u0ebc\u0ec8-\u0ece]+")
_LAO_STRAY = re.compile("(?<![\u0e81-\u0eae\u0edc-\u0edf\u0eb1\u0eb4-\u0eb9\u0ebb\u0ebc\u0ec8-\u0ece])[\u0eb1\u0eb4-\u0eb9\u0ebb\u0ebc\u0ec8-\u0ece]")
_LAO_TONES = frozenset("\u0ec8\u0ec9\u0eca\u0ecb")


def _khmer_rank(mark: str) -> int:
    if mark == "\u17cc":
        return 0
    if mark[0] == "\u17d2":
        return 2 if mark == _COENG_RO else 1
    if mark in "\u17c9\u17ca":
        return 3
    return 4 if mark in _KHMER_VOWELS else 5


def _khmer(match: re.Match) -> str:
    """One Khmer syllable in the order of Unicode technical note 61. An impossible one
    becomes a lone subscript sign, which marks the line as bad."""
    base = match[1]
    marks = sorted(_KHMER_MARK.findall(match[2]), key=_khmer_rank)
    # Subscript Ta and Da are drawn the same. After a letter Nno it is nearly always Da.
    marks = [(_COENG_DA if base == "\u178e" and i == 0 else _COENG_TA) if m in (_COENG_TA, _COENG_DA) else m for i, m in enumerate(marks)]
    text = "".join(marks).replace("\u17c1\u17b6", "\u17c4").replace("\u17c1\u17b8", "\u17be")
    text = text.replace("\u17b6\u17c1", "\u17c4").replace("\u17b8\u17c1", "\u17be")
    marks = _KHMER_MARK.findall(text)
    impossible = len(set(marks)) < len(marks) or sum(m in _KHMER_VOWELS for m in marks) > 1
    return "\u17d2" if impossible else base + text


def _lao_run(match: re.Match) -> str:
    run = match[0]
    if len(set(run)) < len(run) or sum(c in _LAO_TONES for c in run) > 1:
        return "\u0ece" * 2
    return "".join(sorted(run, key=lambda c: 0 if c == "\u0ebc" else 2 if c in _LAO_TONES or c == "\u0ecc" else 1))


def _normalize(line: str) -> str:
    line = re.sub("[\u17b4\u17b5]", "", line).replace("\u17a3", "\u17a2").replace("\u17a4", "\u17a2\u17b6")
    line = re.sub("[\u200b\u200c\u200d\u2060\u00ad]", "", line)
    rest = _KHMER.sub("", line)
    line = _KHMER.sub(_khmer, line)
    if _STRAY_KHMER.search(rest) or re.search("\u17d2(?![\u1780-\u17b3])", line):
        return ""
    line = line.replace("\u0ec0\u0ec0", "\u0ec1")
    line = re.sub("\u0eb3([\u0ec8-\u0ecb])", "\\1\u0eb3", line)
    line = _LAO_RUN.sub(_lao_run, line)
    line = re.sub("\u0ecd([\u0ec8-\u0ecb]?)\u0eb2", "\\1\u0eb3", line)
    return "" if "\u0ece\u0ece" in line or _LAO_STRAY.search(line) else line


SCRIPT = Script(
    name="khmer_lao",
    members=(
        Member(
            "khmer",
            Fonts(
                print=(
                    "Noto Sans Khmer", "Google Sans", "Kantumruy Pro", "Khmer Digital", "Battambang", "Siemreap", "Khmer", "Nokora", "Koh Santepheap",
                    "Khmer OS", "Khmer OS System", "Khmer OS Battambang", "Khmer OS Siemreap", "Content", "Khla", "Kantumruy Regular",
                    "Sithi Manuss", "Timbre Kampuchea", "Kh Boeung", "Khmer S4", "Khmer Mondulkiri",
                ),
                book=(
                    "Noto Serif Khmer", "Busra", "Khmer Busra", "Hanuman", "Suwannaphum", "Open Khmer School", "Khmer S1", "Khmer S2", "Khmer S3",
                    "Khmer OS Wat Phnom", "Khmer OS Kien Svay", "Khmer OS Content", "Content S1", "Preahvihear",
                ),
                sign=(
                    "Moul", "Moulpali", "Khmer OS Muol", "Khmer OS Muol Light", "Khmer OS Muol Pali", "Khmer Ratanakiri", "Khmer M1", "Khmer M2",
                    "Khmer Oureang", "Khmer OS Niroth", "Khmer OS Bokor", "Bokor", "Koulen", "Kh Kangrey", "Kh Chrung Thom", "Angkor", "Bayon",
                    "Chenla", "Dangrek", "Kdam Thmor Pro", "Odor Mean Chey", "Taprom", "Konkhmer Sleokchher", "Tlok", "Bobble Pro",
                    "NorkorReach Papreay", "ASvadek Lazy", "ASvadek Brushline", "ASvadek Hongkbach", "Asvadek Home", "Khmer Myanmar", "Sila",
                    "Phsar", "Tuk Tuk", "Preah Neak",
                ),
                other=(
                    "Metal", "Khmer OS Metal Chrieng", "Fasthand", "Khmer OS Fasthand", "Freehand", "Khmer OS Freehand", "Komnot Haet Dia",
                    "Khmer Rayuth", "Khmer Savuth Pen V2", "ASvadek FastHand", "ASvadek FreeHand", "ASvadek Writehand", "ASvadek Cello",
                    "NorkorReach Romchang", "Khmer P Doun-teav", "Kouang Si Waterfall", "Apsara", "Dek Noi", "Chotmai", "Khmer-Pen Teu",
                ),
            ),
            (
                ("ឡ", "ទ្ប"), ("ដ", "ត"), ("ដ", "ជ"), ("ត", "ឌ"), ("ប", "ហ"), ("ប", "យ"), ("ឃ", "យ"), ("ឆ", "ញ"), ("ញ", "ព"), ("ខ", "គ"),
                ("គ", "ឧ"), ("៣", "៤"), ("៤", "៥"), ("០", "o"), ("៊", "៉"), ("់", "៍"), ("ិ", "ី"), ("ឹ", "ឺ"), ("ុ", "ូ"), ("ី", "ឹ"),
                ("ន", "ណ"), ("ផ", "ដ"),
            ),
            blocks=((0x1780, 0x17FF),),
        ),
        Member(
            "lao",
            Fonts(
                print=(
                    "Noto Sans Lao", "Google Sans", "Noto Sans Lao Looped", "Phetsarath", "Phetsarath OT", "SaysetthaMai", "Dhyana", "BoonBaan",
                    "Google Sans Lao Loopless", "Lao Unicode", "Lao Pakse", "Lao Pakse Light",
                ),
                book=(
                    "Noto Serif Lao", "Noto Looped Lao", "Saysettha", "SengBuhan", "SengPathom", "Phetsarath Serif", "Saysettha Unicode",
                    "Alice0 Unicode", "Alice1 Unicode", "Alice4 Unicode", "Alice5 Unicode", "VangVieng Unicode", "XiengThong Unicode",
                ),
                sign=(
                    "Lao Champa", "Lao Champasak", "Lao Chompi", "Lao Muang Khong", "Lao Muang Don", "Lao Simaha", "Lao Souvanh", "Lao Vang Vieng",
                    "Lao Kamala", "Lao Xat", "Lao Xat Vong", "Lao Deen Phao", "Lao Deen Phao Light", "Lao D Light", "Lao Lanxang", "Lao Outline",
                    "Lao Syha", "Lao Vijaya", "Alice3 Unicode", "Kamphaeng", "Sila", "Phsar", "Tuk Tuk", "Preah Neak", "Banteay", "Krathong",
                ),
                other=(
                    "Kouang Si Waterfall", "Lao Savannakhet", "Blue Market Brush", "Forest Weathered", "Paksong", "Thammasat", "Village Notice",
                    "Cerulean Ornament", "Apsara", "Dek Noi", "Chotmai",
                ),
            ),
            (
                ("ຣ", "ຮ"), ("ລ", "ຣ"), ("ບ", "ປ"), ("ຜ", "ຝ"), ("ພ", "ຟ"), ("ດ", "ຄ"), ("ດ", "ຕ"), ("ຄ", "ຕ"), ("ຂ", "ຊ"), ("ຍ", "ຢ"),
                ("ນ", "ມ"), ("ທ", "ຫ"), ("ວ", "ອ"), ("ິ", "ີ"), ("ຶ", "ື"), ("ີ", "ື"), ("ັ", "ົ"), ("່", "້"), ("ໄ", "ໃ"), ("ຸ", "ູ"), ("ຈ", "ງ"),
            ),
            blocks=((0x0E80, 0x0EFF),),
        ),
    ),
    corpus=("wiki:km", "wiki:lo"),
    symbols="".join(chr(0x17E0 + i) for i in range(10)) + "".join(chr(0x0ED0 + i) for i in range(10)) + "ៗៈ៖ៀໆຯ«»",
    sentence_end="។៕",
    syllable=(
        "[\u1780-\u17b3](?:\u17d2[\u1780-\u17b3]|[\u17b6-\u17d1\u17d3\u17dd])*ៗ?|[\u17e0-\u17e9]+|[\u0ed0-\u0ed9]+"
        "|[\u0ec0-\u0ec4]?[\u0e81-\u0eae\u0edc-\u0edf][\u0eb1\u0eb4-\u0eb9\u0ebb\u0ebc\u0ec8-\u0ecd]*[\u0eb0\u0eb2\u0eb3\u0ebd]*ໆ?"
    ),
    normalize=_normalize,
    stretch=1.5,
    currency="៛₭",
    dial="+855",
    tld="kh",
    apt_fonts=("fonts-khmeros", "fonts-sil-mondulkiri", "fonts-lao", "fonts-noto-core", "fonts-noto-extra"),
    google_fonts=("khmer", "lao"),
    reorder=True,
    family_weights={
        "Noto Sans Khmer": 2, "Noto Serif Khmer": 2, "Khmer OS Muol": 2, "Moul": 2, "Khmer Digital": 2, "Khmer OS Battambang": 2,
        "Khmer OS Siemreap": 2, "Sila": 0.5, "Phsar": 0.5, "Tuk Tuk": 0.5, "Preah Neak": 0.5, "Khmer-Pen Teu": 0.3, "Bobble Pro": 0.5,
        "Kamphaeng": 0.3, "Banteay": 0.3, "Krathong": 0.3, "Noto Sans Lao": 2, "Noto Serif Lao": 2, "Phetsarath OT": 3, "Saysettha": 2,
        "Kouang Si Waterfall": 2, "Lao Savannakhet": 2,
    },
)
