"""Text-line strips for the script classifier, with a class for every 8 pixels of width.

  python gen.py --work ~/script_id --index
  python gen.py --work ~/script_id --out shard0.npz --n 5000 --seed 0

Lines are drawn with rec_model's generator, so both models see the same fonts, colours,
blur and neighbours. The classes are the scripts in scripts.py, then SHARED for digits and
punctuation, then OTHER for scripts outside the list and for things that are not text.
"""

import argparse
import io
import os
import pickle
import random
import re
import sys
import unicodedata as ud
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rec_model"))
sys.path.insert(0, HERE)
import recgen  # noqa: E402
from recgen import STRIP_HEIGHT  # noqa: E402
from scripts import SCRIPTS  # noqa: E402
from synth_core import apply_warp, legible, warp_maps  # noqa: E402

NAMES = tuple(SCRIPTS)
CLASSES = (*NAMES, "shared", "other")
SHARED, OTHER = len(NAMES), len(NAMES) + 1
IGNORE = -1  # gaps between words
SLICE = 8
MAX_WIDTH = 640

_UNICODE = {
    "LATIN": "latin", "CYRILLIC": "cyrillic", "GREEK": "greek", "ARMENIAN": "armenian", "GEORGIAN": "georgian",
    "HEBREW": "hebrew", "ARABIC": "arabic", "DEVANAGARI": "devanagari", "BENGALI": "bengali", "GURMUKHI": "gurmukhi",
    "GUJARATI": "gujarati", "ORIYA": "odia", "TAMIL": "tamil", "TELUGU": "telugu", "KANNADA": "kannada",
    "MALAYALAM": "malayalam", "SINHALA": "sinhala", "THAI": "thai", "LAO": "lao", "KHMER": "khmer",
    "MYANMAR": "myanmar", "ETHIOPIC": "ethiopic", "CJK": "cjk", "HIRAGANA": "cjk", "KATAKANA": "cjk",
    "KATAKANA-HIRAGANA": "cjk", "HANGUL": "hangul",
}
# A line with any of these is Vietnamese. Without one it is Latin, whatever its language: short
# Vietnamese words look like any others.
VIETNAMESE = re.compile("[\u1ea0-\u1ef9\u01a0\u01a1\u01af\u01b0\u0128\u0129\u0168\u0169]")
ALPHABET = {"vietnamese": "latin"}
# Scripts met on the same signs.
TOGETHER = (
    ("gurmukhi", "devanagari"), ("sinhala", "tamil"), ("armenian", "cyrillic"), ("georgian", "cyrillic"),
    ("odia", "devanagari"), ("hebrew", "arabic"), ("devanagari", "arabic"), ("bengali", "devanagari"),
    ("kannada", "devanagari"), ("telugu", "devanagari"), ("cjk", "hangul"), ("thai", "cjk"), ("lao", "thai"),
    ("malayalam", "devanagari"), ("gujarati", "devanagari"), ("khmer", "cjk"), ("myanmar", "cjk"), ("greek", "cyrillic"),
    ("vietnamese", "latin"), ("vietnamese", "cjk"),
)
# Latin, Greek and Cyrillic share capitals, so a word of those goes to the likelier script.
OFTEN = {"latin": 4, "cyrillic": 3, "greek": 2, "vietnamese": 2}
# Urdu signs are set in Nastaliq, a style only these few faces have.
FAMILY_SHARE = {"Noto Nastaliq Urdu": 8, "Gulzar": 6}
SLANT_FRAC = 0.2
HOLLOW_FRAC = 0.04
CASED = {"latin", "cyrillic", "greek", "armenian", "vietnamese"}
# No face has both the Chinese and the Japanese characters. draw_font checks each text.
NEEDED = {"cjk": 0.5, "hangul": 0.9}
UNSPACED = {"thai", "lao", "khmer", "myanmar", "cjk"}
# Unicode blocks of scripts outside the list, met rarely but not to be forced into one of ours.
# Cherokee is left out: its letters are Latin capitals to the eye.
OUTSIDE = ((0x0F40, 0x0F6C), (0x0780, 0x07A5), (0x0710, 0x072F), (0x2D30, 0x2D67),
           (0x07CA, 0x07E7), (0xA984, 0xA9B2), (0x1820, 0x1842), (0x1C5A, 0x1C77), (0x1B05, 0x1B33), (0xABC0, 0xABE2))
NOT_TYPE = re.compile(r"barcode|redacted|blank|flow (block|circular|rounded)|symbol|emoji|icon|music|math|kapakana|signwriting|playwrite.*guides", re.I)


@lru_cache(maxsize=None)
def script_of(ch: str) -> str | None:
    """The script a character belongs to, None when scripts share it."""
    if ud.category(ch)[0] not in "LM":
        # Native digits identify a script as well as its letters do.
        if ud.category(ch) != "Nd" or ch.isascii():
            return None
    return _UNICODE.get(ud.name(ch, "").split(" ")[0])


@dataclass(frozen=True)
class Source:
    lines: list[str]
    families: list[list[str]]  # font files, grouped by family


def _letters(lines: list[str], name: str) -> str:
    """The letters that make up nearly all of the text."""
    counts = Counter(c for line in lines[:20000] for c in line if script_of(c) == ALPHABET.get(name, name))
    total, seen, out = sum(counts.values()), 0, []
    for ch, n in counts.most_common():
        out.append(ch)
        seen += n
        if seen > total * (0.8 if name in ("cjk", "hangul") else 0.995):
            break
    return "".join(out)


def load(work: str) -> tuple[dict[str, Source], list[tuple[str, str]]]:
    with open(os.path.join(work, "index.pkl"), "rb") as f:
        return pickle.load(f)


def build_index(work: str) -> tuple[dict[str, Source], list[tuple[str, str]]]:
    """Which lines and fonts each script has. Slow, so it is saved for `load`."""
    files = []
    for root in ("fonts", "x", "more"):
        for folder, _, names in os.walk(os.path.join(work, root)):
            files += [os.path.join(folder, n) for n in names if n.lower().endswith((".ttf", ".otf"))]
    family = {}
    for path in sorted(files):
        try:
            face = recgen._ft_face(path)
        except Exception:
            continue
        name = (face.family_name or b"?").decode("utf-8", "replace")
        if not NOT_TYPE.search(name + os.path.basename(path)) and "italic" not in os.path.basename(path).lower():
            family[path] = re.sub(r"\s+(UI|Condensed|SemiCondensed|ExtraCondensed|Black|Light|Thin|Medium|SemiBold|ExtraBold|ExtraLight)\b", "", name)
    sources = {}
    for name, (wikis, _) in SCRIPTS.items():
        lines = []
        for wiki in wikis:
            with open(os.path.join(work, "text", f"{wiki}.txt"), encoding="utf-8") as f:
                lines += f.read().split("\n")
        lines = [x for x in lines if sum(script_of(c) == ALPHABET.get(name, name) for c in x) > len(x) * 0.5]
        letters = _letters(lines, name)
        groups: dict[str, list[str]] = {}
        for path, fam in family.items():
            if len(recgen._covered(path, letters)) >= len(letters) * NEEDED.get(name, 0.97):
                groups.setdefault(fam, []).append(path)
        if not lines or not groups:
            raise SystemExit(f"{name}: {len(lines)} lines, {len(groups)} font families")
        sources[name] = Source(lines, [groups[k] for k in sorted(groups) for _ in range(FAMILY_SHARE.get(k, 1))])
    outside = []
    for lo, hi in OUTSIDE:
        letters = "".join(map(chr, range(lo, hi + 1)))
        outside += [(letters, p) for p in family if len(recgen._covered(p, letters)) >= len(letters) * 0.9][:6]
    return sources, outside


Run = tuple[str, str]  # text, font file


def draw_font(text: str, source: Source, rng: random.Random) -> str | None:
    need = {ord(c) for c in text if c != " "}
    for _ in range(12):
        path = rng.choice(rng.choice(source.families))
        if need <= recgen._covered(path, "".join(sorted(set(text)))):
            return path
    return None


def words_of(name: str, source: Source, rng: random.Random, budget: int) -> str:
    """Text of one script only, from a random place in a random line."""
    for _ in range(40):
        line = rng.choice(source.lines)
        if name in UNSPACED:
            text = "".join(c for c in line if script_of(c) == name or c == " ").strip()
            if len(text) < 2:
                continue
            at = rng.randrange(max(1, len(text) - 1))
            while at < len(text) and (ud.category(text[at])[0] == "M" or text[at] == " "):
                at += 1
            text = text[at:at + budget].strip()
        else:
            words = [w for w in (re.sub(r"^\W+|\W+$", "", w) for w in line.split()) if w and all(script_of(c) == ALPHABET.get(name, name) for c in w)]
            if not words:
                continue
            at, text = rng.randrange(len(words)), ""
            for word in words[at:]:
                if text and len(text) + len(word) + 1 > budget:
                    break
                text = f"{text} {word}".strip()
            text = text[:budget + 8].strip()
        if text:
            if name in CASED and (r := rng.random()) < 0.4:
                text = text.upper() if r < 0.3 else text.title()
            return text
    raise ValueError(f"{name}: no words")


def shared_text(rng: random.Random) -> str:
    n = rng.randint
    return rng.choice((
        lambda: str(n(1, 9999)), lambda: f"{n(1, 31):02d}.{n(1, 12):02d}.{n(1990, 2030)}", lambda: f"{n(0, 23):02d}:{n(0, 59):02d}",
        lambda: f"+{n(10**9, 10**11)}", lambda: f"{n(1, 100)}%", lambda: f"({n(1, 99)})", lambda: f"{n(1, 99)}/{n(1, 99)}",
        lambda: f"{rng.choice('$€£')}{n(1, 999)}", lambda: rng.choice("-–|&:!?"),
    ))()


def make_runs(sources: dict[str, Source], rng: random.Random, name: str) -> list[Run] | None:
    source, r = sources[name], rng.random()
    budget = rng.randint(1, 5) if r < 0.12 else rng.randint(4, 40)
    parts = [(name, words_of(name, source, rng, budget))]
    r = rng.random()
    if r < 0.14 and name != "latin":
        parts.append(("latin", words_of("latin", sources["latin"], rng, rng.randint(2, 14))))
    elif r < 0.20:
        others = [b if a == name else a for a, b in TOGETHER if name in (a, b)]
        if others:
            other = rng.choice(others)
            parts.append((other, words_of(other, sources[other], rng, rng.randint(2, 14))))
    if rng.random() < 0.2:
        parts.append((name, shared_text(rng)))
    rng.shuffle(parts)
    runs: list[Run] = []
    main = draw_font(parts[0][1], sources[parts[0][0]], rng)
    for i, (owner, text) in enumerate(parts):
        text = f" {text}" if i else text
        # A renderer stays in one face while it can.
        same = main and {ord(c) for c in text} <= recgen._covered(main, "".join(sorted(set(text))))
        font = main if same else draw_font(text, sources[owner], rng) or draw_font(text, sources["latin"], rng)
        if font is None:
            return None
        runs.append((text, font))
    return runs


def slice_classes(marks: list[tuple[int, int, str]], offset: int, width: int, scale: float, source_columns: np.ndarray) -> np.ndarray:
    """The class of every SLICE columns of the finished strip."""
    columns = np.full(width, IGNORE, np.int16)
    vietnamese = any(VIETNAMESE.match(ch) for _, _, ch in marks)
    for a, b, ch in marks:
        name = script_of(ch)
        if name == "latin" and vietnamese:
            name = "vietnamese"
        columns[offset + a:offset + b] = NAMES.index(name) if name else SHARED if ch != " " else IGNORE
    columns = columns[np.clip(np.rint(source_columns), 0, width - 1).astype(int)]
    out_width = max(16, round(width * scale))
    columns = columns[np.minimum((np.arange(out_width) / scale).astype(int), width - 1)]
    out = []
    for at in range(0, out_width, SLICE):
        inked = columns[at:at + SLICE]
        inked = inked[inked != IGNORE]
        named = inked[inked != SHARED]
        pick = named if len(named) else inked
        out.append(np.bincount(pick).argmax() if len(pick) >= 2 else IGNORE)
    return np.array(out, np.int8)


@lru_cache(maxsize=1)
def _sliver_spec(faces: tuple[str, ...]) -> recgen.Spec:
    """What recgen needs to draw the edge of a cut-off line, which counts as not text."""
    words = ("OPEN", "Main Street", "information", "Restaurant", "sale today", "Exit")
    return recgen.Spec(name="slivers", fonts=faces, charset="".join(sorted(set("".join(words)))), reorder=True,
                       gen_text=lambda rng: rng.choice(words))


def slanted(cov: np.ndarray, lean: float) -> tuple[np.ndarray, int]:
    """`cov` leaning right by `lean` columns a row, and how far its middle row moved."""
    middle = cov.shape[0] / 2
    pad = int(np.ceil(abs(lean) * middle)) + 1
    out = np.zeros((cov.shape[0], cov.shape[1] + 2 * pad), np.float32)
    for y, row in enumerate(cov):
        at = pad + round((middle - y) * lean)
        out[y, at:at + len(row)] = row
    return out, pad


def sample(sources: dict[str, Source], outside: list, rng: random.Random) -> tuple[np.ndarray, np.ndarray] | None:
    if (r := rng.random()) < 0.03:
        strip = recgen._to_strip(recgen.make_negative(rng, _sliver_spec(tuple(f[0] for f in sources["latin"].families[:60]))).astype(np.float32) / 255.0, 1.0)[:, :MAX_WIDTH]
        return strip, np.full(-(-strip.shape[1] // SLICE), OTHER, np.int8)
    foreign = r < 0.06
    if foreign:
        letters, font = rng.choice(outside)
        have = [c for c in letters if ord(c) in recgen._covered(font, letters)]
        runs = [(" ".join("".join(rng.choices(have, k=rng.randint(2, 7))) for _ in range(rng.randint(1, 4))), font)]
    else:
        runs = make_runs(sources, rng, rng.choices(NAMES, [OFTEN.get(n, 1) for n in NAMES])[0])
    if not runs:
        return None
    native = rng.randint(24, 60)
    px = max(16, int(native * rng.uniform(0.55, 0.9)))
    drawn = recgen.shape_marked(runs, px, rng, True, rng.uniform(0.08, 0.4) if rng.random() < 0.04 else 0.0)
    if drawn is None or drawn[0].shape[1] < 8:
        return None
    cov, marks = drawn
    left = 0
    if rng.random() < HOLLOW_FRAC and px >= 28:
        cov = np.clip(cv2.dilate(cov, np.ones((3, 3), np.uint8)) - cov, 0, 1)
    if rng.random() < SLANT_FRAC:
        cov, left = slanted(cov, rng.uniform(0.1, 0.4) * rng.choice((1, 1, 1, 1, -1)))
    if rng.random() < recgen.ICON_FRAC:
        icon = recgen.add_icon(rng, np.zeros((cov.shape[0], 0), np.float32), px)
        first = rng.random() < 0.8
        cov = np.concatenate([icon, cov] if first else [cov, icon], axis=1)
        left += icon.shape[1] if first else 0
    if rng.random() < recgen.RULE_FRAC:
        cov = recgen.add_rule(rng, cov, px)
    if rng.random() < recgen.NEIGHBOUR_FRAC:
        other = recgen.shape_render(runs, px, rng, True)
        if other is not None:
            rows = np.where(other.max(axis=1) > 0.05)[0]
            depth = max(2, int(px * rng.uniform(0.05, 0.22)))
            below = rng.random() < 0.6
            edge = other[rows[0]:rows[0] + depth] if below else other[rows[-1] + 1 - depth:rows[-1] + 1]
            band = np.zeros((edge.shape[0], cov.shape[1]), np.float32)
            at = rng.randint(0, max(0, cov.shape[1] // 2))
            band[:, at:at + edge.shape[1]] = edge[:, :cov.shape[1] - at]
            cov = np.concatenate([cov, band] if below else [band, cov])
    height = max(native, cov.shape[0])
    strip = np.zeros((height, cov.shape[1] + rng.randint(2, max(3, native * 2 // 3))), np.float32)
    top, pad = (height - cov.shape[0]) // 2, rng.randint(1, max(2, strip.shape[1] - cov.shape[1] - 1))
    strip[top:top + cov.shape[0], pad:pad + cov.shape[1]] = cov
    columns = np.arange(strip.shape[1], dtype=np.float32)
    if rng.random() < 0.6:
        sx, sy = warp_maps(rng, *strip.shape)
        columns = np.asarray(sx, np.float32)[strip.shape[0] // 2]
        strip = apply_warp(strip, sx, sy)
    image = recgen.compose(rng, strip, height)
    if not legible(image, strip, height) or recgen.contrast(image, strip) < recgen.MIN_CONTRAST:
        return None
    out = recgen._to_strip(image, 1.0)
    classes = slice_classes(marks, left + pad, strip.shape[1], STRIP_HEIGHT / height, columns)
    if foreign:
        classes[classes != IGNORE] = OTHER
    if out.shape[1] > MAX_WIDTH:
        at = rng.randrange(0, (out.shape[1] - MAX_WIDTH) // SLICE + 1)
        out, classes = out[:, at * SLICE:at * SLICE + MAX_WIDTH], classes[at:at + MAX_WIDTH // SLICE]
    if not (classes >= 0).any():
        return None
    return out, classes


def generate(sources, outside, n: int, seed: int):
    rng, errors = random.Random(seed), Counter()
    made = 0
    while made < n:
        try:
            got = sample(sources, outside, rng)
        except Exception as error:  # one bad face must not end a long run
            errors[f"{type(error).__name__}: {error}"[:90]] += 1
            if sum(errors.values()) > max(50, n * 0.05):
                raise SystemExit(f"too many failures: {errors.most_common(5)}")
            continue
        if got:
            made += 1
            yield got
    if errors:
        print(f"seed {seed}: {sum(errors.values())} failed: {errors.most_common(3)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--index", action="store_true", help="list the text and fonts under --work, first")
    args = ap.parse_args()
    if args.index:
        sources, outside = build_index(args.work)
        with open(os.path.join(args.work, "index.pkl"), "wb") as f:
            pickle.dump((sources, outside), f)
        for name, s in sources.items():
            print(f"{name:11} lines {len(s.lines):6} families {len(s.families):4} files {sum(map(len, s.families)):5}")
        print("outside", len(outside))
        return
    sources, outside = load(args.work)
    blobs, classes = [], []
    for image, labels in generate(sources, outside, args.n, args.seed):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, "JPEG", quality=94)
        blobs.append(buffer.getvalue())
        classes.append(labels)
    np.savez(args.out, data=np.frombuffer(b"".join(blobs), np.uint8), sizes=np.array([len(b) for b in blobs]),
             classes=np.concatenate(classes), lengths=np.array([len(c) for c in classes]))


if __name__ == "__main__":
    Source.__module__ = "gen"
    sys.modules["gen"] = sys.modules["__main__"]
    main()
