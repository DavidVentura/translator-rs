"""What a recognizer script is, and the text generation every script shares.

A script is one `Script(...)` in script_defs/<name>.py: which characters it has, where its
corpus and fonts come from, and optional hooks for what data cannot express (visual order,
faces that draw a letter at the wrong codepoint). Everything else is here, so a fix reaches
every script at once.

Words are always taken from the script's own corpus. Text invented for a script teaches the
NRTR head a sequence prior that no real text follows: seeding Hebrew final forms mid-word
corrupted the samekh/final-mem boundary that way.
"""

import importlib
import os
import random
import re
import unicodedata as ud
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import freetype

import recgen

HERE = os.path.dirname(os.path.abspath(__file__))

LATIN = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
ZWJ = "\u200d"
PUNCT = " .,:;!?'\"()/-[]%+&@#"
COMMON = frozenset(LATIN + DIGITS + PUNCT)

# Currency marks written before the amount. The rest trail it.
CURRENCY_LEADS = frozenset("$£₹৳૱")
CLOSER = {"[": "]", "(": ")", '"': '"', "«": "»"}
OPENER = {c: o for o, c in CLOSER.items()}

# Typographic variants folded to ASCII in the corpus, except the ones a script keeps.
FOLD = {
    "“": '"', "”": '"', "„": '"', "″": '"', "‘": "'", "’": "'", "′": "'",
    "–": "-", "—": "-", "−": "-", "\u00a0": " ", "\u200e": "", "\u200f": "", "…": "...",
    # ZWNJ and ZWJ steer conjunct shaping but draw nothing, so no model can predict them.
    # The exception is `joins_after`.
    "\u200c": "", "\u200d": "",
    # Khmer and Lao text marks word ends with zero-width spaces.
    "\u200b": "", "\u2060": "", "\ufeff": "",
}

# Words remembered for each character. Text without spaces has no end of distinct ones.
MAX_WORDS_WITH = 5000


# How often each style of type is drawn. Picking files or families evenly instead follows
# whatever happens to be free to download, which is modern screen type.
STYLE_SHARES = {"print": 0.4, "book": 0.3, "sign": 0.2, "other": 0.1}


@dataclass(frozen=True)
class Fonts:
    """Font families by where their style is met. Every script needs all three main styles;
    a style with no fonts is text the model never saw. Judge a family by looking at it. An
    installed family that is not listed is not used."""

    print: tuple[str, ...]  # screens, forms, packaging
    book: tuple[str, ...]  # books and newspapers, old ones included
    sign: tuple[str, ...]  # shop signs, headlines, road signs: heavy, condensed, display
    other: tuple[str, ...] = ()  # handwriting, pixel and novelty faces

    def __post_init__(self):
        missing = [style for style in ("print", "book", "sign") if not getattr(self, style)]
        if missing:
            raise ValueError(f"no font family given for: {', '.join(missing)}")
        listed = [family for style in STYLE_SHARES for family in getattr(self, style)]
        if twice := sorted(f for f, n in Counter(listed).items() if n > 1):
            raise ValueError(f"font families listed under two styles: {twice}")


@dataclass(frozen=True)
class Member:
    """One writing system. Most scripts have one; a merged recognizer has several, whose
    corpora are balanced against each other."""

    name: str
    fonts: Fonts
    # Letters, or short sequences, that are easily read as each other, Latin ones included.
    # Both sides get extra real words, and run_golden.py counts the swaps.
    lookalikes: tuple[tuple[str, str], ...]
    # Inclusive codepoint ranges offered to the model. The corpus decides which of these
    # earn a class, so whole Unicode blocks are fine.
    blocks: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not self.lookalikes:
            raise ValueError(f"{self.name}: name the letters that look alike")

    def owns(self, ch: str) -> bool:
        return any(lo <= ord(ch) <= hi for lo, hi in self.blocks)


@dataclass(frozen=True)
class Caps:
    """Capitals that prose hardly has but signs are full of. Real lines are uppercased."""

    line: float  # share of lines uppercased whole
    word: float  # share of lines with one word uppercased
    # Corpus instances each capital is lifted to. Uppercasing at a fixed rate copies the
    # lowercase letter frequencies, which left rare Georgian capitals below the punctuation
    # they compete with.
    target: int
    upper: Callable[[str], str] = str.upper


@dataclass(frozen=True)
class Script:
    name: str
    members: tuple[Member, ...]
    # Sentence sources: "leipzig:<corpus>" or "wiki:<language>".
    corpus: tuple[str, ...]

    # Kept as classes however rare they are in the corpus.
    letters: str = ""
    symbols: str = ""
    sentence_end: str = ""  # beyond .!?
    strip: str = ""  # optional marks deleted from the corpus
    # Written in Latin letters plus some of its own, so its words mix the two.
    latin_alphabet: bool = False
    # For scripts that put no space between words: a pattern for one syllable. Lines are cut
    # between syllables, and a run of them stands in for a word.
    syllable: str = ""
    # Puts a corpus line's characters in the one order the model is taught. "" drops the line.
    normalize: Callable[[str], str] | None = None
    # How much wider than natural the recognizer gets its strips, see recgen.Spec.stretch. The
    # app widens its strips too, by `StripStretch` in crates/translator-ocr/src/ppocr.rs.
    stretch: float = 1.0
    # Characters after which a ZWJ picks a different letterform, so it is a class there.
    joins_after: str = ""

    # For synthetic prices, phone numbers and addresses.
    currency: str = ""
    dial: str = "+1"
    tld: str = "com"

    apt_fonts: tuple[str, ...] = ()
    google_fonts: tuple[str, ...] = ()  # Google Fonts subset names

    latin_frac: float = 0.25  # Latin-only lines, so the base model does not forget Latin
    mixed_frac: float = 0.15  # script words with prices, dates and Latin words among them
    lookalike_frac: float = 0.1  # lines built around one side of a lookalike pair
    caps: Caps | None = None

    # Labels in visual order. Whole-line reversal is out of reach for a CTC head.
    rtl: bool = False
    # Let HarfBuzz reorder inside a syllable. The label stays in logical order.
    reorder: bool = False
    # How a symbol particular to this script is used, as {char: f(text, rng) -> line}.
    place: dict[str, Callable[["Text", random.Random], str]] = field(default_factory=dict)
    # {family: weight} among the families of the same style, 1 when not given.
    family_weights: dict[str, float] = field(default_factory=dict)
    tracked_frac: float = 0.0  # recgen.Spec.tracked_frac
    # fonts -> recgen.Spec.font_remap
    font_remap: Callable[[tuple[str, ...]], dict] | None = None

    @cached_property
    def always(self) -> frozenset:
        return COMMON | frozenset(self.letters + self.symbols + self.sentence_end + self.currency + (ZWJ if self.joins_after else ""))

    @cached_property
    def font_weights(self) -> dict[str, float]:
        """{file: weight}. A style's share is split over its families, a family's over its files."""
        installed = recgen.installed_fonts()
        weights: dict[str, list[float]] = {}
        own_letters = "".join(chr(c) for m in self.members for lo, hi in m.blocks for c in range(lo, hi + 1))
        for member in self.members:
            letters = "".join(ch for ch in own_letters if member.owns(ch))
            files: dict[str, list[str]] = {}
            for path, family in installed.items():
                if recgen._covered(path, letters):
                    files.setdefault(family, []).append(path)
            listed = {style: getattr(member.fonts, style) for style in STYLE_SHARES}
            if absent := sorted({f for fs in listed.values() for f in fs} - set(files)):
                raise SystemExit(f"{self.name}: fonts listed for {member.name} but not installed: {absent}")
            for style, families in listed.items():
                total = sum(self.family_weights.get(f, 1) for f in families)
                for f in families:
                    share = STYLE_SHARES[style] * self.family_weights.get(f, 1) / total
                    for path in files[f]:
                        weights.setdefault(path, []).append(share / len(files[f]))
        own = {path: sum(w) / len(w) for path, w in weights.items()}
        # Latin faces ride along: many script fonts carry no Latin or digits at all.
        latin = {p: installed[p] for p in recgen.discover_fonts("en")
                 if p in installed and p not in own and not recgen._covered(p, own_letters)}
        size = Counter(latin.values())
        average = sum(own.values()) / len({installed[p] for p in own})
        return dict(sorted((own | {p: average / size[f] for p, f in latin.items()}).items()))

    @cached_property
    def fonts(self) -> tuple[str, ...]:
        return tuple(self.font_weights)

    def unlisted_fonts(self, member: Member) -> list[str]:
        """Installed families that can write the member's script and are left out."""
        letters = "".join(chr(c) for lo, hi in member.blocks for c in range(lo, hi + 1))
        listed = {f for style in STYLE_SHARES for f in getattr(member.fonts, style)}
        need = max(len(recgen._covered(p, letters)) for p in self.fonts) * 0.5
        return sorted({f for p, f in recgen.installed_fonts().items()
                       if f not in listed and len(recgen._covered(p, letters)) >= need})

    @cached_property
    def charset(self) -> frozenset:
        """Everything the model may emit: assigned codepoints that some font can draw.
        Anything else would be a class with no examples, which only attracts mistakes."""
        block = {chr(c) for m in self.members for lo, hi in m.blocks for c in range(lo, hi + 1)}
        wanted = "".join(sorted(self.always | block))
        drawn = frozenset().union(*(recgen._covered(p, wanted) for p in self.fonts))
        return frozenset(ch for ch in wanted if ord(ch) in drawn and ud.name(ch, ""))

    def member_of(self, line: str) -> str | None:
        """The member a line belongs to, None for Latin and punctuation alone."""
        if len(self.members) == 1:
            return self.members[0].name
        return next((m.name for ch in line for m in self.members if m.owns(ch)), None)

    def clean(self, line: str) -> str | None:
        """A corpus line in the model's characters, or None if it has any other."""
        line = ud.normalize("NFC", line)
        if self.normalize:
            line = self.normalize(line)
        if self.joins_after:
            line = re.sub(f"(?<![{self.joins_after}]){ZWJ}|{ZWJ}(?=\\W|$)", "", line)
        line = line.translate(self._folding)
        line = re.sub(r"\s+", " ", line).strip().strip('"').strip()
        return line if len(self.pieces(line)) >= 2 and set(line) <= self.charset else None

    def pieces(self, line: str) -> list[str]:
        """The line cut everywhere it may be cut, each piece with the space after it."""
        if not self.syllable:
            return [word + " " for word in line.split()]
        return self._piece.findall(line)

    @cached_property
    def _piece(self) -> re.Pattern:
        closing = re.escape(self.sentence_end + ".,:;!?)]\"'%")
        return re.compile(rf"(?:{self.syllable}|[!-~]+|\S)[{closing}]* ?")

    @cached_property
    def _folding(self) -> dict:
        fold = {k: v for k, v in FOLD.items() if k not in self.always}
        return str.maketrans(fold | dict.fromkeys(self.strip, ""))

    def upper(self, text: str) -> str:
        return self.caps.upper(text) if self.caps else text.upper()

    @cached_property
    def capitals(self) -> dict[str, str]:
        """{capital: small letter} for the script's own letters."""
        if not self.caps:
            return {}
        small = sorted(ch for ch in self.charset - COMMON if self.caps.upper(ch) != ch)
        return {up: ch for ch in small if len(up := self.caps.upper(ch)) == 1 and up in self.charset}


def load(name: str) -> Script:
    return importlib.import_module(f"script_defs.{name}").SCRIPT


@lru_cache(maxsize=1)
def latin_words() -> tuple[str, ...]:
    with open(os.path.join(HERE, "latin_words.txt"), encoding="utf-8") as f:
        return tuple(w for line in f if not line.startswith("#") for w in line.split())


class Text:
    """Lines of text for one script, drawn from its corpus and limited to `vocab`."""

    def __init__(self, script: Script, corpus: Iterable[str], vocab: frozenset):
        self.script = script
        self.vocab = vocab | {" "}
        by_member: dict[str, list[str]] = {}
        for line in corpus:
            member = script.member_of(line)
            if member:
                by_member.setdefault(member, []).append(line)
        self.lines = by_member
        self._real: dict[str, list[str]] = {}
        if not self.lines:
            raise SystemExit(f"{script.name}: the corpus has no line in this script")
        self.latin = tuple(w for w in latin_words() if set(w) <= self.vocab)
        self.currency = "".join(c for c in script.currency if c in vocab)
        self.native_digits = {
            m.name: "".join(d) for m in script.members
            if len(d := [c for c in sorted(vocab) if m.owns(c) and ud.category(c) == "Nd"]) == 10
        }

    @cached_property
    def _words_with(self) -> dict[str, list[str]]:
        sequences = {p for m in self.script.members for pair in m.lookalikes for p in pair if len(p) > 1}
        index: dict[str, set[str]] = {}
        for lines in self.lines.values():
            for line in lines:
                for word in self._words(line):
                    for part in {*word, *(p for p in sequences if p in word)} - COMMON:
                        known = index.setdefault(part, set())
                        if len(known) < MAX_WORDS_WITH:
                            known.add(word)
        return {ch: sorted(words) for ch, words in index.items()}

    def _words(self, line: str) -> Iterable[str]:
        if not self.script.syllable:
            return map(_bare, line.split())
        pieces = self.script.pieces(line)
        return (self._run(pieces[i:i + 1 + i % 3]) for i in range(len(pieces)))

    def _run(self, pieces: list[str]) -> str:
        """The leading pieces that belong together, as one word."""
        ends = (" ", *self.script.sentence_end)
        last = next((i for i, piece in enumerate(pieces) if piece.endswith(ends)), len(pieces) - 1)
        return _bare("".join(pieces[:last + 1]))

    # ---- pieces

    def word(self, rng: random.Random, member: str | None = None) -> str:
        """A corpus word at its natural frequency."""
        lines = self.lines[member or rng.choice(sorted(self.lines))]
        for _ in range(50):
            pieces = self.script.pieces(rng.choice(lines))
            if self.script.syllable:
                at = rng.randrange(len(pieces))
                word = self._run(pieces[at:at + rng.randint(1, 4)])
            else:
                word = _bare(rng.choice(pieces))
            if word.isalpha() if self.script.latin_alphabet else word and not set(word) & COMMON:
                return word
        raise ValueError(f"{self.script.name}: found no words in the corpus")

    def latin_word(self, rng: random.Random) -> str:
        word = rng.choice(self.latin)
        r = rng.random()
        return word.upper() if r < 0.2 else word.capitalize() if r < 0.4 and word.islower() else word

    def code(self, rng: random.Random) -> str:
        """A model or serial number, the one place random letters are real."""
        letters = "".join(rng.choice(LATIN[26:]) for _ in range(rng.randint(1, 3)))
        return f"{letters}{rng.choice(('', '-'))}{rng.randint(1, 9999)}"

    def address(self, rng: random.Random) -> str:
        tld = rng.choice((self.script.tld, self.script.tld, "com", "org"))
        a, b = (rng.choice(self.latin).lower() for _ in range(2))
        return f"{a}@{b}.{tld}" if rng.random() < 0.5 else f"www.{b}.{tld}"

    def price(self, rng: random.Random, mark: str | None = None) -> str:
        mark = mark or rng.choice(self.currency or "$")
        amount = str(rng.randint(1, 9999)) if rng.random() < 0.7 else f"{rng.randint(1, 99)}.{rng.randint(0, 99):02d}"
        gap = " " if rng.random() < 0.2 else ""
        return f"{mark}{gap}{amount}" if mark in CURRENCY_LEADS else f"{amount}{gap}{mark}"

    def number(self, rng: random.Random, member: str | None = None) -> str:
        r = rng.random()
        if r < 0.25:
            sep = rng.choice("../-")
            text = f"{rng.randint(1, 31):02d}{sep}{rng.randint(1, 12):02d}{sep}{rng.randint(1990, 2030)}"
        elif r < 0.4:
            text = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
        elif r < 0.65:
            text = self.price(rng)
        elif r < 0.75:
            text = f"{rng.randint(1, 100)}%"
        elif r < 0.85:
            text = f"{self.script.dial}{rng.randint(10**7, 10**9)}"
        else:
            text = str(rng.randint(0, 10 ** rng.randint(1, 6)))
        native = self.native_digits.get(member)
        return text.translate(str.maketrans(DIGITS, native)) if native and rng.random() < 0.3 else text

    # ---- lines

    def line(self, rng: random.Random) -> str:
        """One training line in logical order."""
        budget = rng.randint(6, recgen.MAX_LABEL_LEN)
        for _ in range(50):
            text = self._capitalised(self._line(rng, budget), rng)
            if text and set(text) <= self.vocab:
                return text
        raise ValueError(f"{self.script.name}: cannot make a line within the model's characters")

    def _line(self, rng: random.Random, budget: int) -> str:
        r = rng.random()
        if r < self.script.latin_frac:
            pieces = (self.latin_word, self.number, self.address, self.code)
            words = [rng.choices(pieces, (70, 18, 6, 6))[0](rng) + " " for _ in range(5)]
            return recgen.join_to_budget(words, budget)
        member = rng.choice(sorted(self.lines))
        if rng.random() < self.script.lookalike_frac:
            return self.lookalike(rng, member)
        if r < self.script.latin_frac + self.script.mixed_frac:
            words = [self.word(rng, member) for _ in range(4)]
            extra = self.latin_word(rng) if rng.random() < 0.4 else self.number(rng, member)
            words.insert(rng.randint(0, 2), extra)
            if self.script.syllable:
                return recgen.join_to_budget([w + rng.choice(("", " ")) for w in words], budget)
            return recgen.join_to_budget([w + " " for w in words], budget)
        # From a random word, the way a detector box crops running text.
        pieces = self.script.pieces(rng.choice(self.lines[member]))
        return recgen.join_to_budget(pieces[rng.randrange(len(pieces)):], budget)

    def lookalike(self, rng: random.Random, member: str) -> str:
        """A line around one side of a lookalike pair, both sides equally often. Only real
        words, so the context stays what tells the two apart."""
        part = rng.choice(rng.choice(self._lookalikes[member]))
        if len(part) == 1:
            return self.placed(part, rng)
        return f"{rng.choice(self._words_holding(part))} {self.word(rng, member)}"

    @cached_property
    def _lookalikes(self) -> dict[str, tuple[tuple[str, str], ...]]:
        """The pairs whose two sides are both classes of the model."""
        return {
            m.name: tuple(p for p in m.lookalikes if set("".join(p)) <= self.vocab)
            for m in self.script.members if m.name in self.lines
        }

    def check_lookalikes(self, member: Member) -> None:
        kept = self._lookalikes[member.name]
        if dropped := [f"{a}/{b}" for a, b in member.lookalikes if (a, b) not in kept]:
            raise SystemExit(f"{member.name}: lookalikes that are not classes of the model: {dropped}")
        for part in {part for pair in kept for part in pair}:
            if len(part) == 1:
                self.placed(part, random.Random(0))
            else:
                self._words_holding(part)

    def _words_holding(self, part: str) -> list[str]:
        words = [w for w in self._words_with.get(part, ()) if set(w) <= self.vocab]
        if not words:
            raise ValueError(f"{self.script.name}: no word in the corpus has the lookalike {part!r}")
        return words

    def _capitalised(self, text: str, rng: random.Random) -> str:
        caps = self.script.caps
        if not caps:
            return text
        r = rng.random()
        if r < caps.line:
            changed = caps.upper(text)
        elif r < caps.line + caps.word:
            words = text.split(" ")
            i = rng.randrange(len(words))
            changed = " ".join([*words[:i], caps.upper(words[i]), *words[i + 1:]])
        else:
            return text
        # A letter can be frequent enough for a class while its capital is not.
        return changed if set(changed) <= self.vocab else text

    # ---- coverage of rare characters

    def excerpts(self, glyph: str, rng: random.Random) -> list[str]:
        """Distinct real excerpts containing `glyph`, shuffled. A capital borrows the lines
        of its small letter.

        Excerpts, because lines are cropped to 25 characters when sampled: whole sentences
        raised a letter's corpus count 22x but its label count only 1.3x."""
        source = self.script.capitals.get(glyph, glyph)
        found = set()
        for lines in self.lines.values():
            for line in lines:
                if source not in line:
                    continue
                pieces = self.script.pieces(line)
                at = next(i for i, piece in enumerate(pieces) if source in piece)
                text = recgen.join_to_budget(pieces[max(0, at - rng.randint(0, 1)):], recgen.MAX_LABEL_LEN)
                if source != glyph:
                    text = self.script.upper(text)
                if glyph in text and set(text) <= self.vocab:
                    found.add(text)
        out = sorted(found)
        rng.shuffle(out)
        return out

    def placed(self, glyph: str, rng: random.Random) -> str:
        """A short line with `glyph` where the language really puts it.

        A character the corpus never supplies is learned from these lines alone, so an
        unknown one raises instead of being dropped between two words."""
        custom = self.script.place.get(glyph)
        if custom:
            return custom(self, rng)
        # One writing system to a line, the glyph's own if it has one.
        owner = next((m.name for m in self.script.members if m.owns(glyph) and m.name in self.lines), None)
        owner = owner or rng.choice(sorted(self.lines))
        a, b, c = (self.word(rng, owner) for _ in range(3))
        if glyph in LATIN:
            words = [w for w in self.latin if glyph.lower() in w.lower()]
            word = rng.choice(words)
            return f"{a} {word if glyph in word else word.upper() if glyph.isupper() else word.lower()}"
        if glyph in DIGITS:
            n = rng.randint(0, 999)
            return rng.choice((f"{a} {glyph}{n}", f"{a} {n}{glyph}"))
        if ud.category(glyph) == "Nd":
            member = next(m for m in self.script.members if m.owns(glyph))
            digits = self.native_digits.get(member.name, glyph)
            run = [glyph, *(rng.choice(digits) for _ in range(rng.randint(0, 3)))]
            rng.shuffle(run)
            return f"{self.word(rng, member.name)} {''.join(run)}"
        if ud.category(glyph) == "Sc":
            return f"{a} {self.price(rng, glyph)}"
        if glyph in ".!?" or glyph in self.script.sentence_end:
            return f"{a} {b}{glyph} {c}"
        if glyph in ",;:":
            return f"{a}{glyph} {b} {c}"
        if glyph in CLOSER or glyph in OPENER:  # always both halves
            opener = OPENER.get(glyph, glyph)
            return f"{a} {opener}{b}{CLOSER[opener]} {c}"
        if glyph == "%":
            return f"{a} {rng.randint(1, 100)}%"
        if glyph == "@":
            user, host = (rng.choice(self.latin).lower() for _ in range(2))
            return f"{user}@{host}.{self.script.tld}"
        if glyph == "#":
            return f"{a} #{rng.randint(1, 999)}"
        if glyph == "&":
            return f"{self.latin_word(rng)} & {self.latin_word(rng)}"
        if glyph == "'":
            word = rng.choice([w for w in self.latin if len(w) > 3 and w.isalpha()])
            return f"{word}'s {self.latin_word(rng)}"
        if glyph == "-":
            return f"{a}-{b}" if rng.random() < 0.6 else f"{rng.randint(1, 99)}-{rng.randint(100, 999)}"
        if glyph == "/":
            return f"{a}/{b}" if rng.random() < 0.5 else f"{rng.randint(1, 31)}/{rng.randint(1, 12)}"
        if glyph == "+":
            return f"{self.script.dial}{rng.randint(10**7, 10**9)}" if self.script.dial.startswith("+") else f"{rng.randint(1, 99)}+{rng.randint(1, 99)}"
        if ud.category(glyph)[0] in "LM":
            source = self.script.capitals.get(glyph, glyph)
            words = self._words_with.get(source)
            for _ in range(50 if words else 0):
                line = " ".join([rng.choice(words), *([a] if rng.random() < 0.7 else [])])
                line = self.script.upper(line) if source != glyph else line
                if set(line) <= self.vocab:  # not every small letter's capital is a class
                    return line
        if glyph not in self._real:
            self._real[glyph] = self.excerpts(glyph, rng)
        if self._real[glyph]:  # its few real uses again, rather than an invented one
            return rng.choice(self._real[glyph])
        raise ValueError(
            f"{self.script.name}: no use known for {glyph!r} (U+{ord(glyph):04X} {ud.name(glyph, '?')}). "
            "Say where it belongs in the script's `place`, or drop it."
        )


def _bare(token: str) -> str:
    """The token without punctuation around it."""
    start, end = 0, len(token)
    while start < end and ud.category(token[start])[0] not in "LMN":
        start += 1
    while end > start and ud.category(token[end - 1])[0] not in "LMN":
        end -= 1
    return token[start:end]


def to_visual(text: str) -> str:
    from bidi import get_display

    return get_display(text, base_dir="R")


CASE_PROBE_PX = 44


@lru_cache(maxsize=None)
def _capitals_only(path: str, pairs: tuple[tuple[str, str], ...]) -> bool:
    """Whether a face draws capitals at the codepoints of small letters."""
    face = recgen._ft_face(path)
    face.set_pixel_sizes(0, CASE_PROBE_PX)

    def drawn(ch: str) -> tuple:
        # Unhinted, since a face with a broken hinting program fails to load otherwise.
        face.load_char(ch, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
        bitmap = face.glyph.bitmap
        return bitmap.rows, bitmap.width, face.glyph.bitmap_top, bytes(bitmap.buffer)

    both = [(small, up) for small, up in pairs if face.get_char_index(ord(small)) and face.get_char_index(ord(up))]
    return bool(both) and sum(drawn(small) == drawn(up) for small, up in both) > len(both) / 2


def _case_remap(script: Script, fonts: tuple[str, ...]) -> dict:
    """Small letters a face must not draw, because the picture would show a capital."""
    latin = tuple((c, c.upper()) for c in LATIN[:26])
    own = tuple((small, up) for up, small in script.capitals.items())
    # Small letters without a single capital, such as the Armenian և, go with the rest.
    caseless = [c for c in script.charset - COMMON if ud.category(c) == "Ll"] if own else []
    out = {}
    for path in fonts:
        gone = [small for small, _ in latin] if _capitals_only(path, latin) else []
        if own and _capitals_only(path, own):
            gone += caseless
        if gone:
            out[path] = tuple((ch, None) for ch in sorted(gone))
    return out


def _font_skips(script: Script) -> dict[str, tuple[str, ...]]:
    """{file: pieces of text it draws wrongly}, from `<font file name>\\t<pieces>` lines in
    fonts/<script>/SKIP.tsv."""
    path = os.path.join(HERE, "fonts", script.name, "SKIP.tsv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        skips = {name: tuple(pieces.split()) for name, pieces in (line.rstrip("\n").split("\t") for line in f)}
    files = {os.path.basename(p): p for p in script.fonts}
    if unknown := sorted(set(skips) - set(files)):
        raise SystemExit(f"{script.name}: SKIP.tsv names fonts that are not in use: {unknown}")
    return {files[name]: pieces for name, pieces in skips.items()}


def make_spec(script: Script, corpus: list[str], vocab: frozenset) -> recgen.Spec:
    text = Text(script, corpus, vocab)

    def gen_text(rng: random.Random) -> str:
        line = text.line(rng)
        return to_visual(line) if script.rtl else line

    remap = _case_remap(script, script.fonts)
    for path, pairs in (script.font_remap(script.fonts) if script.font_remap else {}).items():
        # The script's own rule wins where both name a letter.
        remap[path] = tuple((dict(remap.get(path, ())) | dict(pairs)).items())

    return recgen.Spec(
        name=script.name, fonts=script.fonts, charset="".join(sorted(script.charset)),
        reorder=script.reorder, gen_text=gen_text,
        font_remap=remap, font_skips=_font_skips(script), font_weights=script.font_weights, tracked_frac=script.tracked_frac,
        stretch=script.stretch,
        visual_rtl=script.rtl,
    )
