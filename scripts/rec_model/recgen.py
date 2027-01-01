"""Shared core for synthetic text-line recognizer data (script-agnostic).

Holds everything that doesn't depend on the script: HarfBuzz shaping + FreeType
rasterization, procedural backgrounds, camera/scan degradations, compositing,
non-text negatives, and the PaddleOCR-format dataset/inspect CLI loop.

`script.make_spec` turns a script definition into the `Spec` used here:
- `fonts`   : candidate font paths (from `discover_fonts`)
- `charset` : every char the script can emit (for font coverage)
- `reorder` : HarfBuzz shaping mode. False = force LTR with no reordering (the text is
              already in visual order, e.g. Hebrew via python-bidi).
              True = natural shaping, let HB reorder glyphs (Indic conjuncts +
              pre-base matras); the label stays LOGICAL order (HB keeps clusters
              logical, and the local reorder is within the CNN receptive field).
- `gen_text(rng) -> str` : a line of text, both what is drawn and its label.

Heights/length match the PP-OCRv6 rec config (48px, max_text_length 25).
"""

import io
import os
import random
import subprocess
import sys
import traceback
import unicodedata as ud
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import freetype
import numpy as np
import uharfbuzz as hb
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synth_core import apply_warp, legible, warp_maps  # noqa: E402

STRIP_HEIGHT = 48
MAX_LABEL_LEN = 25
# The recognizer emits at most one character for each of these columns.
COLUMNS_PER_STEP = 8


@dataclass
class Spec:
    name: str
    fonts: tuple[str, ...]
    charset: str
    reorder: bool
    gen_text: Callable[[random.Random], str]
    # Per-font overrides of how this charset is drawn, as {font_path: ((char, drawn_as), ...)}.
    # `drawn_as = None` bars the face from that character. Needed where a face draws a
    # character at a codepoint other than the label's: BPG's pre-Unicode-11 Georgian Caps
    # fonts carry caps-shaped glyphs at the *Mkhedruli* codepoints, so they render Mtavruli
    # only after mapping down, and must be barred from Mkhedruli or they would teach
    # caps shapes under lowercase labels. Applied to coverage and to the shaped text
    # together, so font choice and rasterization cannot disagree.
    font_remap: dict[str, tuple[tuple[str, str | None], ...]] = field(default_factory=dict)
    # {font_path: pieces of text the face draws wrongly}. It is not used for a line with one.
    font_skips: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # {font_path: weight} for picking a face, None to pick every file equally often.
    font_weights: dict[str, float] | None = None
    # Share of short lines set with wide letter spacing, as on road signs.
    tracked_frac: float = 0.0
    # How much wider than natural the strips are, for scripts with more characters in a width
    # than CTC has steps. The app stretches its strips too.
    stretch: float = 1.0
    # Labels are in visual order, right to left, so what follows a line is on its left.
    visual_rtl: bool = False


# ---------------------------------------------------------------- fonts / shaping


def discover_fonts(lang: str) -> tuple[str, ...]:
    out = subprocess.run(["fc-list", f":lang={lang}", "file"], capture_output=True, text=True, check=True).stdout
    paths = [ln.split(":")[0].strip() for ln in out.splitlines()
             if ln.split(":")[0].strip().lower().endswith((".ttf", ".otf"))]
    if not paths:
        raise RuntimeError(f"fc-list found no fonts for lang={lang}")
    return tuple(sorted(set(paths)))


@lru_cache(maxsize=1)
def installed_fonts() -> dict[str, str]:
    """{file: family}"""
    out = subprocess.run(["fc-list", "--format", "%{file}\\t%{family[0]}\\n"], capture_output=True, text=True, check=True).stdout
    pairs = (line.split("\t") for line in out.splitlines())
    return {path: family for path, family in pairs if path.lower().endswith((".ttf", ".otf"))}


@lru_cache(maxsize=None)
def _ft_face(path: str) -> freetype.Face:
    return freetype.Face(path)


@lru_cache(maxsize=None)
def _hb_font(path: str) -> hb.Font:
    return hb.Font(hb.Face(hb.Blob.from_file_path(path)))


@lru_cache(maxsize=None)
def _covered(path: str, charset: str) -> frozenset:
    face = _ft_face(path)
    return frozenset(cp for cp in map(ord, charset) if face.get_char_index(cp) != 0)


@lru_cache(maxsize=None)
def _covered_as(path: str, charset: str, remap: tuple[tuple[str, str | None], ...]) -> frozenset:
    face = _ft_face(path)
    sub = dict(remap)
    return frozenset(ord(ch) for ch in charset
                     if sub.get(ch, ch) is not None and face.get_char_index(ord(sub.get(ch, ch))) != 0)


def _draws(spec: "Spec", path: str) -> frozenset:
    return _covered_as(path, spec.charset, spec.font_remap.get(path, ()))


def _as_drawn(spec: "Spec", path: str, text: str) -> str:
    remap = spec.font_remap.get(path)
    return text.translate({ord(a): b for a, b in remap}) if remap else text


def _usable(text: str, spec: "Spec") -> list[str]:
    return [p for p in spec.fonts if not any(piece in text for piece in spec.font_skips.get(p, ()))]


def fonts_for(text: str, spec: "Spec") -> list[str]:
    need = set(map(ord, text)) - {0x20}
    return [p for p in _usable(text, spec) if need <= _draws(spec, p)]


def _pick(fonts: list[str], spec: "Spec", rng: random.Random) -> str:
    if spec.font_weights is None:
        return rng.choice(fonts)
    return rng.choices(fonts, [spec.font_weights[p] for p in fonts])[0]


MAX_FALLBACK_FONTS = 3
ZWJ = "\u200d"
MAX_TRACKED_LEN = 14


def _joins(ch: str) -> bool:
    return ch == ZWJ or ud.combining(ch) == 9  # 9 is the class of viramas


def plan_runs(text: str, spec: "Spec", rng: random.Random) -> list[tuple[str, str]] | None:
    """Split `text` into (run_text, font_path) runs, or None if no font set covers it.

    A single covering face stays a single run, so lines that render today are unaffected.
    When no one face covers the line, the text is split across up to MAX_FALLBACK_FONTS
    by greedy set cover, which is what a real renderer does: distribution builds of
    script fonts routinely carry no Latin or digits (Debian's Noto Sans Georgian has
    neither), so <script> <email> <script> and all-caps-plus-price lines exist on real
    pages only as multi-font renders. Refusing to synthesize them teaches the model that
    the script never co-occurs with Latin, and the NRTR head then suppresses those decodes.
    """
    single = fonts_for(text, spec)
    if single:
        font = _pick(single, spec, rng)
        return [(_as_drawn(spec, font, text), font)]

    remaining = set(map(ord, text)) - {0x20}
    usable = _usable(text, spec)
    chosen: list[str] = []
    while remaining and len(chosen) < MAX_FALLBACK_FONTS:
        gains = [(len(_draws(spec, p) & remaining), p) for p in usable if p not in chosen]
        best = max(g for g, _ in gains)
        if best == 0:
            return None
        chosen.append(_pick([p for g, p in gains if g == best], spec, rng))
        remaining -= _draws(spec, chosen[-1])
    if remaining:
        return None

    runs: list[tuple[str, str]] = []
    for ch in text:
        # A space carries no glyph worth switching fonts for, so it extends the current run
        # (and only opens a new one when it leads the line).
        font = runs[-1][1] if ch == " " and runs else next(p for p in chosen if ord(ch) in _draws(spec, p))
        # A mark, or a letter joined to the one before, cannot be shaped in another face.
        if runs and font != runs[-1][1] and (ud.category(ch)[0] == "M" or _joins(runs[-1][0][-1])):
            font = runs[-1][1]
            if ord(ch) not in _draws(spec, font):
                return None
        if runs and runs[-1][1] == font:
            runs[-1] = (runs[-1][0] + ch, font)
        else:
            runs.append((ch, font))
    return [(_as_drawn(spec, f, t), f) for t, f in runs]


DOTTED_CIRCLE = "\u25cc"


def _malformed(path: str, text: str, glyphs: list[int]) -> bool:
    """Whether HarfBuzz drew a dotted circle, its sign for marks in an impossible order."""
    circle = _ft_face(path).get_char_index(ord(DOTTED_CIRCLE))
    return bool(circle) and DOTTED_CIRCLE not in text and circle in glyphs


def well_formed(text: str, path: str) -> bool:
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(_hb_font(path), buf)
    return not _malformed(path, text, [i.codepoint for i in buf.glyph_infos])


def shape_render(runs: list[tuple[str, str]], px: int, rng: random.Random | None, reorder: bool,
                 tracking: float = 0.0) -> np.ndarray | None:
    """Coverage (H x W float 0..1) for the text in `runs`, or None on a .notdef glyph."""
    drawn = shape_marked(runs, px, rng, reorder, tracking)
    return drawn[0] if drawn else None


def shape_marked(runs: list[tuple[str, str]], px: int, rng: random.Random | None, reorder: bool,
                 tracking: float = 0.0) -> tuple[np.ndarray, list[tuple[int, int, str]]] | None:
    """`shape_render` and the columns each glyph's ink covers, as (start, end, character).

    Shapes with HarfBuzz and rasterizes each glyph at the shaped pen positions. `runs` is
    the (text, font) segmentation from plan_runs, laid out left to right on one baseline at
    one em size — the metric mismatch between a script face and its Latin fallback is what
    a real renderer produces too. `reorder=False` forces LTR with no bidi/reordering (caller
    pre-ordered the string); `reorder=True` uses HB's natural per-script shaping. When `rng`
    is given, inter-word gaps are jittered while the label keeps single spaces. `tracking`
    is extra space after each letter, in ems; word gaps grow with it so they stay words.
    """
    shaped = []
    for run_text, font_path in runs:
        hbfont = _hb_font(font_path)
        hbfont.scale = (px * 64, px * 64)
        buf = hb.Buffer()
        buf.add_str(run_text)
        buf.guess_segment_properties()
        if not reorder:
            buf.direction = "ltr"
        hb.shape(hbfont, buf, {"liga": False, "clig": False} if tracking else None)
        infos, poss = buf.glyph_infos, buf.glyph_positions
        glyphs = [i.codepoint for i in infos]
        if 0 in glyphs or _malformed(font_path, run_text, glyphs):
            return None
        advances = []
        for info, pos in zip(infos, poss):
            adv = pos.x_advance
            if rng is not None and run_text[info.cluster] == " ":
                adv = int(adv * rng.uniform(0.7, 2.4))
                adv += int(2 * tracking * px * 64)
            else:
                adv += int(tracking * px * 64)
            advances.append(adv)
        shaped.append((font_path, infos, poss, advances))

    pad = max(4, px // 6)
    x = 0
    inked = []  # (glyph coverage, left edge, top edge above the baseline, character)
    for (run_text, _), (font_path, infos, poss, advances) in zip(runs, shaped):
        ft = _ft_face(font_path)
        ft.set_pixel_sizes(0, px)
        for info, pos, adv in zip(infos, poss, advances):
            ft.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
            bm = ft.glyph.bitmap
            gw, gh = bm.width, bm.rows
            if gw and gh:
                glyph = np.asarray(bm.buffer, np.uint8).reshape(gh, gw).astype(np.float32) / 255.0
                inked.append((glyph, (x + pos.x_offset) // 64 + ft.glyph.bitmap_left,
                              -ft.glyph.bitmap_top - pos.y_offset // 64, run_text[info.cluster]))
            x += adv
    if not inked:
        return None
    # Sized to the ink. Khmer and Burmese stacks reach further below the line than any fixed
    # share of the em that suits other scripts.
    left = min(gx for _, gx, _, _ in inked) - pad
    top = min(gy for _, _, gy, _ in inked) - pad
    width = max(gx + g.shape[1] for g, gx, _, _ in inked) + pad - left
    height = max(gy + g.shape[0] for g, _, gy, _ in inked) + pad - top
    canvas = np.zeros((height, width), np.float32)
    marks = []
    for glyph, gx, gy, ch in inked:
        y0, x0 = gy - top, gx - left
        y1, x1 = y0 + glyph.shape[0], x0 + glyph.shape[1]
        marks.append((x0, x1, ch))
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], glyph)
    rows = np.where(canvas.max(axis=1) > 0.05)[0]
    cols = np.where(canvas.max(axis=0) > 0.05)[0]
    if rows.size < 4 or cols.size < 4:
        return None
    r0, r1 = max(0, rows[0] - pad), min(height, rows[-1] + 1 + pad)
    c0, c1 = max(0, cols[0] - pad), min(width, cols[-1] + 1 + pad)
    return canvas[r0:r1, c0:c1], [(max(a, c0) - c0, min(b, c1) - c0, ch) for a, b, ch in marks]


# ---------------------------------------------------------------- image ops


def random_color(rng: random.Random) -> np.ndarray:
    if rng.random() < 0.22:
        # Saturated banner color (one channel high, others low).
        c = [rng.uniform(0.0, 0.22) for _ in range(3)]
        c[rng.randrange(3)] = rng.uniform(0.55, 1.0)
        return np.array(c, dtype=np.float32)
    return np.array([rng.random(), rng.random(), rng.random()], dtype=np.float32)


def background(rng: random.Random, h: int, w: int) -> np.ndarray:
    kind = rng.random()
    c0 = random_color(rng)
    if kind < 0.45:
        return np.broadcast_to(c0, (h, w, 3)).copy()
    if kind < 0.8:
        c1 = random_color(rng)
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = np.cos(angle) * xx / max(w, 1) + np.sin(angle) * yy / max(h, 1)
        t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
        return t[..., None] * c1 + (1 - t[..., None]) * c0
    # Texture is mostly light and dark of one colour, in patches wider than a stroke. Specks
    # of random colour as fine as the letters hide them, and no real surface looks like that.
    patch = rng.uniform(0.25, 1.0) * h
    cells = (max(2, round(h / patch) + 1), max(2, round(w / patch) + 1))
    noise = np.random.default_rng(rng.getrandbits(32))
    shade = noise.uniform(-1, 1, (*cells, 1)) + rng.uniform(0.0, 0.7) * noise.uniform(-1, 1, (*cells, 3))
    blob = np.stack([
        np.asarray(Image.fromarray(shade[..., i].astype(np.float32)).resize((w, h), Image.BICUBIC)) for i in range(3)
    ], axis=-1)
    return np.clip(c0 + rng.uniform(0.08, 0.40) * blob, 0, 1).astype(np.float32)


def degrade(img: np.ndarray, rng: random.Random, native_h: int) -> np.ndarray:
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if rng.random() < TINY_FRAC:
        s = rng.uniform(*TINY_HEIGHT) / pil.height
        if s < 1:
            small = pil.resize((max(8, int(pil.width * s)), max(8, int(pil.height * s))), Image.BOX)
            pil = small.resize(pil.size, Image.BICUBIC)
    if rng.random() < 0.5:
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, min(0.4 + native_h * 0.03, 1.8))))
    if rng.random() < 0.3:
        s = rng.uniform(0.55, 0.85)
        small = pil.resize((max(8, int(pil.width * s)), max(8, int(pil.height * s))), Image.BILINEAR)
        pil = small.resize((pil.width, pil.height), Image.BILINEAR)
    if rng.random() < 0.75:
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=rng.randint(40, 95))
        buf.seek(0)
        pil = Image.open(buf).convert("RGB")
    out = np.asarray(pil, np.float32) / 255.0
    if rng.random() < 0.5:
        yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]].astype(np.float32)
        angle = rng.uniform(0, 2 * np.pi)
        t = np.cos(angle) * xx / out.shape[1] + np.sin(angle) * yy / out.shape[0]
        t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
        out = out * np.clip(rng.uniform(0.6, 1.0) + t * rng.uniform(0.0, 0.4), 0.4, 1.2)[..., None]
    if rng.random() < 0.6:
        out = out + np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0.005, 0.035), out.shape).astype(np.float32)
    return np.clip(out, 0, 1)


def _cast_shadow(rng: random.Random, bg: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """The background with a soft drop shadow of the text, which fills the gaps of letters."""
    h, w = cov.shape
    dy, dx = (rng.randint(-max(1, h // 14), max(1, h // 14)) for _ in range(2))
    soft = Image.fromarray((cov * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.5, h / 20)))
    moved = Image.new("L", (w, h))
    moved.paste(soft, (dx, dy))
    amount = np.asarray(moved, np.float32)[..., None] / 255.0 * rng.uniform(0.3, 0.8)
    return bg * (1 - amount) + rng.choice((0.0, 0.0, 1.0)) * amount


def compose(rng: random.Random, cov: np.ndarray, native_h: int) -> np.ndarray:
    h, w = cov.shape
    bg = background(rng, h, w)
    ink = random_color(rng)
    if rng.random() < 0.35:
        # Low-contrast band: ink sits close to the background mean, so the model trains on
        # faint text down to barely-readable (the legibility gate trims anything below
        # readable). Without this every sample is high-contrast and the recognizer fails on
        # faint text. Mirrors the ink generator's low-contrast force.
        mean_bg = bg.mean(axis=(0, 1))
        ink = np.clip(mean_bg + np.sign(ink - mean_bg) * rng.uniform(0.15, 0.30), 0, 1).astype(np.float32)
    elif float(bg.mean()) > 0.5:
        ink = ink * rng.uniform(0.0, 0.35)
    else:
        ink = 1.0 - (1.0 - ink) * rng.uniform(0.0, 0.35)
    if rng.random() < SHADOW_FRAC:
        bg = _cast_shadow(rng, bg, cov)
    img = cov[..., None] * ink + (1 - cov[..., None]) * bg
    return degrade(img, rng, native_h)


# Chosen by eye from samples sorted by this score.
MIN_CONTRAST = 1.28


def contrast(img: np.ndarray, cov: np.ndarray) -> float:
    """How far the strokes stand out from the gaps right beside them, in units of how much
    either varies, at the worst place along the line. Close colours, blur and a busy
    background all lower it. `legible` compares medians over the whole line, which hides a
    faded stretch, and does not see blur or clutter."""
    h, w = cov.shape
    ink = cov > 0.6
    reach = 2 * max(1, round(h / 24)) + 1
    near = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(reach))) > 0
    gap = near & (cov < 0.1)
    worst = float("inf")
    edges = np.linspace(0, w, max(1, round(w / h)) + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        strokes, gaps = img[:, a:b][ink[:, a:b]], img[:, a:b][gap[:, a:b]]
        if len(strokes) < 30 or len(gaps) < 30:
            continue
        apart = strokes.mean(axis=0) - gaps.mean(axis=0)
        distance = float(np.linalg.norm(apart))
        if distance < 1e-6:
            return 0.0
        axis = apart / distance
        spread = np.sqrt(((strokes @ axis).var() + (gaps @ axis).var()) / 2)
        worst = min(worst, distance / (float(spread) + 1e-3))
    return worst


def _to_strip(img: np.ndarray, stretch: float) -> np.ndarray:
    out_w = max(16, round(img.shape[1] * STRIP_HEIGHT * stretch / img.shape[0]))
    return np.asarray(
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((out_w, STRIP_HEIGHT), Image.BILINEAR),
        np.uint8,
    )


# ---------------------------------------------------------------- what surrounds a line
#
# A detector box is a little generous. On real signs and pages it holds a slice of the next
# line, a rule, or the icon beside the text, and a model that never saw those reads them as
# accents, full stops and brackets. None of it is in the label.

NEIGHBOUR_FRAC = 0.25
RULE_FRAC = 0.06
ICON_FRAC = 0.06
RAISED_FRAC = 0.04
SHADOW_FRAC = 0.06
TINY_FRAC = 0.10
TINY_HEIGHT = (15, 26)  # px the line is shrunk to and blown up from


def _drawn_line(rng: random.Random, spec: Spec, text: str, px: int) -> np.ndarray | None:
    runs = plan_runs(text, spec, rng)
    return shape_render(runs, px, rng, spec.reorder) if runs else None


def add_neighbours(rng: random.Random, spec: Spec, cov: np.ndarray, px: int) -> np.ndarray:
    """`cov` with the near edge of another line above it, below it or both."""
    parts = [cov]
    sides = rng.choice((("below",), ("below",), ("above",), ("above", "below")))
    for side in sides:
        other = _drawn_line(rng, spec, spec.gen_text(rng), px)
        if other is None:
            continue
        rows = np.where(other.max(axis=1) > 0.05)[0]
        other = other[rows[0]:rows[-1] + 1]
        depth = max(2, int(px * rng.uniform(0.05, 0.22)))
        edge = other[:depth] if side == "below" else other[-depth:]
        band = np.zeros((edge.shape[0], cov.shape[1]), np.float32)
        # Neighbours start at the same margin more often than not.
        at = 0 if rng.random() < 0.6 else rng.randint(-other.shape[1] // 2, cov.shape[1] // 2)
        src = edge[:, max(0, -at):max(0, -at) + cov.shape[1] - max(0, at)]
        band[:, max(0, at):max(0, at) + src.shape[1]] = src
        parts = [*parts, band] if side == "below" else [band, *parts]
    return np.concatenate(parts)


def add_rule(rng: random.Random, cov: np.ndarray, px: int) -> np.ndarray:
    """`cov` with a ruled line along its foot or head, or filling in after the text."""
    thick, strength = rng.randint(1, max(1, px // 14)), rng.uniform(0.4, 1.0)
    if rng.random() < 0.6:
        rule = np.full((thick, cov.shape[1]), strength, np.float32)
        return np.concatenate([cov, rule] if rng.random() < 0.75 else [rule, cov])
    tail = np.zeros((cov.shape[0], rng.randint(px, 4 * px)), np.float32)
    y = int(cov.shape[0] * rng.uniform(0.62, 0.8))
    tail[y:y + thick, px // 3:] = strength
    return np.concatenate([cov, tail], axis=1)


def add_icon(rng: random.Random, cov: np.ndarray, px: int) -> np.ndarray:
    """`cov` with a bullet, button, arrow or tick at one end."""
    size = max(6, int(px * rng.uniform(0.25, 0.8)))
    icon = Image.new("L", (size + 2, size + 2))
    draw, width = ImageDraw.Draw(icon), max(1, size // 8)
    kind = rng.choice(("disc", "square", "ring", "box", "right", "down", "tick"))
    box = [1, 1, size, size]
    if kind == "disc":
        draw.ellipse(box, fill=255)
    elif kind == "square":
        draw.rectangle(box, fill=255)
    elif kind == "ring":
        draw.ellipse(box, outline=255, width=width)
        if rng.random() < 0.5:
            draw.ellipse([size * 0.3, size * 0.3, size * 0.72, size * 0.72], fill=255)
    elif kind == "box":
        draw.rectangle(box, outline=255, width=width)
    elif kind == "right":
        draw.line([size * 0.3, 1, size * 0.75, size / 2, size * 0.3, size], fill=255, width=width)
    elif kind == "down":
        draw.line([1, size * 0.3, size / 2, size * 0.75, size, size * 0.3], fill=255, width=width)
    else:
        draw.line([1, size * 0.55, size * 0.4, size * 0.9, size, size * 0.15], fill=255, width=width)
    side = np.zeros((cov.shape[0], size + 2 + rng.randint(px // 5, px)), np.float32)
    top = max(0, (cov.shape[0] - size - 2) // 2)
    art = np.asarray(icon, np.float32)[:cov.shape[0] - top] / 255.0 * rng.uniform(0.6, 1.0)
    left = rng.random() < 0.8
    x = 0 if left else side.shape[1] - art.shape[1]
    side[top:top + art.shape[0], x:x + art.shape[1]] = art
    return np.concatenate([side, cov] if left else [cov, side], axis=1)


def add_raised_mark(rng: random.Random, spec: Spec, cov: np.ndarray, px: int, label: str) -> tuple[np.ndarray, str]:
    """`cov` and its label with a small raised reference such as [3] after the text."""
    mark = f"[{rng.randint(1, 99)}]" if rng.random() < 0.8 else f"[{rng.randint(1, 9)}][{rng.randint(1, 9)}]"
    small = _drawn_line(rng, spec, mark, max(10, int(px * rng.uniform(0.55, 0.75)))) if set(mark) <= set(spec.charset) else None
    if small is None or len(label) + len(mark) > MAX_LABEL_LEN:
        return cov, label
    ink = np.where(small.max(axis=1) > 0.05)[0]
    small = small[ink[0]:ink[-1] + 1]
    side = np.zeros((cov.shape[0], small.shape[1]), np.float32)
    top = max(0, np.where(cov.max(axis=1) > 0.05)[0][0] - rng.randint(0, 2))
    small = small[:cov.shape[0] - top]
    side[top:top + small.shape[0]] = small
    if spec.visual_rtl:
        return np.concatenate([side, cov], axis=1), mark + label
    return np.concatenate([cov, side], axis=1), label + mark


# ---------------------------------------------------------------- sampling


def make_negative(rng: random.Random, spec: Spec) -> np.ndarray:
    """Non-text strip with an empty label (detector false-positive)."""
    h, w = rng.randint(22, 60), rng.randint(48, 320)
    if rng.random() < 0.5:
        pim = Image.fromarray((background(rng, h, w) * 255).astype(np.uint8))
        draw = ImageDraw.Draw(pim)
        for _ in range(rng.randint(1, 7)):
            c = tuple(int(v * 255) for v in random_color(rng))
            shape, wd = rng.random(), rng.randint(1, 4)
            xs, ys = sorted(rng.randint(0, w) for _ in range(2)), sorted(rng.randint(0, h) for _ in range(2))
            if shape < 0.5:
                draw.line([rng.randint(0, w), rng.randint(0, h), rng.randint(0, w), rng.randint(0, h)], fill=c, width=wd)
            elif shape < 0.8:
                draw.rectangle([xs[0], ys[0], xs[1], ys[1]], outline=c, width=wd)
            else:
                draw.ellipse([xs[0], ys[0], xs[1], ys[1]], outline=c, width=wd)
        img = np.asarray(pim, np.float32) / 255.0
    else:
        cov = None
        for _ in range(4):
            runs = plan_runs(spec.gen_text(rng), spec, rng)
            if runs:
                cov = shape_render(runs, rng.randint(16, 40), rng, spec.reorder)
                if cov is not None and cov.shape[1] >= 8:
                    break
                cov = None
        if cov is None:
            return make_negative(rng, spec)
        band = max(3, int(cov.shape[0] * rng.uniform(0.18, 0.32)))
        off = rng.choice([0, cov.shape[0] - band])
        sliver = np.zeros((h, cov.shape[1]), np.float32)
        top = rng.randint(0, max(0, h - band))
        sliver[top:top + band] = cov[off:off + band]
        img = compose(rng, sliver, h)
    return _to_strip(degrade(img, rng, h), spec.stretch)


def _fits_in_steps(label: str, width: int) -> bool:
    """Whether CTC has a step for every character, with a blank between two equal ones.
    Stacked scripts can put more characters in a strip than it has steps."""
    return len(label) + sum(a == b for a, b in zip(label, label[1:])) <= width // COLUMNS_PER_STEP


def sample_safe(rng, spec, neg_frac, errs):
    """sample() but never raises — a rare bad font/text/shape combo must not kill a
    long-running worker (that exits non-zero and takes the whole bootstrap with it)."""
    try:
        return sample(rng, spec, neg_frac)
    except Exception:
        if not errs:
            traceback.print_exc()
        errs.append(1)
        return None


def sample(rng: random.Random, spec: Spec, neg_frac: float = 0.0) -> tuple[np.ndarray, str] | None:
    if neg_frac and rng.random() < neg_frac:
        return make_negative(rng, spec), ""
    for _ in range(8):
        label = spec.gen_text(rng)
        runs = plan_runs(label, spec, rng)
        if runs is None:
            continue
        # native_h is the detector's oriented-box height; real source text sits ~30-48 px
        # tall, so floor at 30 — below it the strip is a 2x+ upsample of text the detector
        # never emits. Floor the em at 20 px as well: a small box renders sub-pixel strokes,
        # and few-pixel discriminative glyph features collapse before the head can separate
        # confusable letters. Mirrors the ink generator's render floor.
        native_h = rng.randint(30, 60)
        px = max(20, int(native_h * rng.uniform(0.62, 0.9)))
        tracking = 0.0
        # Asked first, so that scripts without tracking draw the same samples as before.
        if spec.tracked_frac and len(label) <= MAX_TRACKED_LEN and rng.random() < spec.tracked_frac:
            tracking = rng.uniform(0.08, 0.5)
        cov = shape_render(runs, px, rng, spec.reorder, tracking)
        if cov is None or cov.shape[1] < 8:
            continue
        if rng.random() < RAISED_FRAC:
            cov, label = add_raised_mark(rng, spec, cov, px, label)
        if rng.random() < ICON_FRAC:
            cov = add_icon(rng, cov, px)
        if rng.random() < RULE_FRAC:
            cov = add_rule(rng, cov, px)
        if rng.random() < NEIGHBOUR_FRAC:
            cov = add_neighbours(rng, spec, cov, px)
        strip_h = max(native_h, cov.shape[0])
        top = (strip_h - cov.shape[0]) // 2
        # Cap horizontal whitespace to ~32px in the resized 48px strip: the detector's boxes
        # never trail more than that, so don't train on wider blank margins (native_h*2//3
        # native px -> 32 display px after the 48-row resize, independent of native_h).
        strip = np.zeros((strip_h, cov.shape[1] + rng.randint(2, max(3, native_h * 2 // 3))), np.float32)
        lpad = rng.randint(1, max(2, strip.shape[1] - cov.shape[1] - 1))
        strip[top:top + cov.shape[0], lpad:lpad + cov.shape[1]] = cov
        # Mild geometric warp (rotation/bend/perspective) on the coverage, so the residual
        # distortion left after the live pipeline's de-warp is represented. Mostly flat.
        if rng.random() < 0.6:
            strip = apply_warp(strip, *warp_maps(rng, *strip.shape))
        img = compose(rng, strip, strip_h)
        # Drop strips whose degraded ink no longer contrasts with its background: det/rec
        # gate what reaches the recognizer, so illegible (to a human) text is label noise.
        if not legible(img, strip, strip_h) or contrast(img, strip) < MIN_CONTRAST:
            continue
        if img.shape[1] * STRIP_HEIGHT / img.shape[0] > 1200:
            continue
        out = _to_strip(img, spec.stretch)
        if not _fits_in_steps(label, out.shape[1]):
            continue
        return out, label
    return None


def join_to_budget(pieces: list[str], budget: int) -> str:
    """The pieces, each with the space after it if it has one, that fit in `budget` chars
    (bidi preserves char count)."""
    out = ""
    for piece in pieces:
        if len((out + piece).rstrip()) > budget:
            break
        out += piece
    return (out or pieces[0][:budget]).rstrip()


# ---------------------------------------------------------------- output


def write_inspect_sheet(samples, path, annotate, spec: Spec):
    """QA sheet: each strip with its label above it, for eyeballing before a training run.

    The label is drawn through the same shaping and font-fallback path as the sample, since
    PIL's default bitmap font covers only Latin and drew every other script as tofu boxes —
    which defeats the one thing the sheet is for. Annotation shapes with reorder=True so an
    RTL label reads in logical order, whatever the sample itself was rendered from.
    """
    band, width = 30, max(im.shape[1] for im, _ in samples)
    rng = random.Random(0)
    cells = []
    for im, label in samples:
        cell = np.full((STRIP_HEIGHT + band, width, 3), 255, np.uint8)
        cell[band:, :im.shape[1]] = im
        text = annotate(label) or "(empty)"
        runs = plan_runs(text, spec, rng)
        cov = shape_render(runs, 18, None, True) if runs else None
        if cov is None:
            raise RuntimeError(f"inspect: no font renders label {text!r}")
        h, w = min(cov.shape[0], band), min(cov.shape[1], width)
        ink = cov[:h, :w, None]
        cell[:h, :w] = (ink * np.array([200, 0, 0], np.float32) + (1 - ink) * 255).astype(np.uint8)
        cells.append(np.asarray(Image.fromarray(cell).resize((720, int(cell.shape[0] * 720 / width)))))
    Image.fromarray(np.concatenate(cells, axis=0)).save(path)


def write_dataset(spec: Spec, out: str, n: int, seed: int, prefix: str, neg_frac: float) -> None:
    """`n` strips under out/images plus their PaddleOCR label file."""
    rng = random.Random(seed)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    tag = f"{prefix}_" if prefix else ""
    labels_path = os.path.join(out, f"labels{('_' + prefix) if prefix else ''}.txt")
    errs: list = []
    done = 0
    with open(labels_path, "w", encoding="utf-8") as labels:
        while done < n:
            s = sample_safe(rng, spec, neg_frac, errs)
            if not s:
                continue
            img, label = s
            name = f"images/{tag}{spec.name}_{done:07d}.png"
            Image.fromarray(img).save(os.path.join(out, name))
            labels.write(f"{name}\t{label}\n")
            done += 1
            if done % 2000 == 0:
                print(f"  [{prefix or '0'}] {done}/{n}", flush=True)
    print(f"wrote {done} samples -> {labels_path} (skipped {len(errs)} errors)")
