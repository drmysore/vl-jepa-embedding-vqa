"""Synthetic 32x32 physical-world visual scene renderer, VQA dataset, and video streams.

Generates deterministic 2-frame RGB clips of 2-3 moving/colliding geometric objects paired
with structured vision-language queries and natural-language answers, plus continuous
multi-event physical video streams for Selective Decoding evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_SIZE: int = 32
OBJECT_RADIUS: float = 4.0

COLORS: Tuple[str, ...] = ("red", "green", "blue", "yellow")
COLOR_RGB: Dict[str, Tuple[float, float, float]] = {
    "red": (0.93, 0.24, 0.24),
    "green": (0.20, 0.82, 0.36),
    "blue": (0.24, 0.54, 0.96),
    "yellow": (0.96, 0.84, 0.20),
}

SHAPES: Tuple[str, ...] = ("circle", "square", "triangle")
QUADRANTS: Tuple[str, ...] = ("top-left", "top-right", "bottom-left", "bottom-right")
DIRECTIONS: Tuple[str, ...] = ("left", "right", "up", "down")
MOTION_STATES: Tuple[str, ...] = (
    "moving left",
    "moving right",
    "moving up",
    "moving down",
    "colliding",
    "stationary",
)

DIRECTION_VECTORS: Dict[str, Tuple[float, float]] = {
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up": (0.0, -1.0),
    "down": (0.0, 1.0),
}

# Precomputed pixel coordinate grids for fast vectorized 32x32 rendering
_YY, _XX = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
_BG_BASE = np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
_BG_BASE[0] = 0.07
_BG_BASE[1] = 0.09
_BG_BASE[2] = 0.13
# Subtle quadrant reference gridlines
_BG_BASE[:, IMAGE_SIZE // 2 - 1 : IMAGE_SIZE // 2 + 1, :] += 0.035
_BG_BASE[:, :, IMAGE_SIZE // 2 - 1 : IMAGE_SIZE // 2 + 1] += 0.035


@dataclass(frozen=True)
class SceneObject:
    """Physical object state at a single frame."""

    color: str
    shape: str
    x: float
    y: float
    motion: str = "stationary"
    radius: float = OBJECT_RADIUS


@dataclass
class VQASample:
    """Single 2-frame clip paired with query, answer, and structured metadata."""

    clip: np.ndarray  # (2, 3, 32, 32) float32 in [0, 1]
    query: str
    answer: str
    query_type: str
    answer_id: int


@dataclass
class VideoStream:
    """Continuous multi-event physical video stream for Selective Decoding."""

    frames: np.ndarray  # (T, 3, 32, 32)
    clips: np.ndarray  # (T-1, 2, 3, 32, 32)
    query: str
    captions: List[str]  # length T-1
    caption_ids: List[int]  # length T-1
    event_boundaries: List[int]  # indices t in [1, T-2] where captions[t] != captions[t-1]
    pixel_diffs: np.ndarray  # (T-1,) frame-to-frame L2 pixel difference


def get_quadrant(x: float, y: float) -> str:
    """Return canonical quadrant name for (x, y) pixel coordinates."""
    vert = "top" if y < IMAGE_SIZE / 2.0 else "bottom"
    horiz = "left" if x < IMAGE_SIZE / 2.0 else "right"
    return f"{vert}-{horiz}"


def _shape_mask(shape: str, cx: float, cy: float, radius: float) -> np.ndarray:
    """Return anti-aliased float mask in [0, 1] for a geometric shape on 32x32 grid."""
    dx = _XX - cx
    dy = _YY - cy
    if shape == "circle":
        dist = np.sqrt(dx * dx + dy * dy)
        return np.clip(radius + 0.35 - dist, 0.0, 1.0)
    if shape == "square":
        half = radius * 0.96
        dist = np.maximum(np.abs(dx), np.abs(dy))
        return np.clip(half + 0.35 - dist, 0.0, 1.0)
    if shape == "triangle":
        # Tall wide upward-pointing triangle with sharp apex and wide flat base
        r = radius * 1.42
        d_bot = dy - 0.56 * r
        d_left = (-0.89 * dx - 0.45 * dy) - 0.48 * r
        d_right = (0.89 * dx - 0.45 * dy) - 0.48 * r
        signed_dist = np.maximum(np.maximum(d_bot, d_left), d_right)
        return np.clip(0.35 - signed_dist, 0.0, 1.0)
    raise ValueError(f"Unknown shape: {shape}")


def render_frame(
    objects: Sequence[SceneObject],
    collision_point: Optional[Tuple[float, float]] = None,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a 32x32 RGB float32 frame in [0, 1] with shape CHW."""
    img = _BG_BASE.copy()
    for obj in objects:
        mask = _shape_mask(obj.shape, obj.x, obj.y, obj.radius)
        r, g, b = COLOR_RGB[obj.color]
        # Subtle geometric surface shading (sphere specular core, square bevel, triangle ridge)
        dx = _XX - obj.x
        dy = _YY - obj.y
        if obj.shape == "circle":
            spec = np.exp(-0.5 * ((dx + 0.8) ** 2 + (dy + 0.8) ** 2) / (1.5 ** 2)) * 0.42
            sr = np.clip(r + spec, 0.0, 1.0)
            sg = np.clip(g + spec, 0.0, 1.0)
            sb = np.clip(b + spec, 0.0, 1.0)
        elif obj.shape == "square":
            # Crisp darker inner cutout ring makes square geometry unmistakable at 32x32
            inner = (np.abs(dx) < obj.radius * 0.48) & (np.abs(dy) < obj.radius * 0.48)
            shade = np.where(inner, 0.55, 1.0).astype(np.float32)
            sr, sg, sb = r * shade, g * shade, b * shade
        else:
            # Top-to-bottom facet gradient across triangle pyramid
            shade = np.clip(1.08 - 0.06 * dy, 0.72, 1.15).astype(np.float32)
            sr = np.clip(r * shade, 0.0, 1.0)
            sg = np.clip(g * shade, 0.0, 1.0)
            sb = np.clip(b * shade, 0.0, 1.0)

        img[0] = img[0] * (1.0 - mask) + sr * mask
        img[1] = img[1] * (1.0 - mask) + sg * mask
        img[2] = img[2] * (1.0 - mask) + sb * mask

    # Physical impact glow when two objects make contact
    if collision_point is not None:
        ix, iy = collision_point
        dist = np.sqrt((_XX - ix) ** 2 + (_YY - iy) ** 2)
        ring = np.exp(-0.5 * ((dist - 2.2) / 1.1) ** 2) * 0.75
        core = np.exp(-0.5 * (dist / 1.4) ** 2) * 0.85
        spark = np.clip(ring + core, 0.0, 1.0)
        img[0] = np.clip(img[0] + 0.95 * spark, 0.0, 1.0)
        img[1] = np.clip(img[1] + 0.72 * spark, 0.0, 1.0)
        img[2] = np.clip(img[2] + 0.45 * spark, 0.0, 1.0)

    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        img = img + gen.normal(0.0, noise_std, size=img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0)


def build_answer_bank() -> List[str]:
    """Return sorted canonical bank of all natural-language answer sentences."""
    answers = set()
    # 1. Motion-to-Color & Color-to-Motion
    for c in COLORS:
        for d in DIRECTIONS:
            answers.add(f"the {c} object is moving {d}")
        answers.add(f"the {c} object is colliding")
        answers.add(f"the {c} object is stationary")
    for d in DIRECTIONS:
        answers.add(f"no object is moving {d}")

    # 2. Quadrant-to-Shape
    for q in QUADRANTS:
        for s in SHAPES:
            answers.add(f"the {s} is in {q}")
        answers.add(f"{q} is empty")

    # 3. Collision yes/no
    answers.add("yes objects are colliding")
    answers.add("no objects are not colliding")

    # 4. Scene action description (also used as continuous stream captions)
    for c in COLORS:
        for s in SHAPES:
            for d in DIRECTIONS:
                answers.add(f"the {c} {s} is moving {d}")
    answers.add("the objects are colliding")
    answers.add("all objects are stationary")

    return sorted(answers)


def build_paraphrase_bank(answer_bank: Optional[Sequence[str]] = None) -> List[str]:
    """Build unseen natural-language paraphrases for zero-shot semantic retrieval.

    Every paraphrase uses strictly in-vocabulary words arranged in surface forms
    never encountered during training, testing true semantic embedding alignment
    versus surface-order token memorization.
    """
    bank = list(answer_bank) if answer_bank is not None else build_answer_bank()
    paraphrases: List[str] = []
    for ans in bank:
        tokens = ans.split()
        if ans == "yes objects are colliding":
            paraphrases.append("colliding objects yes")
        elif ans == "no objects are not colliding":
            paraphrases.append("not colliding objects no")
        elif ans == "the objects are colliding":
            paraphrases.append("objects colliding")
        elif ans == "all objects are stationary":
            paraphrases.append("stationary objects all")
        elif ans.startswith("no object is moving "):
            d = tokens[-1]
            paraphrases.append(f"moving {d} no object")
        elif ans.endswith(" is empty"):
            q = tokens[0]
            paraphrases.append(f"empty {q}")
        elif " is in " in ans:
            # "the {s} is in {q}" -> "{q} {s}"
            s = tokens[1]
            q = tokens[-1]
            paraphrases.append(f"{q} {s}")
        elif " object is moving " in ans:
            # "the {c} object is moving {d}" -> "moving {d} {c} object"
            c = tokens[1]
            d = tokens[-1]
            paraphrases.append(f"moving {d} {c} object")
        elif " object is colliding" in ans:
            c = tokens[1]
            paraphrases.append(f"colliding {c} object")
        elif " object is stationary" in ans:
            c = tokens[1]
            paraphrases.append(f"stationary {c} object")
        elif " is moving " in ans:
            # "the {c} {s} is moving {d}" -> "moving {d} {c} {s}"
            c, s, d = tokens[1], tokens[2], tokens[-1]
            paraphrases.append(f"moving {d} {c} {s}")
        else:
            paraphrases.append(" ".join(reversed(tokens)))
    return paraphrases


class VocabTokenizer:
    """Deterministic word-level tokenizer for physical vision-language queries & answers."""

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    def __init__(self, texts: Optional[Sequence[str]] = None) -> None:
        special = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN]
        vocab_words = set()
        # Always include canonical queries & answers so vocabulary is stable across runs
        for q in self._canonical_queries():
            vocab_words.update(self._tokenize(q))
        for a in build_answer_bank():
            vocab_words.update(self._tokenize(a))
        if texts is not None:
            for t in texts:
                vocab_words.update(self._tokenize(t))

        self.itos: List[str] = special + sorted(vocab_words)
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id: int = self.stoi[self.PAD_TOKEN]
        self.bos_id: int = self.stoi[self.BOS_TOKEN]
        self.eos_id: int = self.stoi[self.EOS_TOKEN]
        self.unk_id: int = self.stoi[self.UNK_TOKEN]

    @staticmethod
    def _canonical_queries() -> List[str]:
        queries = [
            "Are objects colliding?",
            "Describe the scene action",
        ]
        for d in DIRECTIONS:
            queries.append(f"What color is moving {d}?")
        for q in QUADRANTS:
            queries.append(f"Which shape is in {q}?")
        for c in COLORS:
            queries.append(f"How is the {c} object moving?")
        return queries

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        cleaned = text.lower().replace("?", "").replace(".", "").replace(",", "")
        return [tok for tok in cleaned.strip().split() if tok]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(
        self,
        text: str,
        max_len: int = 10,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in self._tokenize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        if len(ids) > max_len:
            ids = ids[:max_len]
        if len(ids) < max_len:
            ids = ids + [self.pad_id] * (max_len - len(ids))
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        tokens: List[str] = []
        for idx in ids:
            i = int(idx)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            if 0 <= i < len(self.itos):
                tokens.append(self.itos[i])
        return " ".join(tokens)


def _quadrant_center_sample(quadrant: str, rng: np.random.Generator) -> Tuple[float, float]:
    """Sample a safe (x, y) position strictly inside a quadrant."""
    if quadrant == "top-left":
        return float(rng.uniform(6.5, 11.5)), float(rng.uniform(6.5, 11.5))
    if quadrant == "top-right":
        return float(rng.uniform(20.5, 25.5)), float(rng.uniform(6.5, 11.5))
    if quadrant == "bottom-left":
        return float(rng.uniform(6.5, 11.5)), float(rng.uniform(20.5, 25.5))
    if quadrant == "bottom-right":
        return float(rng.uniform(20.5, 25.5)), float(rng.uniform(20.5, 25.5))
    raise ValueError(f"Unknown quadrant: {quadrant}")


def sample_physical_scene(
    rng: np.random.Generator,
    event_mode: Optional[str] = None,
    noise_std: float = 0.01,
) -> Tuple[np.ndarray, List[SceneObject], List[SceneObject], str]:
    """Generate a single 2-frame physical scene clip and object states.

    Returns:
        clip: (2, 3, 32, 32) float32 array in [0, 1]
        objs_t0: objects at frame 0
        objs_t1: objects at frame 1
        scene_caption: canonical scene-action caption string
    """
    n_objs = int(rng.integers(2, 4))  # 2 or 3 objects
    colors = list(rng.choice(COLORS, size=n_objs, replace=False))
    shapes = list(rng.choice(SHAPES, size=n_objs, replace=False))
    quads = list(rng.choice(QUADRANTS, size=n_objs, replace=False))

    if event_mode is None:
        # Balanced sampling across moving (4 dirs), colliding, stationary
        event_mode = str(
            rng.choice(
                ["left", "right", "up", "down", "colliding", "stationary"],
                p=[0.17, 0.17, 0.17, 0.17, 0.18, 0.14],
            )
        )

    objs_t0: List[SceneObject] = []
    objs_t1: List[SceneObject] = []
    collision_point: Optional[Tuple[float, float]] = None

    if event_mode in DIRECTIONS:
        dx_u, dy_u = DIRECTION_VECTORS[event_mode]
        speed = float(rng.uniform(1.5, 3.0))

        # Place active moving object in a quadrant where it has plenty of room to move
        valid_quads = list(QUADRANTS)
        if event_mode == "left":
            valid_quads = ["top-right", "bottom-right", "top-left", "bottom-left"]
        elif event_mode == "right":
            valid_quads = ["top-left", "bottom-left", "top-right", "bottom-right"]
        q0 = str(rng.choice(valid_quads))
        other_quads = [q for q in QUADRANTS if q != q0]
        rng.shuffle(other_quads)
        chosen_quads = [q0] + other_quads[: n_objs - 1]

        x0, y0 = _quadrant_center_sample(chosen_quads[0], rng)
        # Ensure active object stays comfortably within canvas bounds
        x0 = float(np.clip(x0, 5.5 - min(0.0, dx_u * speed), 26.5 - max(0.0, dx_u * speed)))
        y0 = float(np.clip(y0, 5.5 - min(0.0, dy_u * speed), 26.5 - max(0.0, dy_u * speed)))
        x1 = float(np.clip(x0 + dx_u * speed, 4.5, 27.5))
        y1 = float(np.clip(y0 + dy_u * speed, 4.5, 27.5))

        motion_label = f"moving {event_mode}"
        objs_t0.append(SceneObject(colors[0], shapes[0], x0, y0, motion=motion_label))
        objs_t1.append(SceneObject(colors[0], shapes[0], x1, y1, motion=motion_label))

        for i in range(1, n_objs):
            sx, sy = _quadrant_center_sample(chosen_quads[i], rng)
            # Avoid accidental proximity to moving object
            if np.hypot(sx - x1, sy - y1) < 8.0:
                sx = 25.0 if x1 < 16.0 else 7.0
                sy = 25.0 if y1 < 16.0 else 7.0
            objs_t0.append(SceneObject(colors[i], shapes[i], sx, sy, motion="stationary"))
            objs_t1.append(SceneObject(colors[i], shapes[i], sx, sy, motion="stationary"))

        scene_caption = f"the {colors[0]} {shapes[0]} is moving {event_mode}"

    elif event_mode == "colliding":
        # Two objects approach along an axis or diagonal and collide near midpoint
        cx = float(rng.uniform(11.0, 21.0))
        cy = float(rng.uniform(11.0, 21.0))
        angle = float(rng.uniform(0.0, np.pi))
        ux, uy = float(np.cos(angle)), float(np.sin(angle))
        sep0 = float(rng.uniform(4.8, 5.8))  # total initial distance ~10-11.5 px
        sep1 = float(rng.uniform(1.9, 2.5))  # total contact distance ~3.8-5.0 px

        ax0, ay0 = cx - ux * sep0, cy - uy * sep0
        bx0, by0 = cx + ux * sep0, cy + uy * sep0
        ax1, ay1 = cx - ux * sep1, cy - uy * sep1
        bx1, by1 = cx + ux * sep1, cy + uy * sep1

        objs_t0.append(SceneObject(colors[0], shapes[0], ax0, ay0, motion="colliding"))
        objs_t1.append(SceneObject(colors[0], shapes[0], ax1, ay1, motion="colliding"))
        objs_t0.append(SceneObject(colors[1], shapes[1], bx0, by0, motion="colliding"))
        objs_t1.append(SceneObject(colors[1], shapes[1], bx1, by1, motion="colliding"))
        collision_point = (cx, cy)

        if n_objs == 3:
            # Put 3rd object in a far corner away from collision
            occupied_q = {get_quadrant(ax0, ay0), get_quadrant(bx0, by0)}
            free_q = [q for q in QUADRANTS if q not in occupied_q]
            q3 = str(rng.choice(free_q)) if free_q else str(rng.choice(QUADRANTS))
            sx, sy = _quadrant_center_sample(q3, rng)
            objs_t0.append(SceneObject(colors[2], shapes[2], sx, sy, motion="stationary"))
            objs_t1.append(SceneObject(colors[2], shapes[2], sx, sy, motion="stationary"))

        scene_caption = "the objects are colliding"

    else:  # stationary
        for i in range(n_objs):
            sx, sy = _quadrant_center_sample(quads[i], rng)
            objs_t0.append(SceneObject(colors[i], shapes[i], sx, sy, motion="stationary"))
            objs_t1.append(SceneObject(colors[i], shapes[i], sx, sy, motion="stationary"))
        scene_caption = "all objects are stationary"

    f0 = render_frame(objs_t0, collision_point=None, noise_std=noise_std, rng=rng)
    f1 = render_frame(objs_t1, collision_point=collision_point, noise_std=noise_std, rng=rng)
    clip = np.stack([f0, f1], axis=0)
    return clip, objs_t0, objs_t1, scene_caption


def sample_query_and_answer(
    objs_t0: Sequence[SceneObject],
    scene_caption: str,
    rng: np.random.Generator,
    query_type: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Sample an unambiguous vision-language query and canonical answer for a scene."""
    if query_type is None:
        query_type = str(
            rng.choice(
                [
                    "motion_to_color",
                    "quadrant_to_shape",
                    "collision",
                    "color_to_motion",
                    "scene_action",
                ],
                p=[0.18, 0.20, 0.14, 0.20, 0.28],
            )
        )

    if query_type == "scene_action":
        return "Describe the scene action", scene_caption, "scene_action"

    if query_type == "collision":
        is_colliding = any(o.motion == "colliding" for o in objs_t0)
        ans = "yes objects are colliding" if is_colliding else "no objects are not colliding"
        return "Are objects colliding?", ans, "collision"

    if query_type == "color_to_motion":
        # Prefer active objects 65% of the time so answers cover all 6 motions evenly
        active = [o for o in objs_t0 if o.motion != "stationary"]
        if active and rng.random() < 0.65:
            target = active[int(rng.integers(0, len(active)))]
        else:
            target = objs_t0[int(rng.integers(0, len(objs_t0)))]
        q = f"How is the {target.color} object moving?"
        a = f"the {target.color} object is {target.motion}"
        return q, a, "color_to_motion"

    if query_type == "motion_to_color":
        moving_objs = [o for o in objs_t0 if o.motion.startswith("moving ")]
        if moving_objs and rng.random() < 0.80:
            target = moving_objs[0]
            d = target.motion.split()[-1]
            return f"What color is moving {d}?", f"the {target.color} object is moving {d}", "motion_to_color"
        # Negative query: direction with no moving object
        active_dirs = {o.motion.split()[-1] for o in moving_objs}
        other_dirs = [d for d in DIRECTIONS if d not in active_dirs]
        d = str(rng.choice(other_dirs))
        return f"What color is moving {d}?", f"no object is moving {d}", "motion_to_color"

    if query_type == "quadrant_to_shape":
        # Map quadrants with strictly 1 object (avoid collision overlap ambiguity)
        quad_map: Dict[str, List[SceneObject]] = {q: [] for q in QUADRANTS}
        for o in objs_t0:
            quad_map[get_quadrant(o.x, o.y)].append(o)
        single_quads = [q for q, lst in quad_map.items() if len(lst) == 1]
        empty_quads = [q for q, lst in quad_map.items() if len(lst) == 0]
        if single_quads and (not empty_quads or rng.random() < 0.78):
            q_name = str(rng.choice(single_quads))
            obj = quad_map[q_name][0]
            return f"Which shape is in {q_name}?", f"the {obj.shape} is in {q_name}", "quadrant_to_shape"
        if empty_quads:
            q_name = str(rng.choice(empty_quads))
            return f"Which shape is in {q_name}?", f"{q_name} is empty", "quadrant_to_shape"
        # Fallback
        return "Describe the scene action", scene_caption, "scene_action"

    raise ValueError(f"Unknown query_type: {query_type}")


def generate_video_stream(
    seed: int = 0,
    num_frames: int = 60,
    noise_std: float = 0.008,
    answer_to_id: Optional[Dict[str, int]] = None,
) -> VideoStream:
    """Generate a continuous 2-object physical video stream with sparse event transitions.

    The scene evolves smoothly frame-by-frame across 5 distinct physical regimes
    (e.g., steady directional motion, direction turn, collision contact, momentum
    transfer, rest). Pixels change on every frame during motion, while semantic
    captions only change at true physical event boundaries.
    """
    rng = np.random.default_rng(seed)
    a2i = answer_to_id if answer_to_id is not None else {a: i for i, a in enumerate(build_answer_bank())}

    colors = list(rng.choice(COLORS, size=2, replace=False))
    shapes = list(rng.choice(SHAPES, size=2, replace=False))

    # Build 5 segment schedule summing to (num_frames - 1) transitions
    n_steps = num_frames - 1
    seg_lengths = [12, 11, 10, 12, n_steps - 45]
    if seg_lengths[-1] < 8:
        base = n_steps // 5
        seg_lengths = [base, base, base, base, n_steps - 4 * base]

    # Segment plan:
    # 0: obj 0 moves right across top
    # 1: obj 0 moves down along right side (or obj 1 moves up)
    # 2: obj 0 & obj 1 collide near center
    # 3: obj 1 moves left across bottom
    # 4: all objects stationary
    # Randomize initial horizontal/vertical polarity so streams are diverse
    flip_h = bool(rng.integers(0, 2))
    flip_v = bool(rng.integers(0, 2))

    dir0 = "left" if flip_h else "right"
    dir1 = "up" if flip_v else "down"
    dir3 = "right" if flip_h else "left"

    # Initial positions chosen so each segment flows continuously from the previous
    # without teleportation or premature wall clamping while staying strictly inside [4.5, 27.5].
    speed = 1.65
    x0 = 26.0 if flip_h else 6.0
    y0 = 24.5 if flip_v else 7.5
    # Object 1 waits near the destination corner of segment 1 so segment 2 collides naturally
    x1 = 6.5 if flip_h else 25.5
    y1 = 7.5 if flip_v else 24.5

    frames: List[np.ndarray] = []
    captions: List[str] = []

    objs = [
        SceneObject(colors[0], shapes[0], x0, y0, motion=f"moving {dir0}"),
        SceneObject(colors[1], shapes[1], x1, y1, motion="stationary"),
    ]
    frames.append(render_frame(objs, collision_point=None, noise_std=noise_std, rng=rng))

    segment_specs = [
        ("move0", dir0, seg_lengths[0]),
        ("move0", dir1, seg_lengths[1]),
        ("collide", "colliding", seg_lengths[2]),
        ("move1", dir3, seg_lengths[3]),
        ("stationary", "stationary", seg_lengths[4]),
    ]

    cx, cy = x1, y1
    for mode, param, length in segment_specs:
        if mode == "collide":
            # Collide right near where object 0 meets object 1
            cx = float(np.clip(0.5 * (x0 + x1), 8.5, 23.5))
            cy = float(np.clip(0.5 * (y0 + y1), 8.5, 23.5))
            if dir3 == "left":
                cx = max(cx, 21.5)
            else:
                cx = min(cx, 10.5)
        elif mode == "move1":
            # Object 0 settles nearby while Object 1 rebounds along dir3 with full runway
            x0 = float(np.clip(cx + (2.5 if dir3 == "left" else -2.5), 5.0, 27.0))
            y0 = float(np.clip(cy + (-5.5 if cy > 16.0 else 5.5), 5.5, 26.5))
            x1 = float(np.clip(cx + (4.0 if dir3 == "left" else -4.0), 5.5, 26.5))
            y1 = float(np.clip(cy, 6.0, 26.0))

        for step in range(length):
            collision_pt: Optional[Tuple[float, float]] = None
            if mode == "move0":
                dx, dy = DIRECTION_VECTORS[param]
                x0 = float(np.clip(x0 + dx * speed, 4.5, 27.5))
                y0 = float(np.clip(y0 + dy * speed, 4.5, 27.5))
                objs = [
                    SceneObject(colors[0], shapes[0], x0, y0, motion=f"moving {param}"),
                    SceneObject(colors[1], shapes[1], x1, y1, motion="stationary"),
                ]
                caption = f"the {colors[0]} {shapes[0]} is moving {param}"
            elif mode == "move1":
                dx, dy = DIRECTION_VECTORS[param]
                x1 = float(np.clip(x1 + dx * speed, 4.5, 27.5))
                y1 = float(np.clip(y1 + dy * speed, 4.5, 27.5))
                objs = [
                    SceneObject(colors[0], shapes[0], x0, y0, motion="stationary"),
                    SceneObject(colors[1], shapes[1], x1, y1, motion=f"moving {param}"),
                ]
                caption = f"the {colors[1]} {shapes[1]} is moving {param}"
            elif mode == "collide":
                # Elastic impact oscillation around (cx, cy) with visible contact
                phase = step % 2
                sep = 2.1 if phase == 0 else 4.2
                angle = 0.35 + 0.14 * step
                ux, uy = float(np.cos(angle)), float(np.sin(angle))
                x0, y0 = cx - ux * sep, cy - uy * sep
                x1, y1 = cx + ux * sep, cy + uy * sep
                collision_pt = (cx, cy)
                objs = [
                    SceneObject(colors[0], shapes[0], x0, y0, motion="colliding"),
                    SceneObject(colors[1], shapes[1], x1, y1, motion="colliding"),
                ]
                caption = "the objects are colliding"
            else:
                objs = [
                    SceneObject(colors[0], shapes[0], x0, y0, motion="stationary"),
                    SceneObject(colors[1], shapes[1], x1, y1, motion="stationary"),
                ]
                caption = "all objects are stationary"

            frames.append(render_frame(objs, collision_point=collision_pt, noise_std=noise_std, rng=rng))
            captions.append(caption)

    frames_arr = np.stack(frames, axis=0)  # (T, 3, 32, 32)
    clips_arr = np.stack([frames_arr[:-1], frames_arr[1:]], axis=1)  # (T-1, 2, 3, 32, 32)
    pixel_diffs = np.linalg.norm(
        (frames_arr[1:] - frames_arr[:-1]).reshape(len(captions), -1),
        axis=1,
    ).astype(np.float32)

    event_boundaries = [t for t in range(1, len(captions)) if captions[t] != captions[t - 1]]
    caption_ids = [a2i[c] for c in captions]

    return VideoStream(
        frames=frames_arr,
        clips=clips_arr,
        query="Describe the scene action",
        captions=captions,
        caption_ids=caption_ids,
        event_boundaries=event_boundaries,
        pixel_diffs=pixel_diffs,
    )


class PhysicalVQADataset(Dataset):
    """In-memory deterministic PyTorch dataset of 2-frame physical VQA examples."""

    def __init__(
        self,
        num_samples: int,
        seed: int = 42,
        tokenizer: Optional[VocabTokenizer] = None,
        answer_bank: Optional[List[str]] = None,
        max_query_len: int = 8,
        max_answer_len: int = 10,
        noise_std: float = 0.01,
        include_stream_clips: int = 0,
    ) -> None:
        super().__init__()
        self.answer_bank: List[str] = answer_bank if answer_bank is not None else build_answer_bank()
        self.answer_to_id: Dict[str, int] = {a: i for i, a in enumerate(self.answer_bank)}
        self.tokenizer: VocabTokenizer = tokenizer if tokenizer is not None else VocabTokenizer()
        self.max_query_len = max_query_len
        self.max_answer_len = max_answer_len

        rng = np.random.default_rng(seed)
        clips_list: List[np.ndarray] = []
        q_tokens_list: List[List[int]] = []
        a_tokens_list: List[List[int]] = []
        a_dec_in_list: List[List[int]] = []
        a_dec_tgt_list: List[List[int]] = []
        answer_ids_list: List[int] = []
        query_types_list: List[str] = []
        queries_raw: List[str] = []
        answers_raw: List[str] = []

        n_scene_samples = max(0, num_samples - include_stream_clips)
        for _ in range(n_scene_samples):
            clip, objs_t0, _, scene_caption = sample_physical_scene(rng, noise_std=noise_std)
            query, answer, qtype = sample_query_and_answer(objs_t0, scene_caption, rng)
            self._append_sample(
                clip,
                query,
                answer,
                qtype,
                clips_list,
                q_tokens_list,
                a_tokens_list,
                a_dec_in_list,
                a_dec_tgt_list,
                answer_ids_list,
                query_types_list,
                queries_raw,
                answers_raw,
            )

        # Optionally include sliding clips from continuous streams to eliminate domain gap
        if include_stream_clips > 0:
            added = 0
            stream_idx = 0
            while added < include_stream_clips:
                stream = generate_video_stream(
                    seed=seed * 1009 + 77 + stream_idx,
                    num_frames=40,
                    noise_std=noise_std,
                    answer_to_id=self.answer_to_id,
                )
                stream_idx += 1
                indices = rng.permutation(len(stream.captions))
                for idx in indices:
                    if added >= include_stream_clips:
                        break
                    self._append_sample(
                        stream.clips[idx],
                        stream.query,
                        stream.captions[idx],
                        "scene_action",
                        clips_list,
                        q_tokens_list,
                        a_tokens_list,
                        a_dec_in_list,
                        a_dec_tgt_list,
                        answer_ids_list,
                        query_types_list,
                        queries_raw,
                        answers_raw,
                    )
                    added += 1

        self.clips = torch.from_numpy(np.stack(clips_list, axis=0)).float()
        self.query_tokens = torch.tensor(q_tokens_list, dtype=torch.long)
        self.answer_tokens = torch.tensor(a_tokens_list, dtype=torch.long)
        self.dec_input_tokens = torch.tensor(a_dec_in_list, dtype=torch.long)
        self.dec_target_tokens = torch.tensor(a_dec_tgt_list, dtype=torch.long)
        self.answer_ids = torch.tensor(answer_ids_list, dtype=torch.long)
        self.query_types = query_types_list
        self.queries_raw = queries_raw
        self.answers_raw = answers_raw

    def _append_sample(
        self,
        clip: np.ndarray,
        query: str,
        answer: str,
        qtype: str,
        clips_list: List[np.ndarray],
        q_tokens_list: List[List[int]],
        a_tokens_list: List[List[int]],
        a_dec_in_list: List[List[int]],
        a_dec_tgt_list: List[List[int]],
        answer_ids_list: List[int],
        query_types_list: List[str],
        queries_raw: List[str],
        answers_raw: List[str],
    ) -> None:
        clips_list.append(clip)
        q_tokens_list.append(self.tokenizer.encode(query, max_len=self.max_query_len))
        a_tokens_list.append(self.tokenizer.encode(answer, max_len=self.max_answer_len))
        # Decoder teacher-forcing sequences: <bos> w1 ... wn <pad> -> w1 ... wn <eos> <pad>
        raw_ids = self.tokenizer.encode(answer, max_len=self.max_answer_len - 1, add_bos=False, add_eos=False)
        # Strip trailing pads to insert eos cleanly
        non_pad = [t for t in raw_ids if t != self.tokenizer.pad_id]
        dec_in = [self.tokenizer.bos_id] + non_pad
        dec_tgt = non_pad + [self.tokenizer.eos_id]
        dec_in = dec_in[: self.max_answer_len] + [self.tokenizer.pad_id] * max(0, self.max_answer_len - len(dec_in))
        dec_tgt = dec_tgt[: self.max_answer_len] + [self.tokenizer.pad_id] * max(0, self.max_answer_len - len(dec_tgt))
        a_dec_in_list.append(dec_in)
        a_dec_tgt_list.append(dec_tgt)
        answer_ids_list.append(self.answer_to_id[answer])
        query_types_list.append(qtype)
        queries_raw.append(query)
        answers_raw.append(answer)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "clip": self.clips[idx],
            "query_tokens": self.query_tokens[idx],
            "answer_tokens": self.answer_tokens[idx],
            "dec_input_tokens": self.dec_input_tokens[idx],
            "dec_target_tokens": self.dec_target_tokens[idx],
            "answer_id": self.answer_ids[idx],
        }
