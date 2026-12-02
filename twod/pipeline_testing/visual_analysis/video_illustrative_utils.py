"""Illustrative videos shared by the twod and the temporal pipeline.

Each video shows, for one acquisition:
    - the echo frames with the predicted landmarks
    - a side panel with the predicted (auto) and manual clinical indices
    - the ECG below, with a cursor on the current frame, the detected R-peaks
      and the end-diastole (ED) / end-systole (ES) frame of every heartbeat

The ED/ES frames are the ones the index calculation actually used: they come
from the `beats` that indices_from_coordinates reports while the pipeline's
own inference runs (see record_index_calculation). Skipped heartbeats are
drawn in grey.
"""

import os
from contextlib import contextmanager

import cv2
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from twod.pipeline_testing.auto_idx_calculation import indices_prediction

# (row label, unit, column in the predictions / manual Excel)
TABLE_ROWS = [
    ("RVEDA", "cm²", "rvad"),
    ("RVESA", "cm²", "rvas"),
    ("RVFAC", "%", "rvfac"),
    ("TAPSEfw", "mm", "tapsefw"),
    ("RV Strain (fw)", "%", "rvlsffw"),
    ("RVLSF", "%", "rvlsfmid"),
    ("RV Strain (global)", "%", "rvlsfglobal"),
]

# same order as the 17 values returned by indices_from_coordinates
INDEX_COLUMNS = [
    "tapsefw",
    "tapsesep",
    "rvfac",
    "rvad",
    "rvas",
    "rvldfw",
    "rvldsep",
    "rvlsfw",
    "rvlssep",
    "tadd",
    "tasd",
    "rvldmid",
    "rvlsmid",
    "rvlsffw",
    "rvlsfglobal",
    "rvlsfsep",
    "rvlsfmid",
]

# BGR colours
LANDMARK_COLORS = [(0, 0, 255), (0, 255, 0), (255, 128, 0)]  # fw, septum, apex
ED_COLOR = (255, 170, 60)  # blue
ES_COLOR = (60, 200, 255)  # orange
ECG_COLOR = (80, 220, 80)
R_PEAK_COLOR = (90, 90, 90)
SKIPPED_COLOR = (130, 130, 130)
CURSOR_COLOR = (255, 255, 255)


# ---------------------------------------------------------------------------
# recording what the index calculation used
# ---------------------------------------------------------------------------


@contextmanager
def record_index_calculation(*modules_using_indices_from_coordinates):
    """Record what indices_from_coordinates used, while the pipeline's own
    inference runs.

    The pipelines call indices_from_coordinates deep inside their inference
    functions, so it is wrapped for the duration of the block (also in the
    modules passed as arguments, which imported it by name). Every call stores
    in the yielded dict:
        coords, images_times, ecg, ecg_times: the inputs of the calculation
        beats: one dict per R-peak (see indices_from_coordinates)
        result: what indices_from_coordinates returned (missing if it raised)
    The calculation itself is unchanged.
    """
    record = {}
    orig_indices = indices_prediction.indices_from_coordinates

    def indices(coordinates_array, images_times, ecg, ecg_times, *args, **kwargs):
        record.clear()
        # copy: indices_from_coordinates rescales the array in place to metres
        record["coords"] = np.array(coordinates_array, dtype=float, copy=True)
        record["images_times"] = np.asarray(images_times)
        record["ecg"] = np.asarray(ecg)
        record["ecg_times"] = np.asarray(ecg_times)
        record["beats"] = []
        result = orig_indices(
            coordinates_array,
            images_times,
            ecg,
            ecg_times,
            *args,
            beats=record["beats"],
            **kwargs,
        )
        record["result"] = result
        return result

    patched = [indices_prediction, *modules_using_indices_from_coordinates]
    for module in patched:
        module.indices_from_coordinates = indices
    try:
        yield record
    finally:
        for module in patched:
            module.indices_from_coordinates = orig_indices


def ed_es_frames(record, used=True):
    """ED and ES frames of the heartbeats that were used (or skipped)."""
    beats = [b for b in record["beats"] if b["used"] == used]
    ed = np.asarray([b["ed"] for b in beats], dtype=int)
    es = np.asarray([b["es"] for b in beats if b["es"] is not None], dtype=int)
    return ed, es


def run_recorded(predict, *modules_using_indices_from_coordinates):
    """Run predict() (the pipeline's inference for one file) while recording.

    If the index calculation fails (e.g. no usable heartbeat), the video can
    still be made from the recorded landmarks: the auto values are then empty.
    Returns (record, auto values dict).
    """
    with record_index_calculation(*modules_using_indices_from_coordinates) as record:
        try:
            predict()
        except Exception as e:
            if "beats" not in record:  # failed before the index calculation
                raise
            print(f"Index calculation failed ({e}); video without auto values")
    record = dict(record)
    auto = indices_from_result(record["result"]) if "result" in record else {}
    return record, auto


def indices_from_result(result):
    """The 17 indices from what indices_from_coordinates returned, as a dict."""
    values = result[2] if isinstance(result, tuple) else result
    return dict(zip(INDEX_COLUMNS, np.asarray(values, dtype=float)))


# ---------------------------------------------------------------------------
# manual values
# ---------------------------------------------------------------------------


def load_manual(manual_excel):
    """Manual measurements indexed by the numeric patient id."""
    df = pd.read_excel(manual_excel)
    df = df[df["id"].notna()].copy()
    df["id"] = df["id"].astype(str).str.extract(r"(\d+)")[0]
    df = df[df["id"].notna()]
    df["id"] = df["id"].astype(int)
    return df.drop_duplicates("id").set_index("id")


def table_values(auto, manual_row):
    """(label, auto, manual) for each row of the side panel; NaN if missing."""
    rows = []
    for label, unit, column in TABLE_ROWS:
        manual = np.nan
        if manual_row is not None and column in manual_row.index:
            manual = pd.to_numeric(manual_row[column], errors="coerce")
        rows.append((f"{label} ({unit})", auto.get(column, np.nan), manual))
    return rows


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------


def _font(size):
    return ImageFont.truetype(font_manager.findfont("Arial"), size)


def _fmt(value, sign=False):
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:+.1f}" if sign else f"{value:.1f}"


def draw_table(canvas, x0, y0, width, height, rows, font_size=27):
    """Draw the Index / Auto / Manual / Bias table on a BGR canvas (in place)."""
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _font(font_size)

    # the index name column is wider than the number columns
    col_widths = [int(width * 0.4)] + [int(width * 0.2)] * 3
    col_x = np.concatenate([[0], np.cumsum(col_widths)]) + x0
    row_height = int(height / (len(rows) + 2))

    def write_row(y, cells, bg):
        draw.rectangle([x0, y, x0 + sum(col_widths), y + row_height], fill=bg)
        for i, text in enumerate(cells):
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x = col_x[i] + (col_widths[i] - text_w) / 2
            draw.text(
                (x, y + (row_height - text_h) / 2), text, font=font, fill="white"
            )

    write_row(y0, ["Index", "Auto", "Manual", "Bias"], (40, 40, 40))
    for j, (label, auto, manual) in enumerate(rows):
        bias = auto - manual if np.isfinite(auto) and np.isfinite(manual) else np.nan
        write_row(
            y0 + (j + 1) * row_height,
            [label, _fmt(auto), _fmt(manual), _fmt(bias, sign=True)],
            (20, 20, 20) if j % 2 == 0 else (0, 0, 0),
        )

    canvas[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _put_label(img, text, x, y, color, scale=0.6):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


class EcgStrip:
    """ECG of the whole acquisition, with R-peaks and ED/ES markers.

    The static strip is drawn once; frame(i) adds the cursor for image frame i.
    """

    def __init__(self, width, height, record, ed, es, margin=40):
        self.width, self.height, self.margin = width, height, margin
        images_times = record["images_times"]
        self.t0, self.t1 = images_times[0], images_times[-1]
        self.images_times = images_times

        strip = np.zeros((height, width, 3), dtype=np.uint8)
        top, bottom = 30, height - 15  # room for the ED/ES labels

        # ECG trace, restricted to the time span of the images
        ecg, ecg_times = record["ecg"].astype(float), record["ecg_times"]
        inside = (ecg_times >= self.t0) & (ecg_times <= self.t1)
        if inside.sum() > 1:
            ecg, ecg_times = ecg[inside], ecg_times[inside]
            lo, hi = np.percentile(ecg, [0.5, 99.5])
            ecg_y = bottom - (np.clip(ecg, lo, hi) - lo) / max(hi - lo, 1e-9) * (
                bottom - top
            )
            points = np.stack([self.x(ecg_times), ecg_y], axis=1).astype(np.int32)
            cv2.polylines(strip, [points], False, ECG_COLOR, 2, cv2.LINE_AA)

        for beat in record["beats"]:
            t = record["ecg_times"][beat["r_peak"]]
            if self.t0 <= t <= self.t1:
                x = int(self.x(t))
                cv2.line(strip, (x, bottom), (x, bottom + 10), R_PEAK_COLOR, 2)

        # skipped heartbeats: grey ED (and ES, if computed) with the reason
        skipped_ed, skipped_es = ed_es_frames(record, used=False)
        for f in skipped_es:
            x = int(self.x(images_times[f]))
            cv2.line(strip, (x, top), (x, bottom), SKIPPED_COLOR, 1)
        for beat in record["beats"]:
            if not beat["used"]:
                x = int(self.x(images_times[beat["ed"]]))
                cv2.line(strip, (x, top), (x, bottom), SKIPPED_COLOR, 1)
                _put_label(strip, "skipped", x + 4, top + 14, SKIPPED_COLOR, 0.45)

        for frames, color, name in ((ed, ED_COLOR, "ED"), (es, ES_COLOR, "ES")):
            for f in frames:
                x = int(self.x(images_times[f]))
                cv2.line(strip, (x, top), (x, bottom), color, 2)
                _put_label(strip, name, x - 12, top - 8, color)

        _put_label(strip, "ECG", 5, top - 8, (200, 200, 200))
        self.strip = strip

    def x(self, t):
        span = max(self.t1 - self.t0, 1e-9)
        return self.margin + (np.asarray(t) - self.t0) / span * (
            self.width - 2 * self.margin
        )

    def frame(self, i):
        strip = self.strip.copy()
        x = int(self.x(self.images_times[i]))
        cv2.line(strip, (x, 0), (x, self.height), CURSOR_COLOR, 1)
        return strip


def to_bgr(image):
    """Grayscale image in [0, 1] (or any range) -> uint8 BGR."""
    image = np.asarray(image, dtype=float)
    image = image - image.min()
    image = image / max(image.max(), 1e-9)
    return cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def create_video(
    images,
    record,
    table_rows,
    output_path,
    title=None,
    scale=2.0,
    panel_width=800,
    ecg_height=220,
    loops=3,
):
    """Write the illustrative video of one acquisition.

    images: [T, H, W] the frames the landmarks were predicted on
    record: filled by record_index_calculation while running the inference
    table_rows: from table_values
    """
    coords = record["coords"]
    if len(images) != len(coords):
        raise ValueError(f"{len(images)} images but {len(coords)} coordinates")

    ed, es = ed_es_frames(record)
    ed_set, es_set = set(ed.tolist()), set(es.tolist())

    h, w = images.shape[1:]
    h2, w2 = int(h * scale), int(w * scale)
    width, height = w2 + panel_width, h2 + ecg_height

    # static part: the side panel
    background = np.zeros((height, width, 3), dtype=np.uint8)
    draw_table(background, w2, 70, panel_width, h2 - 70, table_rows)
    if title:
        _put_label(background, title, w2 + 15, 40, (255, 255, 255), scale=0.9)

    ecg = EcgStrip(width, ecg_height, record, ed, es)

    images_times = record["images_times"]
    fps = 1 / (images_times[1] - images_times[0])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    for _ in range(loops):
        for i, image in enumerate(images):
            frame = background.copy()
            echo = cv2.resize(to_bgr(image), (w2, h2), interpolation=cv2.INTER_CUBIC)

            for j, (x, y) in enumerate(coords[i]):
                if np.isfinite(x) and np.isfinite(y):
                    center = (int(round(x * scale)), int(round(y * scale)))
                    cv2.circle(echo, center, 6, LANDMARK_COLORS[j], -1, cv2.LINE_AA)

            phase = "ED" if i in ed_set else "ES" if i in es_set else None
            if phase:
                color = ED_COLOR if phase == "ED" else ES_COLOR
                cv2.rectangle(echo, (0, 0), (w2 - 1, h2 - 1), color, 6)
                _put_label(echo, phase, 15, 40, color, scale=1.2)
            _put_label(echo, f"frame {i}", 15, h2 - 15, (200, 200, 200))

            frame[:h2, :w2] = echo
            frame[h2:] = ecg.frame(i)
            out.write(frame)

    out.release()
    print(f"Video saved to {output_path} ({len(ed)} heartbeats)")
