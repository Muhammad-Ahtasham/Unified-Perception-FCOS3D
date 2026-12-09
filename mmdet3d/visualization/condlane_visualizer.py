from __future__ import annotations
import os
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple, Optional

import cv2
import numpy as np
from mmdet3d.utils.swm_shared_tmp import read_kv  # reads shared joint save path

# -----------------------------
# Colors & constants
# -----------------------------
COLORS = [
    (255, 255, 0), (255, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255),
    (128, 255, 0), (255, 128, 0), (128, 0, 255), (255, 0, 128), (0, 128, 255),
    (0, 255, 128), (128, 255, 255), (255, 128, 255), (255, 255, 128),
    (60, 180, 0), (180, 60, 0), (0, 60, 180), (0, 180, 60), (60, 0, 180),
    (180, 0, 60), (255, 0, 0), (0, 255, 0), (0, 0, 255)
]
GT_COLOR = (255, 255, 255)   # white for ground truth
ROI_COLOR = (255, 0, 255)    # magenta
POINT_COLOR = (0, 0, 255)    # red

@dataclass
class RenderItem:
    image_abs_path: str
    preds: List[Dict[str, Any]]
    gts: List[Dict[str, Any]]

class CondLaneVisualizer:
    def __init__(self,
                 draw_roi: bool = True,
                 draw_points: bool = False,
                 resize_if_h_gt: Optional[int] = 1080,
                 jpg_quality: int = 90) -> None:
        self.draw_roi = draw_roi
        self.draw_points = draw_points
        self.resize_if_h_gt = resize_if_h_gt
        self.jpg_quality = jpg_quality

    # ---- Public API ----
    def process_items(self, items: Iterable[RenderItem], outdir: str,
                      workers: int = 4) -> None:
        os.makedirs(outdir, exist_ok=True)
        items = list(items)
        if workers <= 1:
            for it in items:
                self._render_one(it, outdir)
            return
        from multiprocessing import Pool
        with Pool(workers) as pool:
            pool.starmap(self._render_one, [(it, outdir) for it in items])

    def process_jsonl(self,
                      result_files: List[str],
                      outdir: str,
                      workers: int = 1,
                      max_items: Optional[int] = None) -> None:
        """Process one or more JSONL result files and render images.

        Args:
            result_files: list of JSONL files (runner_result.txt, ground_truth.txt).
            outdir: output directory (taken from shared joint save path if set).
            workers: multiprocessing workers.
            max_items: render first N images only.
        """
        # Always use shared path from read_kv
        joint_root_raw = read_kv("vis", "joint_save_path", None)
        joint_root = None
        if joint_root_raw:
            joint_root = joint_root_raw if os.path.isdir(joint_root_raw) else os.path.dirname(joint_root_raw)
            # print(f"[joint-mono] Using shared image prefix: {joint_root}")

        data = group_lines_by_image(result_files, override_prefix=joint_root)
        items: List[RenderItem] = []
        for img_path, rec in data.items():
            items.append(RenderItem(
                image_abs_path=img_path,
                preds=rec.get('pred', []),
                gts=rec.get('gt', [])
            ))
        if max_items is not None:
            items = items[:max_items]
        self.process_items(items, outdir, workers)

    # ---- Internal helpers ----
    def _render_one(self, it: RenderItem, outdir: str) -> None:
        img = cv2.imread(it.image_abs_path)
        if img is None:
            print(f"[joint-mono] WARN: image not found -> {it.image_abs_path}")
            return

        for pr in it.preds:
            lane_type = self._infer_lane_type(pr)
            color = COLORS[lane_type % len(COLORS)]
            self._draw_lane_record(img, pr, color=color)

        if self.resize_if_h_gt is not None and img.shape[0] > self.resize_if_h_gt:
            ratio = self.resize_if_h_gt / float(img.shape[0])
            img = cv2.resize(img, (int(img.shape[1] * ratio), self.resize_if_h_gt))

        # Always write to shared joint path if available
        base_outdir = outdir
        saved_path = read_kv("vis", "joint_save_path", None)
        if saved_path:
            base_outdir = saved_path if os.path.isdir(saved_path) else os.path.dirname(saved_path)
            print(f"[joint-mono] Writing to shared outfile path: {base_outdir}")

        out_path = os.path.join(base_outdir, os.path.basename(it.image_abs_path))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, self.jpg_quality])

    def _draw_lane_record(self, img: np.ndarray, rec: Dict[str, Any],
                          color: Tuple[int, int, int]) -> None:
        pts = self._extract_points(rec.get("key_points"))
        if len(pts) < 2:
            return
        pts = self._smooth_polyline(pts)
        for i in range(len(pts) - 1):
            x0, y0 = int(round(pts[i][0])), int(round(pts[i][1]))
            x1, y1 = int(round(pts[i + 1][0])), int(round(pts[i + 1][1]))
            cv2.line(img, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
            cv2.circle(img, (x0, y0), 3, POINT_COLOR, -1, cv2.LINE_AA)
        xL, yL = int(round(pts[-1][0])), int(round(pts[-1][1]))
        conf = float(rec.get("confidence", 0.0))
        cv2.putText(img, f"{conf:.2f}", (xL + 6, yL + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        if self.draw_points:
            self._draw_break_points(img, rec)
        if self.draw_roi and "roi" in rec and isinstance(rec["roi"], dict):
            self._draw_roi(img, rec["roi"])

    @staticmethod
    def _extract_points(obj: Any) -> List[Tuple[float, float]]:
        if obj is None:
            return []
        if isinstance(obj, dict) and "points" in obj:
            arr = obj["points"]
        else:
            arr = obj
        pts: List[Tuple[float, float]] = []
        for p in arr:
            if isinstance(p, dict):
                pts.append((float(p.get("x", 0.0)), float(p.get("y", 0.0))))
            else:
                pts.append((float(p[0]), float(p[1])))
        return pts

    @staticmethod
    def _smooth_polyline(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        for i in range(1, len(pts) - 1):
            x = (pts[i - 1][0] + pts[i][0] + pts[i + 1][0]) / 3.0
            y = (pts[i - 1][1] + pts[i][1] + pts[i + 1][1]) / 3.0
            out.append((x, y))
        out.append(pts[-1])
        return out

    @staticmethod
    def _draw_roi(img: np.ndarray, roi: Dict[str, Any]) -> None:
        t = int(roi.get("top", 0))
        l = int(roi.get("left", 0))
        h = int(roi.get("height", 0))
        w = int(roi.get("width", 0))
        cv2.rectangle(img, (l, t), (l + w, t + h), ROI_COLOR, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_break_points(img: np.ndarray, rec: Dict[str, Any]) -> None:
        bps = rec.get("break_points")
        scores = rec.get("bk_scores", {}).get("scores", [])
        if bps is None:
            return
        pts = CondLaneVisualizer._extract_points(bps)
        for i, (x, y) in enumerate(pts):
            if i < len(scores) and float(scores[i]) >= 0.75:
                cv2.circle(img, (int(x), int(y)), 8, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(img, f"{scores[i]:.2f}", (int(x) + 6, int(y) + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _infer_lane_type(rec: Dict[str, Any]) -> int:
        t = rec.get("attribute", {}).get("lane_type", 0)
        if isinstance(t, int):
            return t
        if isinstance(t, list) and len(t) > 0:
            return int(np.argmax(np.asarray(t)))
        return 0

# -----------------------------
# JSONL grouping helpers
# -----------------------------

def group_lines_by_image(result_files: List[str],
                         override_prefix: Optional[str] = None
                         ) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Parse JSONL and group by absolute image path.

    Returns
    -------
    dict: { image_abs_path: { 'pred': [...], 'gt': [...] } }
    """
    data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for f in result_files:
        key = 'gt' if 'ground_truth' in os.path.basename(f) else 'pred'
        with open(f, 'r') as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                image_path = rec.get('image_path', '') or ''

                if override_prefix:
                    if os.path.isabs(image_path):
                        image_abs = image_path
                    else:
                        image_abs = os.path.normpath(os.path.join(override_prefix, image_path))
                else:
                    image_abs = os.path.normpath(image_path)

                data.setdefault(image_abs, {'pred': [], 'gt': []})
                data[image_abs][key].append(rec)
    return data

# -----------------------------
# Simple wrapper (joint-mono only)
# -----------------------------

def render_from_files(
    result_files: List[str],
    outdir: str,
    *,
    workers: int = 4,
    max_items: Optional[int] = None,
    draw_roi: bool = True,
    draw_points: bool = False,
    resize_if_h_gt: Optional[int] = 1080,
    jpg_quality: int = 90
) -> None:
    """Convenience wrapper: joint-mono only."""
    vis = CondLaneVisualizer(
        draw_roi=draw_roi,
        draw_points=draw_points,
        resize_if_h_gt=resize_if_h_gt,
        jpg_quality=jpg_quality,
    )
    vis.process_jsonl(
        result_files=result_files,
        outdir=outdir,
        workers=workers,
        max_items=max_items,
    )
