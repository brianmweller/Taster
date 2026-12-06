"""Moment-level limits on Share: keep the best of each shooting moment.

Burst detection only groups photos taken seconds apart, so one outing (a few
minutes of shooting) splits into many bursts, and each burst's winner can be
routed to Share on its own. This module looks across bursts:

1. Groups photos/videos into moments by capture time (gaps <= moment_gap_seconds).
2. Within a moment, keeps Share picks in score order and demotes anything over
   the per-moment caps. Optionally (moment_similarity_threshold < 1.0) also
   demotes a photo near-identical to one already kept.
3. Moves Review photos that are near-identical to a kept Share photo to the
   alternates destination, so Review holds genuine judgment calls.
4. Never shares files matching never_share_patterns (AI renders, screenshots).
"""
import fnmatch
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ..core.config import Config
from ..core.file_utils import FileTypeRegistry

# Camera-style names: 20261115_131352.jpg, 20261115_131308 1.jpg, PXL_20261115_131352123.jpg
_FILENAME_TS = re.compile(r"(?:^|[^0-9])(20\d{6})[_-](\d{6})")


def capture_time(path: Path) -> Optional[datetime]:
    """Best-effort capture time from EXIF, then a timestamped filename.

    File modification times are deliberately not used: synced and downloaded
    files share mtimes, which would merge unrelated photos into one moment.
    """
    if not FileTypeRegistry.is_video(path):
        try:
            with Image.open(path) as img:
                exif = img._getexif() or {}
            value = exif.get(36867) or exif.get(306)  # DateTimeOriginal, DateTime
            if value:
                return datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
        except Exception:
            pass
    match = _FILENAME_TS.search(path.name)
    if match:
        try:
            return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return None


def _score(result: Dict[str, Any]) -> float:
    return result.get("classification", {}).get("score") or 0


def _rank(result: Dict[str, Any]) -> float:
    return result.get("classification", {}).get("rank") or 1


def _demote(result: Dict[str, Any], destination: str, reason: str) -> None:
    result["destination"] = destination
    result["moment_note"] = reason


class MomentLimiter:
    """Apply moment-level Share limits to routed photo/video results."""

    def __init__(self, config: Config, embeddings: Optional[Dict[Path, np.ndarray]] = None):
        self.cfg = config.classification
        self.embeddings = embeddings or {}

    def apply(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Adjust ``destination`` in place and return the results."""
        self._apply_never_share(results)
        if self.cfg.moment_gap_seconds > 0:
            for moment in self._group_moments(results):
                self._limit_moment(moment)
        return results

    def _apply_never_share(self, results: List[Dict[str, Any]]) -> None:
        patterns = self.cfg.never_share_patterns or []
        for r in results:
            name = Path(r["path"]).name
            if r.get("destination") == "Share" and any(fnmatch.fnmatch(name, p) for p in patterns):
                _demote(r, "Review", "never-share pattern")

    def _group_moments(self, results: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        timed = []
        for r in results:
            t = capture_time(Path(r["path"]))
            if t is not None:
                timed.append((t, r))
        timed.sort(key=lambda x: x[0])

        moments: List[List[Dict[str, Any]]] = []
        last = None
        for t, r in timed:
            if last is None or (t - last).total_seconds() > self.cfg.moment_gap_seconds:
                moments.append([])
            moments[-1].append(r)
            last = t
        return [m for m in moments if len(m) > 1]

    def _similar(self, a: Path, b: Path) -> bool:
        if self.cfg.moment_similarity_threshold >= 1.0:
            return False  # near-duplicate removal off; only the caps apply
        ea, eb = self.embeddings.get(a), self.embeddings.get(b)
        if ea is None or eb is None:
            return False
        return float(np.dot(ea, eb)) >= self.cfg.moment_similarity_threshold

    def _limit_moment(self, moment: List[Dict[str, Any]]) -> None:
        alternates = self.cfg.alternates_destination or "Review"
        shares = [r for r in moment if r.get("destination") == "Share"]
        # Best first: score, then in-burst rank, then name for determinism
        shares.sort(key=lambda r: (-_score(r), _rank(r), Path(r["path"]).name))

        kept_photos: List[Path] = []
        kept_videos = 0
        for r in shares:
            path = Path(r["path"])
            if FileTypeRegistry.is_video(path):
                cap = self.cfg.max_video_shares_per_moment
                if cap and kept_videos >= cap:
                    _demote(r, alternates, "moment video cap")
                else:
                    kept_videos += 1
                continue
            twin = next((k for k in kept_photos if self._similar(path, k)), None)
            if twin is not None:
                _demote(r, alternates, f"near-duplicate of {twin.name}")
            elif self.cfg.max_shares_per_moment and len(kept_photos) >= self.cfg.max_shares_per_moment:
                _demote(r, alternates, "moment Share cap")
            else:
                kept_photos.append(path)

        if not self.cfg.alternates_destination:
            return
        for r in moment:
            if r.get("destination") != "Review" or r.get("moment_note"):
                continue
            if r.get("classification", {}).get("is_appropriate") is False:
                continue  # Review for appropriateness stays a human call
            path = Path(r["path"])
            twin = next((k for k in kept_photos if self._similar(path, k)), None)
            if twin is not None:
                _demote(r, alternates, f"alternate of {twin.name}")
