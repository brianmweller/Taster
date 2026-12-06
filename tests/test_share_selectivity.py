"""Tests for Share selectivity: burst routing, standalone verification, moment limits."""
import pytest
import numpy as np
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

from taster.core.config import load_config
from taster.classification.moments import MomentLimiter, capture_time
from taster.pipelines.photo_pipeline import PhotoPipeline


@pytest.fixture
def config():
    config = load_config(Path("config.yaml"))
    config.classification.moment_similarity_threshold = 0.95  # near-duplicate removal is opt-in
    return config


def test_default_share_limits():
    c = load_config(Path("config.yaml")).classification
    assert c.burst_rank_consider == 2          # at most 2 Shares per burst
    assert c.moment_gap_seconds == 300         # moments on
    assert c.max_shares_per_moment == 5        # at most 5 Shares per moment
    assert c.moment_similarity_threshold == 1.0  # near-duplicate removal off
    assert c.verify_burst_winners is True


def test_default_settings_cap_without_dropping_duplicates():
    config = load_config(Path("config.yaml"))
    names = [f"20261115_1312{i:02d}.jpg" for i in range(7)]
    same = np.array([1.0, 0.0, 0.0])  # identical shots: would be duplicates if removal were on
    results = [_r(n, "Share", score=5 if i < 2 else 4) for i, n in enumerate(names)]
    MomentLimiter(config, {Path(n): same for n in names}).apply(results)
    assert sum(r["destination"] == "Share" for r in results) == 5
    assert all(r["destination"] == "Share" for r in results[:2])  # highest scores kept


def _unit(*v):
    a = np.array(v, dtype=float)
    return a / np.linalg.norm(a)


def _r(name, dest, score=4, rank=1, **cls):
    return {"path": Path(name), "destination": dest,
            "classification": {"score": score, "rank": rank, **cls}}


# ── Capture time ────────────────────────────────────────────────────


class TestCaptureTime:

    @pytest.mark.parametrize("name,expected", [
        ("20261115_131235.jpg", datetime(2026, 11, 15, 13, 12, 35)),
        ("20261115_131308 1.jpg", datetime(2026, 11, 15, 13, 13, 8)),
        ("20261115_131235(0).jpg", datetime(2026, 11, 15, 13, 12, 35)),
        ("PXL_20261115_131352123.mp4", datetime(2026, 11, 15, 13, 13, 52)),
    ])
    def test_from_filename(self, name, expected):
        assert capture_time(Path(name)) == expected

    @pytest.mark.parametrize("name", ["IMG-20261113-WA0036.jpg", "mmexport1795390313612.jpg", "photo.jpg"])
    def test_no_reliable_time(self, name):
        assert capture_time(Path(name)) is None


# ── Moment limits ───────────────────────────────────────────────────


class TestMomentLimiter:

    def test_near_duplicate_shares_demoted_best_kept(self, config):
        a, b = Path("20261115_131235.jpg"), Path("20261115_131347.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(0.99, 0.05, 0)}
        results = [_r(a.name, "Share", score=4, rank=1), _r(b.name, "Share", score=5, rank=1)]
        MomentLimiter(config, emb).apply(results)
        assert results[1]["destination"] == "Share"   # higher score kept
        assert results[0]["destination"] == "Storage"  # alternate
        assert "near-duplicate" in results[0]["moment_note"]

    def test_different_shots_both_kept(self, config):
        a, b = Path("20261115_131235.jpg"), Path("20261115_131347.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(0, 1, 0)}
        results = [_r(a.name, "Share"), _r(b.name, "Share")]
        MomentLimiter(config, emb).apply(results)
        assert [r["destination"] for r in results] == ["Share", "Share"]

    def test_separate_moments_not_compared(self, config):
        a, b = Path("20261115_131235.jpg"), Path("20261115_151235.jpg")  # 2 hours apart
        emb = {a: _unit(1, 0, 0), b: _unit(1, 0, 0)}
        results = [_r(a.name, "Share"), _r(b.name, "Share")]
        MomentLimiter(config, emb).apply(results)
        assert [r["destination"] for r in results] == ["Share", "Share"]

    def test_share_cap_per_moment(self, config):
        config.classification.max_shares_per_moment = 2
        names = [f"20261115_1312{i:02d}.jpg" for i in range(4)]
        emb = {Path(n): v for n, v in zip(names, np.eye(4))}
        results = [_r(n, "Share", score=5 - i) for i, n in enumerate(names)]
        MomentLimiter(config, emb).apply(results)
        assert [r["destination"] for r in results] == ["Share", "Share", "Storage", "Storage"]

    def test_videos_unlimited_by_default(self, config):
        names = ["20261115_131352.mp4", "20261115_131417.mp4"]
        results = [_r(n, "Share") for n in names]
        MomentLimiter(config, {}).apply(results)
        assert [r["destination"] for r in results] == ["Share", "Share"]

    def test_video_cap_per_moment(self, config):
        config.classification.max_video_shares_per_moment = 1
        names = ["20261115_131352.mp4", "20261115_131417.mp4", "20261115_131610.mp4"]
        results = [_r(n, "Share", score=s) for n, s in zip(names, [4, 5, 4])]
        MomentLimiter(config, {}).apply(results)
        assert [r["destination"] for r in results] == ["Storage", "Share", "Storage"]

    def test_review_alternate_of_kept_share(self, config):
        a, b = Path("20261115_131235.jpg"), Path("20261115_131240.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(0.98, 0.1, 0)}
        results = [_r(a.name, "Share"), _r(b.name, "Review", score=3)]
        MomentLimiter(config, emb).apply(results)
        assert results[1]["destination"] == "Storage"

    def test_distinct_review_stays(self, config):
        a, b = Path("20261115_131235.jpg"), Path("20261115_131240.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(0, 1, 0)}
        results = [_r(a.name, "Share"), _r(b.name, "Review", score=3)]
        MomentLimiter(config, emb).apply(results)
        assert results[1]["destination"] == "Review"

    def test_inappropriate_review_stays(self, config):
        a, b = Path("20261115_131235.jpg"), Path("20261115_131240.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(1, 0, 0)}
        results = [_r(a.name, "Share"), _r(b.name, "Review", score=3, is_appropriate=False)]
        MomentLimiter(config, emb).apply(results)
        assert results[1]["destination"] == "Review"

    def test_alternates_disabled_demotes_to_review(self, config):
        config.classification.alternates_destination = None
        a, b = Path("20261115_131235.jpg"), Path("20261115_131240.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(1, 0, 0)}
        results = [_r(a.name, "Share", score=5), _r(b.name, "Share", score=4)]
        MomentLimiter(config, emb).apply(results)
        assert [r["destination"] for r in results] == ["Share", "Review"]

    @pytest.mark.parametrize("name", ["Gemini_Generated_Image_71i1fd.jpeg", "Screenshot_20261101_155439_Gallery.jpg"])
    def test_never_share_patterns(self, config, name):
        results = [_r(name, "Share", score=5)]
        MomentLimiter(config, {}).apply(results)
        assert results[0]["destination"] == "Review"

    def test_never_share_leaves_other_destinations(self, config):
        results = [_r("Screenshot_20261102_084831_Teams.jpg", "Ignore", score=1)]
        MomentLimiter(config, {}).apply(results)
        assert results[0]["destination"] == "Ignore"

    def test_disabled_with_zero_gap(self, config):
        config.classification.moment_gap_seconds = 0
        a, b = Path("20261115_131235.jpg"), Path("20261115_131240.jpg")
        emb = {a: _unit(1, 0, 0), b: _unit(1, 0, 0)}
        results = [_r(a.name, "Share"), _r(b.name, "Share")]
        MomentLimiter(config, emb).apply(results)
        assert [r["destination"] for r in results] == ["Share", "Share"]


# ── Pipeline: burst routing and standalone verification ─────────────


class TestPhotoPipelineSelectivity:

    def test_burst_routing_limits_share_to_top_ranks(self, config):
        pipeline = PhotoPipeline(config, gemini_client=MagicMock())
        base = {"classification": "Share", "score": 5, "contains_children": True, "is_appropriate": True}
        results = [
            {"path": Path(f"{c}.jpg"), "burst_size": 3, "burst_index": i, "burst_group": 0,
             "classification": {**base, "rank": i + 1}}
            for i, c in enumerate("abc")
        ]
        routed = pipeline.route(results)
        # rank 3 is outside burst_rank_consider (2), so it cannot be Share
        assert routed[2]["destination"] != "Share"

    def _classifier(self, alone):
        classifier = MagicMock()
        classifier.classify_singleton.return_value = alone
        return classifier

    def test_verify_lowers_inflated_winner(self, config):
        pipeline = PhotoPipeline(config, gemini_client=MagicMock())
        cls = {"classification": "Share", "score": 4, "rank": 1, "reasoning": "best of burst"}
        classifier = self._classifier({"classification": "Storage", "score": 2, "reasoning": "busy background"})
        pipeline._verify_standalone(Path("a.jpg"), cls, classifier)
        assert cls["score"] == 2
        assert cls["classification"] == "Storage"
        assert cls["burst_score"] == 4
        assert "busy background" in cls["reasoning"]

    def test_verify_never_raises_score(self, config):
        pipeline = PhotoPipeline(config, gemini_client=MagicMock())
        cls = {"classification": "Share", "score": 4, "rank": 1}
        pipeline._verify_standalone(Path("a.jpg"), cls, self._classifier({"classification": "Share", "score": 5}))
        assert cls["score"] == 4
        assert "burst_score" not in cls

    def test_verify_skips_non_candidates(self, config):
        pipeline = PhotoPipeline(config, gemini_client=MagicMock())
        classifier = self._classifier({"classification": "Storage", "score": 1})
        for cls in [
            {"classification": "Review", "score": 3, "rank": 1},
            {"classification": "Share", "score": 4, "rank": 3},
            {"classification": "Share", "score": 4, "rank": 1, "is_error_fallback": True},
        ]:
            pipeline._verify_standalone(Path("a.jpg"), cls, classifier)
        classifier.classify_singleton.assert_not_called()

    def test_verify_ignores_standalone_error(self, config):
        pipeline = PhotoPipeline(config, gemini_client=MagicMock())
        cls = {"classification": "Share", "score": 4, "rank": 1}
        alone = {"classification": "Review", "score": 2, "is_error_fallback": True}
        pipeline._verify_standalone(Path("a.jpg"), cls, self._classifier(alone))
        assert cls["score"] == 4


def test_never_share_applies_with_default_settings():
    config = load_config(Path("config.yaml"))
    results = [_r("Gemini_Generated_Image_abc.jpeg", "Share", score=5)]
    MomentLimiter(config, {}).apply(results)
    assert results[0]["destination"] == "Review"
