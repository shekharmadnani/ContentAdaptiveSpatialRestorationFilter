"""Content-Adaptive Spatial Restoration Filters (CASRF).

An ensemble of content-adaptive restoration filters -- each a pure smoothness /
naturalness prior -- applied to patches. The residuals r = patch - F(patch) and
their characteristics feed a no-reference video quality index. Restoration is an
instrument, never the deliverable.
"""

from .adaptive import (
    AdaptiveGuidedFilter,
    AdaptivePeronaMalikFilter,
    AdaptiveTVFilter,
    AnisotropicDiffusionFilter,
    AnisotropicWLSFilter,
    WLSFilter,
    build_adaptive_ensemble,
)
from .content import ContentModel
from .frame import (
    FrameFeatureExtractor,
    PatchTiler,
    pool,
    to_luma01,
    video_features,
)
from .filters import (
    BilateralFilter,
    CoherenceDiffusionFilter,
    GuidedFilter,
    NLMeansFilter,
    PeronaMalikFilter,
    RestorationFilter,
    TGVFilter,
    Tikhonov1Filter,
    Tikhonov2Filter,
    TVFilter,
    build_fixed_ensemble,
)
from .residual import ensemble_features, residual_features


def build_ensemble(adaptive=True):
    """Default bank. ``adaptive=True`` -> content-adaptive members (per-pixel
    parameter fields) plus the intrinsically-adaptive families; ``False`` ->
    the fixed-parameter baselines only."""
    if not adaptive:
        return build_fixed_ensemble()
    # content-adaptive members + the families that already adapt per pixel
    members = build_adaptive_ensemble()
    members += [
        CoherenceDiffusionFilter(iters=15),
        CoherenceDiffusionFilter(iters=30),
        NLMeansFilter(h=0.05),
        NLMeansFilter(h=0.1),
        TGVFilter(weight=0.08, ratio=2.0),
    ]
    return members


__all__ = [
    "RestorationFilter",
    "TVFilter",
    "TGVFilter",
    "Tikhonov1Filter",
    "Tikhonov2Filter",
    "PeronaMalikFilter",
    "CoherenceDiffusionFilter",
    "BilateralFilter",
    "GuidedFilter",
    "NLMeansFilter",
    "AdaptiveTVFilter",
    "WLSFilter",
    "AdaptivePeronaMalikFilter",
    "AdaptiveGuidedFilter",
    "AnisotropicWLSFilter",
    "AnisotropicDiffusionFilter",
    "ContentModel",
    "FrameFeatureExtractor",
    "PatchTiler",
    "pool",
    "to_luma01",
    "video_features",
    "build_ensemble",
    "build_fixed_ensemble",
    "build_adaptive_ensemble",
    "residual_features",
    "ensemble_features",
]
