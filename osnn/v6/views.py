"""Multi-view scoring: score the original text AND its canonical / decoded views with any scorer and keep the most alarming result (per-label MAX, so a view can only
RAISE a score: canonicalisation can never hide something the original showed). Evidence offsets of a non-original view map back through the maps from ``text_views``."""
from __future__ import annotations

from .multilingual import canonical_view, decoded_view


def text_views(text: str) -> dict:
    """name -> (text, view_index->original_index map or None). The original text is always present."""
    views = {"original": (text, None)}
    canon, cmap = canonical_view(text)
    if canon != text:
        views["canonical"] = (canon, cmap)
    dec, dmap, spans = decoded_view(text)
    if spans:
        views["decoded"] = (dec, dmap)
        both, bmap = canonical_view(dec)
        if both != dec:
            views["decoded+canonical"] = (both, [dmap[i] for i in bmap])
    return views


def score_with_views(scorer, text: str) -> dict:
    views = text_views(text)
    names = list(views)
    results = scorer.score_many([views[n][0] for n in names])
    per_view = {n: r[0] for n, r in zip(names, results)}
    labels = list(per_view["original"])
    winner = {lab: max(names, key=lambda n: per_view[n].get(lab, 0.0)) for lab in labels}
    return {"scores": {lab: per_view[winner[lab]].get(lab, 0.0) for lab in labels}, "per_view": per_view, "winning_view": winner, "truncated": any(r[1] for r in results),
            "views": {n: len(views[n][0]) for n in names},
            "raised_by_normalisation": {lab: per_view[winner[lab]].get(lab, 0.0) > per_view["original"].get(lab, 0.0) for lab in labels}}
