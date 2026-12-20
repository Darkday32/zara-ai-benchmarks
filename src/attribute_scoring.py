"""DermFM-Zero cosmetic attribute scoring (exploratory research code).

Score = mean positive-prompt cosine similarity minus mean negative-prompt
cosine similarity, averaged across frozen templates. NOT a probability,
confidence, calibrated measurement, or diagnosis.
"""
import numpy as np

ATTRIBUTES = {
    "shine_oiliness": ("visible shine or oiliness on the skin",
                       "no visible shine or oiliness on the skin"),
    "dry_flaking": ("dry flaky skin appearance",
                    "well-hydrated smooth skin appearance"),
    "visible_pores": ("visible enlarged pores",
                      "no visible enlarged pores"),
    "uneven_tone_dark_marks": ("uneven skin tone with dark marks",
                               "even skin tone without dark marks"),
    "rough_texture": ("rough uneven skin texture",
                      "smooth even skin texture"),
    "redness": ("visible redness on the skin",
                "no visible redness on the skin"),
}
TEMPLATES = [
    "a close-up photo of facial skin with {}",
    "a photo of a person's face showing {}",
    "{}",
]
MODEL = "redlessone/DermFM-Zero"
MODEL_REVISION = "0bad5bb3b090327cf3868425f6582551255f68f5"
SEED = 20261219


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def attribute_score(image_emb, pos_embs, neg_embs):
    pos = np.mean([cosine(image_emb, e) for e in pos_embs])
    neg = np.mean([cosine(image_emb, e) for e in neg_embs])
    return float(pos - neg)


def diagonal_gate(df, category, attribute, margin_sd=1.0):
    """Matching category must peak on its attribute by > margin_sd SDs."""
    g = df.groupby("category")[attribute]
    means, sds = g.mean(), g.std()
    peak = means.idxmax()
    gap = means[category] - means.drop(category).max()
    return {"pass": bool(peak == category and gap > margin_sd * sds[category]),
            "peak": peak, "gap": round(float(gap), 3),
            "sd": round(float(sds[category]), 3)}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    print(f"model={MODEL} revision={MODEL_REVISION} seed={SEED}")
    for name, (pos, neg) in ATTRIBUTES.items():
        print(f"{name}: +{pos!r} / -{neg!r}")
