# Your Skin Is Not a Category: How AI Can Aid Personalised Beauty — Part 1

*By Dr Ndavi Victor, MBBS — Medical Officer, Kilungu Hospital; Founder, FaidaFlow & Zara SkinAI. Nairobi, Kenya.*

> **Honest limits, up front.** This article reports exploratory research, not a validated product claim. The attribute scores below are cosine similarities from a vision–language model — they are **not probabilities, not diagnoses, and not clinical validation**. Zara SkinAI provides premium AI-assisted skincare assessment and product guidance. It does not diagnose skin disease, replace a dermatologist, prescribe medication, or guarantee outcomes. If your skin is painful, rapidly changing, bleeding, or not improving, see a clinician.

## The consultation that ends at the door

Most spa consultations end at the door. A client comes in, a therapist looks, asks two questions, recommends a facial and a product from the shelf, and the client leaves with a routine built from memory and habit. Next month, a different therapist starts again from zero.

That is not a failure of care. It is a failure of *memory and measurement*. Human eyes are excellent, but they do not produce a comparable record: Was the texture rougher last month? Is the uneven tone improving, or is the lighting different? Which product was in the routine when the dark marks faded?

Personalised beauty needs three things a good consultation already tries to do, but inconsistently:

1. **Observe** specific, named attributes — texture, dryness/flaking, visible pores, uneven tone and dark marks, shine/oiliness, redness.
2. **Compare** those attributes over time, for the same person, under similar conditions.
3. **Recommend** products and treatments matched to those attributes, then check whether the match worked.

AI can aid all three — if we are honest about what the models can and cannot see, especially on dark skin. That honesty is the subject of this series. Part 1 is the technical foundation: what we measured, how, and what failed.

## Why dark skin changes the engineering

Much of dermatology AI was trained and validated on lighter skin. Erythema — redness — is a textbook sign that presents differently, and is often less visually obvious, on deeply pigmented skin. Post-inflammatory hyperpigmentation, by contrast, is a dominant concern for many clients with dark skin and can be worsened by the wrong product. A model that learned "red = inflamed" and "even tone = healthy" from light-skin data will misread both.

So the question is not "can AI analyse skin?" in the abstract. It is: *which attributes can a given model score reliably, on skin like our clients', under phone-photo conditions — and which attributes is it guessing at?*

We tested that question two ways on PASSION, a dataset of 4,901 images (TEST split: 986 images, 330 subjects; Fitzpatrick types 3–6, with type 5 the largest group at 342 images and type 6 at 87). PASSION reference labels are clinical categories — Scabies (332), Fungal (232), Eczema (222), Others (200) — **not cosmetic annotations**. That distinction matters, and we keep it visible throughout.

## Experiment A: Can general models classify? Mostly, no.

We ran three vision–language models zero-shot on the full 986-image TEST set — no fine-tuning, frozen prompts, argmax over class scores:

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| MedSigLIP | 0.478 | 0.428 | 0.359 |
| SigLIP 2 | 0.388 | 0.400 | 0.385 |
| MONET | 0.316 | 0.266 | 0.247 |

Chance balanced accuracy for four classes is 0.25. MONET is essentially at chance. MedSigLIP, the best, still scored **zero recall on the "Others" class** — it never correctly identified a single one — while predicting Scabies 449 times and Fungal 444 times out of 986. SigLIP 2 predicted "Others" 552 times. These are not diagnostic tools. Anyone selling you zero-shot diagnosis on dark skin today is selling confidence the data does not support.

That negative result is precisely why Zara is positioned as cosmetic assessment and guidance, with a human therapist in the loop — not diagnosis.

## Experiment B: Can a dermatology model score cosmetic attributes?

Classification is the wrong task for personalised beauty anyway. A therapist does not need a disease label; she needs attribute scores she can track. So we ran DermFM-Zero (`redlessone/DermFM-Zero`), a dermatology foundation model, on a 40-image exploratory pilot: 10 images per reference class, 40 subjects, from the official TEST split.

For each of six cosmetic attributes, we defined a positive and negative text prompt, embedded the image and both prompts, and scored:

```python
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

def attribute_score(image_emb, pos_embs, neg_embs):
    """Mean positive cosine similarity minus mean negative,
    averaged across frozen templates. Not a probability."""
    pos = np.mean([cosine(image_emb, e) for e in pos_embs])
    neg = np.mean([cosine(image_emb, e) for e in neg_embs])
    return pos - neg  # >0 leans positive, <0 leans negative
```

Averaging across three templates reduces sensitivity to phrasing. The score is a *relative* signal: useful for ranking and tracking within a person, meaningless as an absolute percentage. Any product that shows you "87% hydration" from a cosine similarity is inventing precision.

### Results: one attribute carried signal; five did not (yet)

Mean attribute scores by reference class:

| Attribute | Eczema | Fungal | Others | Scabies | Holm-adj. p (ANOVA) |
|---|---|---|---|---|---|
| Rough texture | **0.107** | 0.001 | 0.028 | 0.046 | **0.013** |
| Dry/flaking | 0.132 | 0.077 | 0.032 | 0.084 | 0.414 |
| Uneven tone/dark marks | 0.054 | −0.004 | 0.021 | 0.023 | 0.583 |
| Redness | 0.073 | 0.038 | 0.056 | 0.024 | 0.415 |
| Shine/oiliness | 0.026 | 0.023 | 0.025 | 0.024 | 1.000 |
| Visible pores | 0.007 | 0.005 | 0.008 | 0.016 | 1.000 |

Only **rough texture** differed significantly across classes after Holm correction (ANOVA adjusted p = 0.013; Kruskal–Wallis adjusted p = 0.019; η² = 0.33). Eczema images scored highest (0.107, positive in 10/10), fungal lowest (0.001). That is biologically plausible — eczematous skin is rough and scaly — and it suggests the embedding genuinely encodes texture.

Shine/oiliness and visible pores were flat across classes (means within 0.005 of each other). Either the model cannot see them in these images, the prompts are wrong, or the reference classes simply do not differ on those attributes. With n = 40 and no cosmetic ground truth, we cannot distinguish those explanations — and we will not pretend otherwise. Dry/flaking and uneven tone showed the expected direction (eczema highest) without reaching significance.

This is what honest AI development looks like: one attribute with signal, several without, and a clear next step — collect cosmetic annotations from therapists on consented client photos, then validate each attribute separately before it ever reaches a client-facing report.

## Experiment C: 100 cosmetic-category images — signal, and a warning

The 40-image pilot used clinical labels. We then ran the same frozen DermFM-Zero scoring on 100 images with *cosmetic* category labels — acne, blackheads, dark spots, pores, wrinkles, 20 each. This is the closer test for personalised beauty, and the result is more interesting than a clean win.

Mean attribute scores by category (all six attributes differed across categories, one-way ANOVA p ≤ 0.0022; rough texture F = 28.9, p ≈ 10⁻¹⁵):

| Category | Shine | Dry/flaking | Pores | Uneven tone | Rough texture | Redness |
|---|---|---|---|---|---|---|
| Acne | 0.043 | −0.094 | 0.027 | **0.065** | **0.105** | 0.054 |
| Blackheads | 0.044 | −0.045 | 0.026 | −0.012 | 0.035 | 0.025 |
| Dark spots | −0.004 | −0.110 | −0.005 | −0.009 | −0.045 | 0.017 |
| Pores | **0.047** | −0.052 | 0.023 | 0.003 | 0.050 | 0.053 |
| Wrinkles | 0.008 | −0.057 | 0.001 | −0.011 | 0.019 | 0.010 |

Read the diagonal — does each category score highest on its matching attribute?

- **Rough texture / acne: yes.** Acne images scored 0.105, far above dark spots (−0.045). Texture signal replicates from the 40-image pilot.
- **Uneven tone / dark spots: no.** Dark-spot images scored −0.009 on uneven tone/dark marks; acne scored highest (0.065). The prompt may be capturing lesion contrast, not pigmentation — a critical failure for dark-skin personalisation, where hyperpigmentation guidance matters most.
- **Visible pores / pores: no.** Pore-category images (0.023) scored below acne (0.027) and blackheads (0.026).
- **Shine:** pores/blackheads/acne cluster ~0.043–0.047, dark spots negative — plausible sebum association, unvalidated.

```python
# Diagonal check: matching attribute should peak in its own category
for category, attribute in [("acne", "rough_texture"),
                            ("dark spots", "uneven_tone_dark_marks"),
                            ("pores", "visible_pores")]:
    means = df.groupby("category")[attribute].mean()
    print(category, attribute, "peak:", means.idxmax(), round(means.max(), 3))
# acne rough_texture peak: acne 0.105
# dark spots uneven_tone peak: acne 0.065  <- FAIL
# pores visible_pores peak: acne 0.027     <- FAIL
```

Statistical significance is not validity. A score can separate categories for the wrong reason. Until uneven-tone scoring passes a diagonal check on therapist-labelled dark-skin photos, Zara will not present it as a measured pigmentation result.

## Why the diagonal matters more than the p-value

Developers love ANOVA tables because they always produce a number. With six attributes and five categories, almost any embedding that encodes *something* visual will separate *some* groups. The 100-image pilot illustrates the trap: every attribute differed across categories at p ≤ 0.0022, yet two of three diagonal checks failed. Separation is necessary; it is nowhere near sufficient.

We therefore treat three tests as gates before an attribute can appear in a client report. **Gate 1, diagonal validity:** the matching category must peak on its attribute, by a margin larger than the within-category standard deviation — rough texture passes (acne 0.105 ± 0.023 vs dark spots −0.045 ± 0.035); uneven tone fails outright. **Gate 2, prompt robustness:** the ranking must survive paraphrasing. Our three frozen templates average out some phrasing sensitivity, but a score that flips sign when "dark marks" becomes "hyperpigmentation" is measuring vocabulary, not skin. **Gate 3, within-person repeatability:** the same client, photographed minutes apart under the capture guide, must score closer to herself than to other clients. Without Gate 3, before/after tracking is theatre.

```python
def diagonal_gate(df, category, attribute, margin_sd=1.0):
    g = df.groupby("category")[attribute]
    means, sds = g.mean(), g.std()
    peak = means.idxmax()
    gap = means[category] - means.drop(category).max()
    return {"pass": peak == category and gap > margin_sd * sds[category],
            "peak": peak, "gap": round(float(gap), 3),
            "sd": round(float(sds[category]), 3)}
```

Notice what this framework does to product claims. It converts "AI detects pigmentation" — a claim we cannot support — into an engineering backlog with a falsifiable finish line. That is the difference between a research programme and a landing page.

## Fitzpatrick-stratified results: where performance collapses

Aggregate accuracy hides the subgroup that matters. Stratifying Experiment A by Fitzpatrick type (SigLIP 2 and MONET; MedSigLIP subgroup file pending in this release):

| Model | Fitzpatrick 3 | 4 | 5 | 6 |
|---|---|---|---|---|
| SigLIP 2 balanced acc. | 0.423 (n=303) | 0.398 (254) | 0.404 (342) | **0.322 (87)** |
| MONET balanced acc. | 0.305 | 0.216 | 0.276 | 0.237 |

SigLIP 2 loses roughly ten points of balanced accuracy at Fitzpatrick 6, the darkest group — exactly the clients Zara is built for. Sample size is smallest there (87 images, 77 subjects), so confidence intervals are wide; we report the counts alongside every subgroup number in `results/` for that reason. But the direction matches the wider literature on tone-stratified degradation, and it is why we refuse to quote a single headline accuracy. Any vendor who will not stratify by skin tone is asking you to average away your own customers.

## Reproducibility: what is in the repo, and what is not

This article ships with a public repository so other developers can check our work rather than trust it: aggregate result CSVs (no row-level PASSION identifiers), figures, the cleaned benchmark notebook with outputs stripped and local paths placeholdered, and the attribute-scoring code in `src/attribute_scoring.py`. Model revisions are pinned — DermFM-Zero `redlessone/DermFM-Zero` at revision `0bad5bb3`, code commit `c9f3d6a1`, seed 20261219, batch size 8 — because "we ran a model" is not a method.

What is deliberately absent: PASSION images, manifests, and per-image predictions. PASSION is a third-party clinical dataset; redistribution terms are still being confirmed, and until they are, we publish only aggregates that cannot identify a subject. If you have authorised PASSION access, the notebook will reproduce Experiments A–C from your own copy; Experiment C uses a separate 100-image cosmetic set whose category labels are folder-level, not therapist annotations — another limitation we state rather than bury.

```bash
git clone https://github.com/Darkday32/zara-ai-benchmarks
cd zara-ai-benchmarks
python src/attribute_scoring.py --help   # prompts, templates, diagonal gate
ls results/                              # aggregate CSVs behind every table
```

## The data we actually need next

The honest bottleneck is not compute; it is labelled, consented, dark-skin cosmetic data. Our next collection is therefore unglamorous: therapist-labelled attributes (texture, uneven tone, pores, shine, dryness, redness — each on a simple ordinal scale) on consented client photos taken under the capture guide, with a second photo minutes later for repeatability. A few hundred such pairs would let us test Gates 1–3 properly, calibrate thresholds per attribute, and retire the attributes that still fail. Until then, Zara's reports lean on therapist observation structured by software, with AI scores shown only where the evidence supports them.


## From attribute scores to a routine a therapist can use

Suppose an attribute *is* validated. How does a score become personalisation without becoming pseudo-medicine? Our design rules at Zara:

```python
def guidance(attribute_scores, history, catalogue):
    # 1. Rank attributes within this client, not against a population norm.
    ranked = sorted(attribute_scores.items(), key=lambda kv: -kv[1])
    # 2. Compare with the client's own previous visit (same lighting guide).
    deltas = {k: attribute_scores[k] - history[-1][k] for k in attribute_scores}
    # 3. Match top attributes to catalogue products tagged for them;
    #    exclude anything the client reported sensitivity to.
    # 4. Therapist reviews and edits before the client sees anything.
    return therapist_review(ranked, deltas, catalogue)
```

Three principles are baked in. First, **within-person tracking beats population norms** — especially when norms were built on other skin tones. Second, **the therapist is the decision-maker**; AI produces a structured draft, not a verdict. Third, **recommendations are auditable**: if uneven tone is the top attribute, the recommended brightening product should say why, and next visit's score should say whether it helped.

That loop — observe, compare, recommend, re-measure — is how a spa turns one-off facials into a programme clients return for. It is also how a beauty store stops selling the same serum to everyone.

## What this means if you run a spa, clinic, or beauty store

You do not need a research lab. You need a consistent assessment your team actually uses, a record per client, and product guidance tied to what was observed. That is what we are building with **Zara SkinAI, made for dark skin** — premium AI-assisted skincare assessment and personalised product guidance for spas, aesthetic clinics, and beauty retailers, designed around the attributes and concerns of melanin-rich skin, with the limits stated plainly.

We are onboarding a small number of Kenyan partners for a 30-day paid pilot: structured assessments, therapist-reviewed guidance, and before/after tracking your clients can see. If you want your consultations to stop ending at the door:

**[See Zara SkinAI and apply for the pilot](https://zara.faidaflow.xyz/?utm_source=article&utm_medium=authority&utm_campaign=zara_pilot&utm_content=part1)** · WhatsApp +254 712 105 955

Part 2 will go deeper: prompt design, lighting and photo protocol for phone cameras, and what we are doing about the attributes that failed — including collecting therapist-labelled data so "uneven tone" is measured, not guessed.

---

Photo protocol is part of the product: consistent front-facing capture, lighting and distance guidance matter as much as the model, because poor capture produces unreliable scores regardless of engine.

*Methods snapshot: PASSION TEST 986 images/330 subjects (A); 40-image/40-subject pilot, 10 per clinical class (B); 100 cosmetic-category images, 20 each acne/blackheads/dark spots/pores/wrinkles, seed 20261219 (C). DermFM-Zero rev `0bad5bb3`, code commit `c9f3d6a1`; scoring = mean positive minus mean negative cosine similarity across three frozen templates; scores are not probabilities. Limitations: exploratory samples, category labels are not therapist cosmetic annotations, no diagnostic/screening validation, associations require independent validation on consented dark-skin client photos. PASSION publication terms gate applies to Experiments A–B.*
