# Zara SkinAI Benchmarks

Open research behind [Zara SkinAI](https://zara.faidaflow.xyz/?utm_source=github&utm_medium=repo&utm_campaign=zara_pilot) — premium AI-assisted skincare assessment and product guidance for spas, aesthetic clinics and beauty retailers, made for dark skin. Cosmetic guidance, **not medical diagnosis**.

By Dr Ndavi Victor, MBBS (Medical Officer, Kilungu Hospital; Founder, FaidaFlow & Zara SkinAI), Nairobi, Kenya.

## What's here

- `article/part1-personalised-beauty.md` — Part 1 authority article: how AI can aid personalised beauty, with methods, code, results and honest failures.
- `notebooks/passion-benchmark.ipynb` — cleaned PASSION multi-model benchmark notebook (outputs stripped, local paths placeholdered; bring your own authorised PASSION copy).
- `results/` — **aggregate** CSVs behind every table. No row-level PASSION identifiers, images or manifests.
- `figures/` — per-class recall, balanced-accuracy CIs, DermFM attribute distributions/heatmap.
- `src/attribute_scoring.py` — frozen prompts/templates, scoring function and diagonal-validity gate.

## Headline results (exploratory, not clinical validation)

- Zero-shot classification on PASSION TEST (986 images/330 subjects): MedSigLIP balanced accuracy 0.428 (Others recall 0), SigLIP 2 0.400, MONET 0.266 (chance 0.25).
- DermFM-Zero attribute scoring: rough texture carries signal (40-image pilot Holm-adj. p=0.013; replicates in 100-image cosmetic pilot, acne 0.105 vs dark spots −0.045).
- Diagonal failures: uneven-tone/dark-spots and visible-pores/pores do **not** peak in their matching categories. No pigmentation claim until validated on therapist-labelled dark-skin photos.

Scores are cosine-similarity differences, not probabilities or diagnoses.

## Reproduce

```bash
python src/attribute_scoring.py --help
ls results/
```

DermFM-Zero `redlessone/DermFM-Zero` revision `0bad5bb3`, code commit `c9f3d6a1`, seed 20261219.

## Pilot

Kenyan spas/clinics/beauty stores: 30-day paid pilot via https://zara.faidaflow.xyz or WhatsApp +254 712 105 955.

## Licence / data terms

Code and article: see `LICENSE`. PASSION dataset terms are **pending confirmation** — no PASSION data is redistributed here; aggregates only.
