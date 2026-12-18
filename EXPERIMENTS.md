# Experiment Log

Keep one section per meeting. Add the tables and plots you make from
`runs/*/results.json` and `test-results.json` (save the plots in `evidence/`),
link the pools' contact sheets, and explain what you see. A result that shows no
effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian
  Mau recall compared with the imbalanced data?
- **How `oversample()` works:** 55 = 3 × 15 + 10, so every one of the 15 photos
  is repeated 3 times and `rng.sample` picks 10 different photos for a fourth
  repeat. Each photo is added 3 or 4 times, and the order is shuffled with `rng`,
  so the seed reproduces the list. I checked this for seeds 0–4: 10 photos are
  added 4 times, 5 photos 3 times. The copies are not identical at training time,
  because `TRAIN_TRANSFORM` (crop, flip, mild colour jitter) still runs on every
  photo. So `oversample` is already a mildly augmented baseline.
- **How `augment()` works, and why these transforms:** it runs on the 55 added
  copies only, before `TRAIN_TRANSFORM`, and draws a new variant every epoch:
  - rotation up to ±15°, which the pipeline lacks; cats are photographed tilted;
  - a stronger crop (scale 0.6–1.0, ratio 0.8–1.25) for other framing and
    distance, since the pipeline only goes down to 0.75;
  - brightness and contrast ±0.3 and saturation ±0.2 for other lighting;
  - a light Gaussian blur (20% of the time) for soft or low-quality photos.

  Hue stays fixed and saturation changes less, because coat colour and spots are
  what identifies the breed. No vertical flips: upside-down cats are not in the
  data. [Examples](evidence/m1-augment-examples.jpg) (first column is the
  original): the cats stay recognisable, but rotation leaves black corners, and
  the crop can lose the head (row 2, column 4).
- **Commands:**

  ```bash
  uv run synth-train --name m1-real --method real
  uv run synth-train --name m1-oversample --method oversample
  uv run synth-train --name m1-augment --method augment
  uv run python evidence/m1_report.py val
  ```

- **Results on validation:** 5 seeds, 20 Egyptian Mau photos, so one photo is
  0.05 of recall.

  | Seed | Mau recall: real | oversample | augment | Macro-F1: real | oversample | augment |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.450 | 0.650 | 0.650 | 0.861 | 0.885 | 0.879 |
  | 1 | 0.500 | 0.600 | 0.650 | 0.851 | 0.878 | 0.872 |
  | 2 | 0.500 | 0.650 | 0.650 | 0.869 | 0.891 | 0.865 |
  | 3 | 0.400 | 0.750 | 0.800 | 0.835 | 0.912 | 0.898 |
  | 4 | 0.600 | 0.700 | 0.750 | 0.859 | 0.904 | 0.899 |
  | **Mean** | **0.490** | **0.670** | **0.700** | **0.855** | **0.894** | **0.882** |
  | SD | 0.074 | 0.057 | 0.071 | 0.013 | 0.014 | 0.015 |

  | Mean over seeds | real | oversample | augment |
  | --- | ---: | ---: | ---: |
  | Mean recall of the other 7 breeds | 0.914 | 0.929 | 0.911 |
  | Bengal recall | 0.840 | 0.820 | 0.720 |
  | Other breeds' photos called Egyptian Mau | 0.2 | 1.2 | 3.0 |
  | Egyptian Mau precision | 0.985 | 0.919 | 0.824 |

  ![Validation results](evidence/m1-val-results.png)

  Files: [per seed](evidence/m1-val-seeds.csv),
  [summary](evidence/m1-val-summary.csv),
  [paired differences](evidence/m1-val-differences.csv),
  [recall per breed](evidence/m1-val-breed-recall.csv),
  [per Mau photo](evidence/m1-val-mau-photos.csv).
- **What I see:**
  - **Balancing helps a lot.** Against `real`, recall rises in all 5 seeds with
    both methods: +0.18 with `oversample` (+0.10 to +0.35) and +0.21 with
    `augment` (+0.15 to +0.40), so about 4 more of the 20 photos.
  - **`augment` does not clearly beat `oversample` on recall.** The gap is +0.03,
    or 0.6 of a photo; `augment` is ahead in 3 seeds and tied in 2. This is too
    small to call with 20 photos and 5 seeds.
  - **`augment` costs more elsewhere.** Macro-F1 is lower than `oversample` in
    all 5 seeds (−0.012 on average), and so is the recall of the other breeds
    (−0.017). In seed 2 its macro-F1 is even below `real` (0.865 vs 0.869).
  - **The cost is Bengal.** Mau and Bengal are both spotted. `real` calls 5.0 Mau
    photos Bengal per seed; balancing cuts this to about 2, but moves the boundary
    the other way: Bengal photos called Mau go 0.2 → 1.2 → 3.0, and Bengal recall
    falls to 0.720 with `augment`. On validation, `oversample` has the best
    trade-off: nearly the same recall, and no measurable harm to the other breeds
    on average (+0.014), though Bengal itself drops slightly (−0.02).
  - **Some photos stay unsolved.** Of 20 photos, 8 are right in all 15 models, and
    3 in none ([sheet](evidence/m1-val-hard-mau.jpg): `Egyptian_Mau_15`, `_155`,
    `_131`; the bottom-right three are easy ones). By eye, the easy ones show a
    whole silver cat with clear spots, while the hard ones show a small cat in a
    room, a warm-coloured head close-up, or a curled-up bronze cat. My guess is
    that the 15 training photos do not cover these looks, and re-using those same
    photos cannot add them. I have not tested this; it is what synthetic images
    could try to fix.
  - **Limits.** Seeds change training only, not the 20 photos, so the spread
    between seeds understates the real uncertainty. Also, 560 training photos give
    9 batches per epoch and 505 give 8 (72 vs 64 steps), so `real` gets slightly
    less training; part of the gain could come from this, not only from balance.
  - **Expectation before testing:** both methods beat `real` on recall;
    `oversample` keeps the higher macro-F1. All three baselines go to test, as the
    README asks, so no choice is needed here.
- **Test results of the three baselines:** every seed of all three runs, on the
  240 test photos. There are 30 Egyptian Mau photos, so one photo is 0.033 of
  recall. These are the reference for the later meetings.

  ```bash
  uv run synth-test --run m1-real
  uv run synth-test --run m1-oversample
  uv run synth-test --run m1-augment
  uv run python evidence/m1_report.py test
  ```

  | Seed | Mau recall: real | oversample | augment | Macro-F1: real | oversample | augment |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.433 | 0.667 | 0.633 | 0.850 | 0.874 | 0.885 |
  | 1 | 0.500 | 0.633 | 0.600 | 0.853 | 0.873 | 0.855 |
  | 2 | 0.467 | 0.667 | 0.633 | 0.860 | 0.886 | 0.889 |
  | 3 | 0.433 | 0.700 | 0.667 | 0.850 | 0.891 | 0.882 |
  | 4 | 0.667 | 0.700 | 0.633 | 0.869 | 0.862 | 0.877 |
  | **Mean** | **0.500** | **0.673** | **0.633** | **0.857** | **0.877** | **0.878** |
  | SD | 0.097 | 0.028 | 0.024 | 0.008 | 0.011 | 0.013 |

  | Mean over seeds | real | oversample | augment |
  | --- | ---: | ---: | ---: |
  | Mean recall of the other 7 breeds | 0.914 | 0.908 | 0.915 |
  | Bengal recall | 0.933 | 0.900 | 0.887 |
  | Other breeds' photos called Egyptian Mau | 0.0 | 0.2 | 1.0 |
  | Egyptian Mau precision | 1.000 | 0.991 | 0.950 |

  ![Test results](evidence/m1-test-results.png)

  Files: [per seed](evidence/m1-test-seeds.csv),
  [summary](evidence/m1-test-summary.csv),
  [paired differences](evidence/m1-test-differences.csv),
  [recall per breed](evidence/m1-test-breed-recall.csv),
  [per Mau photo](evidence/m1-test-mau-photos.csv).

  - **The main result holds.** Balancing raises recall by about 0.13–0.17: +0.173
    with `oversample` (up in all 5 seeds) and +0.133 with `augment` (up in 4; in
    seed 4 it is below `real`, 0.633 vs 0.667). Macro-F1 rises by 0.021 with both,
    less than the +0.03 to +0.04 on validation.
  - **The order of `oversample` and `augment` on recall flipped.** On validation
    `augment` led by 0.03; on test `oversample` leads by 0.04, in all 5 seeds. This
    fits the validation note that the gap was too small to call. Ordinary
    augmentation shows no recall advantage over repeating the photos.
  - **My expectation was half right.** Both methods beat `real` on mean recall, but
    `oversample` did not keep the higher macro-F1: the two are tied (0.877 vs
    0.878).
  - **The Bengal harm is much smaller on test.** The direction is the same: Bengal
    recall 0.933 → 0.900 → 0.887, and Bengal photos called Mau 0 → 0.2 → 0.6. But
    the other breeds overall barely move (0.914, 0.908, 0.915). So the large
    validation drop was at least partly specific to those 20 Bengal photos.
  - **Mau is still the weakest breed.** The best baseline finds about 20 of 30
    photos, and most misses go to Bengal (4.2 per seed with `oversample`) and
    Russian Blue (4.2). Seven photos are missed by all 15 models and 10 are found
    by all 15, so, as on validation, a fixed group of photos stays out of reach of
    methods that re-use the same 15 photos.
  - **Reference for later meetings:** Egyptian Mau recall 0.673 and macro-F1 0.877
    (`oversample`). A synthetic method has to beat this, not only `real`.

### Follow-up: one change to `augment()`

- **The change:** remove the extra `RandomResizedCrop(256, scale 0.6–1.0)` and keep
  everything else (rotation, colour, blur). The pipeline's own crop (0.75–1.0)
  still runs on every photo. The variant is `AUGMENT_NO_CROP` in
  [balance.py](src/synthdata/balance.py), chosen with `SYNTHDATA_AUGMENT=no-crop`;
  without the variable `augment()` is unchanged, so `m1-augment` still reproduces.
- **Why this change:** above, `augment` cost Bengal the most (Bengal recall 0.720,
  3.0 Bengal photos called Mau per seed) and the examples showed the crop can cut
  off the head. A zoomed-in patch of spotted coat looks like a Bengal too, so my
  hypothesis was: without the crop, fewer Bengal photos are called Mau, and Mau
  recall stays about the same.
- **A control was needed.** `m1-augment` was trained on an RTX 4060 Ti, this
  follow-up on an RTX 4070 Ti SUPER. Training the unchanged `augment()` again on
  the new GPU (`m1-augment-local`) gives recall 0.690 instead of 0.700 and
  macro-F1 0.877 instead of 0.882 (seeds 1 and 3 differ). So the GPU alone moves
  the means by about 0.01, and I compare the new run with this control, not with
  `m1-augment`.
- **Commands:**

  ```bash
  uv run synth-train --name m1-augment-local --method augment --tag augment=default --tag gpu=same-as-no-crop
  SYNTHDATA_AUGMENT=no-crop uv run synth-train --name m1-augment-nocrop --method augment --tag augment=no-crop
  uv run python evidence/m1_report.py val crop
  uv run python evidence/m1_report.py examples
  ```

- **What the change does to the images** ([sheet](evidence/m1-crop-examples.jpg):
  first column the original, then 4 draws with the crop, then 4 without): with the
  crop the cat is zoomed in and fills the frame, and in row 1 part of the head is
  cut; without it the whole cat and its original framing stay, with black
  rotation corners as before.
- **Results on validation** (5 seeds, same GPU, 20 Mau photos):

  | Seed | Mau recall: oversample | augment | no-crop | Macro-F1: oversample | augment | no-crop |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.650 | 0.650 | 0.650 | 0.885 | 0.879 | 0.879 |
  | 1 | 0.600 | 0.650 | 0.600 | 0.878 | 0.866 | 0.866 |
  | 2 | 0.650 | 0.650 | 0.650 | 0.891 | 0.865 | 0.897 |
  | 3 | 0.750 | 0.800 | 0.750 | 0.912 | 0.886 | 0.892 |
  | 4 | 0.700 | 0.700 | 0.650 | 0.904 | 0.892 | 0.891 |
  | **Mean** | **0.670** | **0.690** | **0.660** | **0.894** | **0.877** | **0.885** |
  | SD | 0.057 | 0.065 | 0.055 | 0.014 | 0.012 | 0.013 |

  | Mean over seeds | oversample | augment | no-crop |
  | --- | ---: | ---: | ---: |
  | Mean recall of the other 7 breeds | 0.929 | 0.907 | 0.920 |
  | Bengal recall | 0.820 | 0.720 | 0.760 |
  | Bengal photos called Egyptian Mau | 1.2 | 3.0 | 2.4 |
  | Egyptian Mau precision | 0.919 | 0.822 | 0.847 |

  ![Validation results with and without the crop](evidence/m1-crop-val-results.png)

  Files: [per seed](evidence/m1-crop-val-seeds.csv),
  [summary](evidence/m1-crop-val-summary.csv),
  [paired differences](evidence/m1-crop-val-differences.csv),
  [recall per breed](evidence/m1-crop-val-breed-recall.csv),
  [per Mau photo](evidence/m1-crop-val-mau-photos.csv).
- **Effect of the change:**
  - **The crop is part of the Bengal cost, but not all of it.** Without it,
    Bengal recall rises 0.720 → 0.760 and Bengal photos called Mau fall 3.0 → 2.4;
    the other 7 breeds gain +0.013 (up in 4 seeds, tied in 1). Still, `oversample`
    is better on all of these (Bengal 0.820, 1.2 called Mau), so rotation, colour
    and blur on top of repetition also move the Mau/Bengal boundary.
  - **The crop also brought the small recall gain.** Mau recall falls by 0.03
    (down in 3 seeds, tied in 2, never up), which is 0.6 of a photo. Most of it is
    one photo: `Egyptian_Mau_171` (the cat behind wire) is found in 4 of 5 seeds
    with the crop and 1 of 5 without. A zoomed view of the coat seems to help on
    such photos, which fits the Bengal cost: the crop teaches "spotted coat =
    Mau", which helps some Mau photos and hurts Bengal.
  - **Macro-F1 barely moves** (+0.008: up in 2 seeds, down by 0.001 or less in 3).
    Without the crop `augment` sits between the two others on every metric and
    still has lower macro-F1 than `oversample` in 4 of 5 seeds.
  - **My hypothesis was half right:** fewer Bengal photos are called Mau, but Mau
    recall did not stay the same. All effects are under one photo per seed, of the
    same size as the 0.01 GPU difference, so they are a direction, not a proven
    result.
- **What this changes:** nothing in the choices. Neither `augment` variant beats
  `oversample` on the trade-off, so `oversample` stays the Meeting 1 reference.
  Because this is a check of one setting and not a new selection, I did not run
  `synth-test` on `m1-augment-nocrop` or `m1-augment-local`; the test set stays
  for the runs chosen before.

## Meeting 2 — Text-to-image generation

- **Question:** Can 55 Egyptian Mau images generated from text alone beat
  `oversample` (validation Mau recall 0.670, macro-F1 0.894), and which
  generation setting matters?
- **Prompts:** Meeting 1 left a fixed group of Mau photos unsolved, and by eye
  they were a small cat in a room, a warm-coloured head close-up, and a curled-up
  bronze cat. So `m2-base` cycles through four prompts, one aimed at each of those
  looks plus one "typical" silver Mau (image *i* uses prompt *i* mod 4):

  1. `a photo of an Egyptian Mau cat, silver coat with distinct black spots, green eyes, sitting indoors`
  2. `close-up photo of the head of an Egyptian Mau cat, spotted coat, warm light`
  3. `a photo of a bronze Egyptian Mau cat curled up on a sofa, spotted coat`
  4. `a small Egyptian Mau cat in a living room, full body, spotted silver coat`

  Negative prompt: the default (`illustration, painting, cartoon, text,
  watermark, multiple cats, deformed animal, extra limbs`).
- **Setting changed in each pool (one at a time):** every pool uses the same
  prompts and the same seeds (1000 + *i*), so image *i* of one pool is the
  "same" image as image *i* of another, with one setting changed.

  | Pool | Changed from `m2-base` | Why |
  | --- | --- | --- |
  | `m2-base` | – (SD 1.5, DPM, 30 steps, guidance 7.5) | starting point |
  | `m2-guidance-3` | guidance 7.5 → 3 | looser, more varied images? |
  | `m2-guidance-12` | guidance 7.5 → 12 | follows the prompt more strictly |
  | `m2-steps-15` | 30 → 15 steps | does a cheaper sampler lose quality? |
  | `m2-one-prompt` | four prompts → prompt 1 only | does prompt variety matter? |
  | `m2-sdxl-turbo` | SD 1.5 → SDXL-Turbo (4 steps, guidance 0) | another, more photographic model |

- **Commands:** generation and training ran on Google Colab (T4), with
  [m2_colab.ipynb](m2_colab.ipynb). `PROMPTS` stands for the four `--prompt`
  options above.

  ```bash
  uv run synth-generate --name m2-base $PROMPTS
  uv run synth-train --name m2-base --method synthetic --pool m2-base --tag model=sd15
  uv run synth-generate --name m2-guidance-3 $PROMPTS --guidance 3
  uv run synth-train --name m2-guidance-3 --method synthetic --pool m2-guidance-3 --tag guidance=3
  uv run synth-generate --name m2-guidance-12 $PROMPTS --guidance 12
  uv run synth-train --name m2-guidance-12 --method synthetic --pool m2-guidance-12 --tag guidance=12
  uv run synth-generate --name m2-steps-15 $PROMPTS --steps 15
  uv run synth-train --name m2-steps-15 --method synthetic --pool m2-steps-15 --tag steps=15
  uv run synth-generate --name m2-one-prompt --prompt "<prompt 1>"
  uv run synth-train --name m2-one-prompt --method synthetic --pool m2-one-prompt --tag prompts=1
  uv run synth-generate --name m2-sdxl-turbo $PROMPTS --model sdxl-turbo
  uv run synth-train --name m2-sdxl-turbo --method synthetic --pool m2-sdxl-turbo --tag model=sdxl-turbo
  uv run python evidence/m2_report.py val
  uv run python evidence/m2_report.py sheet
  ```

- **Contact sheets:** [base](pools/m2-base/contact-sheet.jpg),
  [guidance 3](pools/m2-guidance-3/contact-sheet.jpg),
  [guidance 12](pools/m2-guidance-12/contact-sheet.jpg),
  [steps 15](pools/m2-steps-15/contact-sheet.jpg),
  [one prompt](pools/m2-one-prompt/contact-sheet.jpg),
  [SDXL-Turbo](pools/m2-sdxl-turbo/contact-sheet.jpg). I looked at all 110
  images of every pool, not only the first 24.
  [Same seeds in every pool](evidence/m2-pools-same-seeds.jpg) (one row per
  pool, one column per image number) shows what each setting changes.

  ![Same seeds in every pool](evidence/m2-pools-same-seeds.jpg)

  What the images look like, and the failure types I name:
  - **Good:** prompt 1 and prompt 4 in SD 1.5 give silver cats with black spots,
    large ears and often green eyes, close to the real breed (`m2-base` 0000,
    0003, 0064, 0080, 0103). Prompt 4 really gives small cats in a room, which
    the training photos lack.
  - **Stripes instead of spots (tabby):** the most common failure. Many cats have
    mackerel-tabby stripes on the body or legs, which the real breed does not
    (`m2-base` 0030, 0066, 0015). It is worst for prompt 3 ("bronze … curled
    up"): "bronze" turns into an ordinary brown tabby on a sofa.
  - **Bengal / leopard look:** large dark blotches or rosettes instead of small
    spots (`m2-base` 0028, 0072, 0091). This is the dangerous failure, because
    Bengal is the breed Mau is confused with.
  - **Wrong eyes in close-ups:** prompt 2 gives yellow-amber eyes and heavy dark
    face stripes instead of green eyes; some are extreme close-ups of one eye
    (0017, 0037).
  - **Deformed or no cat:** a melted head (0077), a cat merged with a leopard
    blanket (0069), two cats despite the negative prompt (0027). Image 0043 in
    `m2-guidance-3` and `m2-steps-15` is a person in a long coat, not a cat.
  - **Blocked:** `m2-steps-15` 0103 came out black (safety filter), so that pool
    has 109 usable images; the run still draws 55.

  What each setting changes, by eye:
  - **Guidance 3:** softer, less saturated images, weaker and fuzzier spots, more
    ordinary grey tabbies and more broken anatomy (two cats, the person).
  - **Guidance 12:** the same compositions as `m2-base` but sharper and more
    contrasted; spots are bolder and the coat looks more like a Mau.
  - **Steps 15:** almost indistinguishable from `m2-base`, with the same seeds.
  - **One prompt:** the most "textbook" pool — nearly all silver spotted cats
    with green eyes — but no close-ups, no bronze cats and fewer small cats.
  - **SDXL-Turbo:** the most photographic, but almost no variety: each prompt
    gives nearly the same image every time (same pose, same framing, same
    living room). Prompts 2 and 3 give brown tabbies with yellow eyes rather than
    Mau.

- **Results on validation:** 5 seeds, 20 Egyptian Mau photos (one photo =
  0.05 recall).

  | Seed | oversample | base | guidance 3 | guidance 12 | steps 15 | one prompt | sdxl-turbo |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.650 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.750 |
  | 1 | 0.600 | 0.800 | 0.800 | 0.850 | 0.800 | 0.750 | 0.750 |
  | 2 | 0.650 | 0.800 | 0.750 | 0.750 | 0.800 | 0.700 | 0.650 |
  | 3 | 0.750 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 |
  | 4 | 0.700 | 0.800 | 0.850 | 0.800 | 0.800 | 0.850 | 0.800 |
  | **Mau recall** | **0.670** | **0.800** | **0.800** | **0.800** | **0.800** | **0.780** | **0.750** |
  | SD | 0.057 | 0.000 | 0.035 | 0.035 | 0.000 | 0.057 | 0.061 |
  | **Macro-F1** | **0.894** | **0.901** | **0.898** | **0.907** | **0.905** | **0.906** | **0.898** |
  | Other 7 breeds' recall | 0.929 | 0.916 | 0.913 | 0.923 | 0.920 | 0.924 | 0.920 |
  | Bengal recall | 0.820 | 0.840 | 0.810 | 0.860 | 0.840 | 0.850 | 0.860 |
  | Other photos called Mau | 1.2 | 1.0 | 1.6 | 0.4 | 1.0 | 1.0 | 0.8 |
  | Mau precision | 0.919 | 0.941 | 0.910 | 0.976 | 0.941 | 0.940 | 0.952 |

  ![Validation results](evidence/m2-val-results.png)

  Files: [per seed](evidence/m2-val-seeds.csv),
  [summary](evidence/m2-val-summary.csv),
  [paired differences](evidence/m2-val-differences.csv),
  [recall per breed](evidence/m2-val-breed-recall.csv),
  [per Mau photo](evidence/m2-val-mau-photos.csv).

- **What I see:**
  - **Text-to-image clearly beats `oversample` on Mau recall.** Every SD 1.5
    pool reaches 0.800, +0.13 over `oversample` (about 2.6 more of the 20
    photos), and is ahead in all 5 seeds. Macro-F1 also rises slightly (+0.004
    to +0.013), so the gain does not come from calling everything Mau: Mau
    precision is higher and Bengal recall does not fall, except for guidance 3
    (precision 0.910 vs 0.919, Bengal −0.01).
  - **The gain is on specific photos.** `Egyptian_Mau_15` (the small cat in a
    room, missed by every Meeting 1 model) is now right in 5/5 seeds with
    `m2-base`; `_11` and `_148` go from 1/5 and 2/5 to 5/5. This fits the
    reason for prompt 4. `_131` and `_155` stay wrong in every run, as in
    Meeting 1: the warm head close-up and the curled-up bronze cat are exactly
    the prompts that the model drew worst (yellow-eyed tabbies), so it is no
    surprise they did not help.
  - **Fewer Mau photos called Russian Blue or Abyssinian** (2.0 → 1.0 each per
    seed), while confusion with Bengal barely moves (2.4 → 2.0).
  - **The SD 1.5 settings barely matter.** Guidance 3, guidance 12 and 15 steps
    all give the same mean recall (0.800); the differences in macro-F1 (≤0.006
    from `m2-base`) are below one photo and change sign between seeds. Guidance
    12 has the best macro-F1, Bengal recall and Mau precision, but by 0.4–1
    photo per seed. Guidance 3 is the only one slightly worse on every metric,
    which matches its weaker spots and broken images. 15 steps changes nothing
    measurable, so the cheaper sampler is enough.
  - **Variety matters more than image quality.** SDXL-Turbo gives the most
    photographic images but the lowest recall (0.750, −0.05 vs `m2-base`, down
    in 3 seeds, never up), and one prompt is also lower (0.780, more spread).
    Both pools are less varied — SDXL-Turbo nearly repeats one image per
    prompt — so 55 images carry less new information than 55 varied ones.
  - **Limits.** As in Meeting 1, 20 photos and 5 training seeds; also, all
    pools share one generation seed range, so a second set of generated images
    could move the small differences between settings.

- **Pool I take forward, and why:** `m2-base`. On validation the four SD 1.5
  pools tie on Mau recall (0.800), and `m2-base` is the most stable one (0.800
  in all 5 seeds). The differences in macro-F1 between them are smaller than
  one photo and not consistent across seeds, so none of the changed settings is
  shown to be better than the defaults; I keep the default setting rather than
  pick the highest mean from noise.

- **Its test result, compared with the baselines:** 30 Egyptian Mau test photos
  (one photo = 0.033 recall).

  ```bash
  uv run synth-test --run m2-base
  uv run python evidence/m2_report.py test
  ```

  | Seed | Mau recall: real | oversample | augment | **m2-base** | Macro-F1: real | oversample | augment | **m2-base** |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.433 | 0.667 | 0.633 | 0.800 | 0.850 | 0.874 | 0.885 | 0.892 |
  | 1 | 0.500 | 0.633 | 0.600 | 0.800 | 0.853 | 0.873 | 0.855 | 0.900 |
  | 2 | 0.467 | 0.667 | 0.633 | 0.633 | 0.860 | 0.886 | 0.889 | 0.869 |
  | 3 | 0.433 | 0.700 | 0.667 | 0.733 | 0.850 | 0.891 | 0.882 | 0.887 |
  | 4 | 0.667 | 0.700 | 0.633 | 0.833 | 0.869 | 0.862 | 0.877 | 0.900 |
  | **Mean** | **0.500** | **0.673** | **0.633** | **0.760** | **0.857** | **0.877** | **0.878** | **0.889** |
  | SD | 0.097 | 0.028 | 0.024 | 0.080 | 0.008 | 0.011 | 0.013 | 0.013 |

  | Mean over seeds | real | oversample | augment | m2-base |
  | --- | ---: | ---: | ---: | ---: |
  | Other 7 breeds' recall | 0.914 | 0.908 | 0.915 | 0.909 |
  | Bengal recall | 0.933 | 0.900 | 0.887 | 0.927 |
  | Other photos called Mau | 0.0 | 0.2 | 1.0 | 0.8 |
  | Mau precision | 1.000 | 0.991 | 0.950 | 0.964 |
  | Mau photos called Bengal | 9.0 | 4.2 | 4.8 | 4.0 |
  | Mau photos called Russian Blue | 5.2 | 4.2 | 4.4 | 2.2 |

  ![Test results](evidence/m2-test-results.png)

  Files: [per seed](evidence/m2-test-seeds.csv),
  [summary](evidence/m2-test-summary.csv),
  [paired differences](evidence/m2-test-differences.csv),
  [recall per breed](evidence/m2-test-breed-recall.csv),
  [per Mau photo](evidence/m2-test-mau-photos.csv).

  - **The gain holds on test, but smaller.** Mau recall 0.760 vs 0.673 for
    `oversample`: +0.087, about 2.6 more of the 30 photos, against +0.13 on
    validation. It is up in 4 of 5 seeds; in seed 2 it is 0.633, one photo below
    `oversample`. The spread between seeds is much larger than on validation
    (SD 0.080 vs 0.000), so the synthetic images make training less stable on
    these photos.
  - **No harm to the other breeds.** Macro-F1 is the best of all runs so far
    (0.889, +0.012 vs `oversample`, up in 3 of 5 seeds), the other breeds' recall
    is unchanged (0.909 vs 0.908), and Bengal recall is even higher (0.927 vs
    0.900). Mau precision drops a little (0.991 → 0.964, 0.6 more false Mau per
    seed).
  - **Where the gain comes from:** mostly Mau photos no longer called Russian
    Blue (4.2 → 2.2 per seed); confusion with Bengal stays (4.2 → 4.0). Several
    photos missed by every Meeting 1 model are now sometimes found
    (`Egyptian_Mau_21`, `_47`, `_51`, `_70`), but three (`_215`, `_58`, `_69`)
    are still missed by every model.
  - **New reference for later meetings:** Mau recall 0.760, macro-F1 0.889
    (`m2-base`).

## Meeting 3 — Generation from training photos

- **Question:** How close to the real photos should the synthetic images be?
  Both modes start from the 15 Egyptian Mau training photos (image *i* uses
  photo *i* mod 15), so the question is whether staying near those photos
  beats the purely text-made `m2-base` (validation Mau recall 0.800,
  macro-F1 0.901), which is the reference here.
- **img2img strength values and IP-Adapter scale values tried:** strength 0.3,
  0.5, 0.7, 0.9 and scale 0.3, 0.5, 0.7, 1.0, from "almost the photo" to
  "almost a new image". Everything else is the same as in `m2-base`: SD 1.5,
  DPM, 30 steps, guidance 7.5, seeds 1000 + *i*, the default negative prompt and
  the same four prompts, so the only change is how much the photo steers the
  image. With strength *s*, img2img runs only 30 × *s* of the steps (9, 15, 21,
  27). Since 15 and 4 share no factor, every photo is paired with every prompt.
- **Commands:** generation and training ran locally on an RTX 4070 Ti SUPER.
  `PROMPTS` stands for the four `--prompt` options of `m2-base`.

  ```bash
  uv run synth-generate --name m3-strength-0.5 --mode img2img --strength 0.5 $PROMPTS
  uv run synth-train --name m3-strength-0.5 --method synthetic --pool m3-strength-0.5 \
      --tag mode=img2img --tag strength=0.5
  uv run synth-generate --name m3-ip-0.5 --mode ip-adapter --ip-adapter-scale 0.5 $PROMPTS
  uv run synth-train --name m3-ip-0.5 --method synthetic --pool m3-ip-0.5 \
      --tag mode=ip-adapter --tag scale=0.5
  # the same for strength 0.3, 0.7, 0.9 and scale 0.3, 0.7, 1.0
  uv run python evidence/m3_report.py val
  uv run python evidence/m3_report.py sheet
  ```

- **Contact sheets** (each pair is the source photo, then the result):
  [strength 0.3](pools/m3-strength-0.3/contact-sheet.jpg),
  [0.5](pools/m3-strength-0.5/contact-sheet.jpg),
  [0.7](pools/m3-strength-0.7/contact-sheet.jpg),
  [0.9](pools/m3-strength-0.9/contact-sheet.jpg);
  [scale 0.3](pools/m3-ip-0.3/contact-sheet.jpg),
  [0.5](pools/m3-ip-0.5/contact-sheet.jpg),
  [0.7](pools/m3-ip-0.7/contact-sheet.jpg),
  [1.0](pools/m3-ip-1.0/contact-sheet.jpg).
  [Same samples in every pool](evidence/m3-pools-same-samples.jpg) (top row
  the source photo, then one row per pool) shows what each setting changes. I
  looked at the 24 images of every contact sheet and at this grid.

  ![Same samples in every pool](evidence/m3-pools-same-samples.jpg)

  - **Strength 0.3:** near copies. Pose, background, coat and even the
    photographer's signature (samples 5 and 20) stay; the model only smooths
    the fur a little. These images add almost nothing that `oversample` did not.
  - **Strength 0.5:** the same photo with a new surface: sharper, more
    contrasted spots, slightly changed faces and backgrounds. Still clearly the
    same 15 cats in the same 15 poses.
  - **Strength 0.7:** the rough layout of the photo stays, but pose, scene and
    framing change, so the cats look new. The coat colour of the photo often
    stays (the bronze cat of 0001), but not always (the bronze cat of 0012
    turns silver with black spots). Failures appear: a cat turned into a ceramic
    figurine with an ornament (0014), melted faces (0003, 0010), giant ears
    (0021), and stripes instead of spots (0011, 0015).
  - **Strength 0.9:** almost a text-to-image picture; only a rough colour scheme
    of the photo is left. The `m2-base` failures return: leopard blotches
    (0003, 0012), extreme close-ups of a yellow-eyed face (0001, 0021), a cat
    cut off by the frame (0005). One image (0051, from `Egyptian_Mau_134`) was
    blocked by the safety filter, so the pool has 109 usable images.
  - **IP-Adapter, any scale:** the source photo steers colours and sometimes the
    background (the brick wall and fence of sample 6), but not the pose. Most
    cats sit facing the camera, with exaggerated, very black spots, huge ears and
    a thin "oriental" body: a caricature of the breed rather than the cat in the
    photo. At 0.3 the images still look like `m2-base` with varied rooms; from
    0.5 up they become more uniform (the same sitting pose again and again) and
    more cartoon-like, and 1.0 adds nothing visible over 0.7. Four images of
    scale 1.0 (0029, 0044, 0089, 0104) were blocked by the safety filter, all
    from the same photo, `Egyptian_Mau_192`, so the photo itself triggers it;
    that pool has 106 usable images.

- **Results on validation:** 5 seeds, 20 Egyptian Mau photos (one photo = 0.05
  recall).

  | Seed | oversample | t2i base | img2img 0.3 | 0.5 | 0.7 | 0.9 | ip 0.3 | 0.5 | 0.7 | 1.0 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.650 | 0.800 | 0.700 | 0.750 | 0.850 | 0.800 | 0.850 | 0.750 | 0.750 | 0.750 |
  | 1 | 0.600 | 0.800 | 0.650 | 0.700 | 0.750 | 0.800 | 0.750 | 0.650 | 0.650 | 0.700 |
  | 2 | 0.650 | 0.800 | 0.750 | 0.750 | 0.750 | 0.800 | 0.750 | 0.700 | 0.650 | 0.650 |
  | 3 | 0.750 | 0.800 | 0.750 | 0.800 | 0.850 | 0.850 | 0.850 | 0.800 | 0.800 | 0.800 |
  | 4 | 0.700 | 0.800 | 0.750 | 0.800 | 0.850 | 0.800 | 0.800 | 0.700 | 0.700 | 0.750 |
  | **Mau recall** | **0.670** | **0.800** | **0.720** | **0.760** | **0.810** | **0.810** | **0.800** | **0.720** | **0.710** | **0.730** |
  | SD | 0.057 | 0.000 | 0.045 | 0.042 | 0.055 | 0.022 | 0.050 | 0.057 | 0.065 | 0.057 |
  | **Macro-F1** | **0.894** | **0.901** | **0.890** | **0.899** | **0.906** | **0.902** | **0.904** | **0.893** | **0.890** | **0.894** |
  | Other 7 breeds' recall | 0.929 | 0.916 | 0.916 | 0.920 | 0.920 | 0.916 | 0.919 | 0.919 | 0.917 | 0.919 |
  | Bengal recall | 0.820 | 0.840 | 0.800 | 0.810 | 0.840 | 0.840 | 0.870 | 0.850 | 0.850 | 0.860 |
  | Other photos called Mau | 1.2 | 1.0 | 1.4 | 1.4 | 1.0 | 1.0 | 0.4 | 0.6 | 0.6 | 0.8 |
  | Mau photos called Bengal | 2.4 | 2.0 | 2.2 | 1.6 | 1.4 | 2.0 | 1.6 | 2.4 | 2.4 | 2.2 |
  | Mau precision | 0.919 | 0.941 | 0.913 | 0.917 | 0.942 | 0.942 | 0.978 | 0.962 | 0.965 | 0.949 |

  ![Validation results](evidence/m3-val-results.png)

  ![Recall and macro-F1 against strength and scale](evidence/m3-val-sweeps.png)

  The sweep plots show each setting against the Meeting 2 pool (`t2i base`) and
  the three Meeting 1 baselines (`real`, `oversample`, `augment`).

  Files: [per seed](evidence/m3-val-seeds.csv),
  [summary](evidence/m3-val-summary.csv),
  [paired differences](evidence/m3-val-differences.csv),
  [recall per breed](evidence/m3-val-breed-recall.csv),
  [per Mau photo](evidence/m3-val-mau-photos.csv).

- **What I see:**
  - **img2img: the further from the photo, the better, up to 0.7.** Mau recall
    rises steadily with strength: 0.720 → 0.760 → 0.810 → 0.810, and macro-F1
    with it (0.890 → 0.906, then 0.902). Near copies (0.3) beat `oversample`
    only slightly (+0.05, up in 4 seeds) and lose to `m2-base` in all 5 seeds
    (−0.08) and on macro-F1 in all 5. This is the main answer to the question:
    images that stay too close to the 15 photos behave like oversampling,
    because they show the classifier the same cats again.
  - **img2img 0.7 and 0.9 tie with `m2-base`.** Both are +0.01 on Mau recall
    (0.2 of a photo); 0.7 is up in 3 seeds and down in 2, 0.9 is tied in 4. Both
    beat `oversample` in all 5 seeds (+0.14). So keeping the real colours and
    layout (0.7) is not clearly better on validation than drawing from text,
    but it is not worse either, and 0.7 has the fewest Mau photos called Bengal
    of all runs (1.4 per seed, against 2.0 for `m2-base`).
  - **IP-Adapter: weaker is better.** Scale 0.3 equals `m2-base` (0.800, two
    seeds up, two down, one tied) and has the best Mau precision of all runs
    (0.978, only 0.4 other photos called Mau). From 0.5 up recall falls to
    0.71–0.73, below `m2-base` in 4 of 5 seeds and only 0.04–0.06 above
    `oversample`. This fits the contact sheets: a stronger image prompt makes
    the cats more uniform and more cartoon-like, not closer to the real photos.
  - **Which photos change.** `Egyptian_Mau_15` (the small cat in a room) is found
    in 5/5 seeds by `m2-base` and img2img 0.9, but only 2/5 by 0.7 and 0/5 by 0.3
    and 0.5: the photo-based pools keep the framing of the training photos, which
    have no small cat in a room. `Egyptian_Mau_171` goes the other way (0/5 for
    `m2-base`, 3/5 for img2img 0.5 and 0.7 and for IP 1.0). `_131` and `_155`
    are still missed by every run.
  - **Limits.** As before, 20 photos and 5 training seeds, so differences below
    0.05 recall are within one photo. All pools reuse the seeds and prompts of
    `m2-base`, so they are paired comparisons, but one set of generated images
    per setting.

- **How close to the real photos should the images be?**

  ![Near copies and new poses from the same training photos](evidence/m3-how-close.jpg)

  Each row starts from one training photo (left); the last row shows two
  validation photos discussed below (`uv run python evidence/m3_report.py
  examples`). Near copies do not help. At strength 0.3 the image is the
  training photo again, down to the photographer's signature (row 1,
  `Egyptian_Mau_124`), so the classifier sees the same 15 cats in the same 15
  poses, and the result (Mau recall 0.720) is close to `oversample` (0.670),
  which repeats those photos. What helps is a new pose and scene: at strength
  0.7 the cat of row 2 lies on a bed instead of sitting on a chair, and the cat
  of row 3 gets a new body and framing, and recall rises to 0.810, shared best
  of the meeting with 0.9. Going further (0.9) gives the same recall, because the images
  are then almost text-made: row 2 becomes a close-up face that ignores the
  photo, as in `m2-base`. Getting away from the photo also brings failures:
  row 4 at 0.7 is a ceramic figurine with a cat's head. IP-Adapter at 0.3
  (last column) draws a new cat, mostly in a new room (rows 2–4), and ties with
  `m2-base`; a
  stronger scale makes the cats more uniform and lowers recall. The validation
  photos show where closeness costs something: `Egyptian_Mau_15`, a small cat on
  a bed in a room, is found in 5/5 seeds by `m2-base` and strength 0.9, 2/5 by
  0.7 and 0/5 by 0.3 and 0.5, because pools close to the training photos keep
  their studio framing. In the other direction, `Egyptian_Mau_171`, a cat in a
  wire cage, is found 3/5 by strength 0.5 and 0.7 and 0/5 by `m2-base`; one
  training photo shows a cat on a wire fence in front of a brick wall, and those
  pools keep that scene, but this link is my guess, not something I tested. So
  the answer is: images should be far enough from the photos to show new poses
  and scenes (strength 0.7, or a weak IP-Adapter), but staying near them adds
  little beyond what text alone gives.

- **Best run of each mode, chosen on validation before testing:**
  - **img2img: `m3-strength-0.7`.** It ties with 0.9 on Mau recall (0.810) and
    has the higher macro-F1 (0.906 vs 0.902), the fewest Mau photos called
    Bengal, and it is the only img2img run that beats `oversample` in all 5
    seeds on both recall and macro-F1. It also answers the question of this
    meeting better than 0.9, which is nearly a text-to-image picture. The gap to
    0.9 is below one photo, so this is a close call.
  - **IP-Adapter: `m3-ip-0.3`.** Clearly the best scale: 0.800 against
    0.710–0.730 for the others, with the best Mau precision.

- **Test results:** 30 Egyptian Mau test photos (one photo = 0.033 recall).

  ```bash
  uv run synth-test --run m3-strength-0.7
  uv run synth-test --run m3-ip-0.3
  uv run python evidence/m3_report.py test
  ```

  | Seed | Mau recall: oversample | t2i base | **img2img 0.7** | **ip 0.3** | Macro-F1: oversample | t2i base | **img2img 0.7** | **ip 0.3** |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.667 | 0.800 | 0.833 | 0.700 | 0.874 | 0.892 | 0.900 | 0.887 |
  | 1 | 0.633 | 0.800 | 0.767 | 0.800 | 0.873 | 0.900 | 0.879 | 0.879 |
  | 2 | 0.667 | 0.633 | 0.800 | 0.767 | 0.886 | 0.869 | 0.896 | 0.900 |
  | 3 | 0.700 | 0.733 | 0.700 | 0.700 | 0.891 | 0.887 | 0.883 | 0.891 |
  | 4 | 0.700 | 0.833 | 0.733 | 0.767 | 0.862 | 0.900 | 0.875 | 0.892 |
  | **Mean** | **0.673** | **0.760** | **0.767** | **0.747** | **0.877** | **0.889** | **0.887** | **0.890** |
  | SD | 0.028 | 0.080 | 0.053 | 0.045 | 0.011 | 0.013 | 0.011 | 0.008 |

  | Mean over seeds | real | oversample | augment | t2i base | img2img 0.7 | ip 0.3 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Mau recall | 0.500 | 0.673 | 0.633 | 0.760 | 0.767 | 0.747 |
  | Macro-F1 | 0.857 | 0.877 | 0.878 | 0.889 | 0.887 | 0.890 |
  | Other 7 breeds' recall | 0.914 | 0.908 | 0.915 | 0.909 | 0.904 | 0.910 |
  | Bengal recall | 0.933 | 0.900 | 0.887 | 0.927 | 0.880 | 0.913 |
  | Other photos called Mau | 0.0 | 0.2 | 1.0 | 0.8 | 1.2 | 0.2 |
  | Mau precision | 1.000 | 0.991 | 0.950 | 0.964 | 0.951 | 0.991 |
  | Mau photos called Bengal | 9.0 | 4.2 | 4.8 | 4.0 | 3.8 | 4.8 |
  | Mau photos called Russian Blue | 5.2 | 4.2 | 4.4 | 2.2 | 2.2 | 1.6 |

  ![Test results](evidence/m3-test-results.png)

  Files: [per seed](evidence/m3-test-seeds.csv),
  [summary](evidence/m3-test-summary.csv),
  [paired differences](evidence/m3-test-differences.csv),
  [recall per breed](evidence/m3-test-breed-recall.csv),
  [per Mau photo](evidence/m3-test-mau-photos.csv).

  - **Both chosen runs beat the Meeting 1 baselines.** Against `oversample`,
    img2img 0.7 gains +0.093 Mau recall (up in 4 seeds, tied in 1) and IP 0.3
    gains +0.073 (up in 4, tied in 1); IP 0.3 also has higher macro-F1 in all 5
    seeds (+0.013).
  - **Neither beats `m2-base`.** img2img 0.7 is +0.007 on Mau recall (0.2 of a
    photo; up in 2 seeds, down in 3) and IP 0.3 is −0.013 (up in 1, down in 3).
    Macro-F1 is the same within 0.003. As on validation, starting from the
    training photos does not help more than drawing from text alone.
  - **The two modes fail differently.** img2img 0.7 costs Bengal: Bengal recall
    0.880 (−0.047 vs `m2-base`, down in 4 seeds) and 1.2 other photos called Mau
    per seed. IP 0.3 keeps the other breeds safe: Mau precision 0.991 (the same
    as `oversample`), no Bengal photo called Mau, and the fewest Mau photos called
    Russian Blue (1.6). Its weak point is the opposite: more Mau photos called
    Bengal (4.8 vs 4.0).
  - **Validation versus test.** The ranking held only partly. IP 0.3's high Mau
    precision held (0.978 → 0.991). img2img 0.7's advantage on Mau-vs-Bengal
    confusion did not: on test it calls Bengal photos Mau more often than
    `m2-base`. All three synthetic runs lie within one photo of each other on Mau
    recall, so none can be called best.
  - **Which photos change.** img2img 0.7 finds some photos no other run finds
    (`Egyptian_Mau_84` 3/5, `_58` 1/5), but loses `_70`, which `m2-base` finds
    2/5. `_215` and `_69` are still missed by every model so far.
  - **Answer to the question.** Images should not stay close to the real photos:
    near copies (strength 0.3) behave like oversampling, and the best img2img
    strength is the one that changes pose and scene. Using the photo as a weak
    hint (img2img 0.7, IP 0.3) is as good as text alone but not better.
  - **Reference for Meeting 4:** `m2-base` stays the reference (Mau recall
    0.760, macro-F1 0.889), since neither Meeting 3 run beats it by more than one
    photo.

## Meeting 4 — Editing training photos

- **Question:** Does the classifier need new cats or new backgrounds? In
  Meetings 2 and 3 the model drew the whole cat; here every pixel of the real
  cat is kept and only what surrounds it changes. If backgrounds and framing
  were what the 15 photos lack, these pools should match `m2-base`
  (validation Mau recall 0.800, macro-F1 0.901).
- **Background prompts and outpainting scales tried:**

  | Pool | Mode | Prompt(s) | Setting |
  | --- | --- | --- | --- |
  | `m4-background-one` | inpaint | *sofa* | one scene for all images |
  | `m4-backgrounds` | inpaint | *sofa*, *garden*, *bedroom* | three scenes in turn |
  | `m4-outpaint-1.25` | outpaint | *wide* | scale 1.25 |
  | `m4-outpaint-1.5` | outpaint | *wide* | scale 1.5 |
  | `m4-outpaint-2.0` | outpaint | *wide* | scale 2.0 |

  - *sofa*: `a photo of an Egyptian Mau cat with a spotted coat on a sofa in a living room`
  - *garden*: `a photo of an Egyptian Mau cat with a spotted coat on green grass in a garden`
  - *bedroom*: `a photo of an Egyptian Mau cat with a spotted coat on a bed in a bright bedroom`
  - *wide*: `a wide photo of an Egyptian Mau cat with a spotted coat and its surroundings`

  Everything else is the default: SD 1.5 inpainting model, DPM, 30 steps,
  guidance 7.5, seeds 1000 + *i*. Inpainting starts from 14 photos, because
  the annotation of `Egyptian_Mau_165` marks no cat; outpainting uses all 15.
  I used three scenes, not four, so that with 14 photos every photo meets every
  scene (14 and 4 share a factor, so with four scenes each photo would only
  get two of them).
- **Commands:** generation and training ran locally on an RTX 4070 Ti SUPER.

  ```bash
  uv run synth-generate --name m4-background-one --mode inpaint --prompt "<sofa>"
  uv run synth-generate --name m4-backgrounds --mode inpaint \
      --prompt "<sofa>" --prompt "<garden>" --prompt "<bedroom>"
  uv run synth-generate --name m4-outpaint-1.5 --mode outpaint --outpaint-scale 1.5 \
      --prompt "<wide>"
  uv run synth-train --name m4-background-one --method synthetic --pool m4-background-one \
      --tag mode=inpaint --tag scenes=1
  uv run synth-train --name m4-backgrounds --method synthetic --pool m4-backgrounds \
      --tag mode=inpaint --tag scenes=3
  uv run synth-train --name m4-outpaint-1.5 --method synthetic --pool m4-outpaint-1.5 \
      --tag mode=outpaint --tag scale=1.5
  # the same for outpaint scales 1.25 and 2.0
  uv run python evidence/m4_report.py val
  uv run python evidence/m4_report.py sheet
  uv run python evidence/m4_report.py all
  ```

- **Contact sheets** (each pair is the photo with its mask in red, or the
  photo, then the result):
  [inpaint, one scene](pools/m4-background-one/contact-sheet.jpg),
  [inpaint, three scenes](pools/m4-backgrounds/contact-sheet.jpg),
  [outpaint 1.25](pools/m4-outpaint-1.25/contact-sheet.jpg),
  [1.5](pools/m4-outpaint-1.5/contact-sheet.jpg),
  [2.0](pools/m4-outpaint-2.0/contact-sheet.jpg).
  To count failures I looked at every image of every pool in numbered grids:
  [one scene](evidence/m4-all-background-one.jpg),
  [three scenes](evidence/m4-all-backgrounds.jpg),
  [1.25](evidence/m4-all-outpaint-1.25.jpg),
  [1.5](evidence/m4-all-outpaint-1.5.jpg),
  [2.0](evidence/m4-all-outpaint-2.0.jpg). The counts below are by eye, so
  they are approximate.

  ![The same training photos in every pool](evidence/m4-pools-same-photos.jpg)

  - **The cat is unchanged.** In every inpainted image the cat's pixels are the
    original ones, as the tool puts them back after generation; only a thin fur
    edge is repainted. The photographer's signatures disappear, because they sit
    in the background (`Egyptian_Mau_124`, row 3 above).
  - **Coat fills the background** (inpainting): the most frequent failure.
    Every image from `Egyptian_Mau_144` and `Egyptian_Mau_147` has it — 16 of
    110 in each inpainted pool. These are the photos with the most background
    (86% and 74% of the frame), so the model fills a large empty area with the
    only texture it has been told about: a huge spotted body, as if a second,
    giant cat lay behind the real one (0007, 0008, 0021, 0022). Leopard-print
    sofas and cushions appear in about one image in ten more (0003, 0012, 0068,
    0081 in `m4-background-one`).
  - **Wrong scene:** in `m4-backgrounds` the garden prompt works (green grass,
    0004, 0016, 0019), but the bedroom prompt mostly gives another living room
    with a blanket, so the pool has two kinds of scene, not three.
  - **Blocked:** the safety filter blocked 3 images of `m4-background-one` and 4
    of `m4-backgrounds`, all from one photo, `Egyptian_Mau_117`, and one image
    of `m4-outpaint-1.25` (0097, from `Egyptian_Mau_144`). The runs still draw
    55 usable images.
  - **Photo becomes a picture** (outpainting): when the photo is a studio shot
    on a plain backdrop, the model continues it as a framed print or a box, not
    as a room. This happens to almost every image from the six studio photos —
    roughly 30–35 of 110 at scale 1.25 and 1.5. At 2.0 there are fewer flat
    frames, but more "photo inside a box, window or arch" (0005, 0023, 0034,
    0104). Some frames contain made-up text (0014 at 1.25 and 1.5). Photos taken
    in a real room or garden are extended well (the window blinds of 0001, the
    brick yard of 0006).
  - **Outpainting keeps the old background.** Even when it works, the photo's
    own backdrop stays in the centre around the cat, so the cat is seen on the
    same studio cloth as before, only smaller.

- **Results on validation:** 5 seeds, 20 Egyptian Mau photos (one photo = 0.05
  recall). Earlier runs are repeated for comparison.

  | Seed | oversample | t2i base | img2img 0.7 | inpaint 1 scene | inpaint 3 scenes | outpaint 1.25 | 1.5 | 2.0 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.650 | 0.800 | 0.850 | 0.800 | 0.700 | 0.750 | 0.750 | 0.600 |
  | 1 | 0.600 | 0.800 | 0.750 | 0.650 | 0.650 | 0.600 | 0.550 | 0.550 |
  | 2 | 0.650 | 0.800 | 0.750 | 0.700 | 0.700 | 0.600 | 0.600 | 0.600 |
  | 3 | 0.750 | 0.800 | 0.850 | 0.800 | 0.750 | 0.750 | 0.750 | 0.750 |
  | 4 | 0.700 | 0.800 | 0.850 | 0.700 | 0.750 | 0.650 | 0.650 | 0.650 |
  | **Mau recall** | **0.670** | **0.800** | **0.810** | **0.730** | **0.710** | **0.670** | **0.660** | **0.630** |
  | SD | 0.057 | 0.000 | 0.055 | 0.067 | 0.042 | 0.076 | 0.089 | 0.076 |
  | **Macro-F1** | **0.894** | **0.901** | **0.906** | **0.884** | **0.876** | **0.884** | **0.884** | **0.877** |
  | Other 7 breeds' recall | 0.929 | 0.916 | 0.920 | 0.909 | 0.901 | 0.917 | 0.919 | 0.916 |
  | Bengal recall | 0.820 | 0.840 | 0.840 | 0.750 | 0.720 | 0.820 | 0.790 | 0.780 |
  | Other photos called Mau | 1.2 | 1.0 | 1.0 | 2.6 | 3.2 | 1.4 | 1.6 | 1.4 |
  | Mau precision | 0.919 | 0.941 | 0.942 | 0.853 | 0.818 | 0.907 | 0.892 | 0.899 |

  `real` (0.490, 0.855), `augment` (0.700, 0.882) and IP 0.3 (0.800, 0.904)
  are in the files and the plots.

  ![Validation results](evidence/m4-val-results.png)

  ![Outpainting scale against the other methods](evidence/m4-val-outpaint.png)

  Files: [per seed](evidence/m4-val-seeds.csv),
  [summary](evidence/m4-val-summary.csv),
  [paired differences](evidence/m4-val-differences.csv),
  [recall per breed](evidence/m4-val-breed-recall.csv),
  [per Mau photo](evidence/m4-val-mau-photos.csv),
  [other photos called Mau](evidence/m4-val-false-mau.csv).

- **What I see:**
  - **New backgrounds help a little; new cats help more.** Inpainting raises
    Mau recall over `oversample` by +0.06 (one scene) and +0.04 (three scenes),
    up in 4 seeds and tied in 1. But it stays below `m2-base` (−0.07 and
    −0.09) and lowers macro-F1 below both `oversample` and `m2-base` in all 5
    seeds. So the answer to the question is: the classifier needs new cats more
    than new backgrounds.
  - **Inpainting behaves like strong augmentation, Bengal included.** The
    three-scene pool has almost the same profile as `augment` from Meeting 1:
    Mau recall 0.710 vs 0.700, Bengal recall 0.720 vs 0.720, other photos
    called Mau 3.2 vs 3.0. Both show the same 15 real cats in new contexts, and
    both make the model call more spotted Bengals Mau (Bengal recall −0.09 and
    −0.12 vs `m2-base`, down in 4 and 5 seeds).
  - **Outpainting is oversampling with a frame.** Scale 1.25 equals
    `oversample` on Mau recall (0.670, two seeds up, two down, one tied), and
    larger scales are worse: 0.660 at 1.5 and 0.630 at 2.0, below `oversample`
    in 4 of 5 seeds. The cat gets smaller, keeps its old backdrop, and often
    ends up inside a painted frame, so the added images carry less of the cat
    and no new cat.
  - **Looking for shortcuts.** With one scene, all 55 added Mau images are on a
    sofa, so the classifier could learn "sofa = Mau". The results do not show
    this. The five validation photos that runs call Mau by mistake are all
    Bengals, and none is on a sofa: `Bengal_173` on a carpet by cables,
    `Bengal_156` on cardboard, `Bengal_166` on a cat tree against a blue wall, `Bengal_159` on
    stairs, `Bengal_184` on grass. And three scenes are not better than one;
    they are slightly worse on every metric. The only hint of a scene shortcut
    is `Bengal_184`, the one Bengal on grass, which only the three-scene pool
    (with its garden prompt) calls Mau, in 2 of 5 seeds — one photo, too little
    to call. What the mistakes do share is a spotted coat, and the inpainted
    backgrounds are often spotted too (the coat-fills-background failure and
    the leopard-print sofas). My guess is that the shortcut learned is
    "spotted texture anywhere in the image = Mau", which would explain why
    Bengal suffers; I have not tested this.
  - **Which photos change.** `Egyptian_Mau_15` (the small cat in a room) is
    found 0/5 by both inpainted pools, against 5/5 by `m2-base`: a new
    background does not make the 15 cats look like that cat. Outpainting finds
    it in 1–3 of 5 seeds, as the cat gets smaller in the frame. `_131` and
    `_155` are still missed by every run.
  - **Limits.** As before, 20 photos and 5 seeds; differences below 0.05 are
    within one photo. The failure counts are by eye.

- **Best run of each mode, chosen on validation before testing:**
  - **Inpainting: `m4-background-one`.** It beats three scenes on Mau recall
    (0.730 vs 0.710; up in 2 seeds, tied in 2, down in 1), macro-F1 (higher in
    4 of 5 seeds), Bengal recall and Mau precision. This goes against the idea
    that several scenes should help; the difference is small (0.4 of a photo on
    recall), so the honest reading is that the number of scenes does not matter
    here, not that one scene is better.
  - **Outpainting: `m4-outpaint-1.25`.** It ties with 1.5 on macro-F1 and is
    0.01 ahead on Mau recall (one seed up, four tied), with better Bengal recall
    (0.820 vs 0.790). Recall falls as the scale grows, so the smallest scale is
    the natural choice, but the gap to 1.5 is within one photo.

- **Test results:** 30 Egyptian Mau test photos (one photo = 0.033 recall).

  ```bash
  uv run synth-test --run m4-background-one
  uv run synth-test --run m4-outpaint-1.25
  uv run python evidence/m4_report.py test
  ```

  | Seed | Mau recall: oversample | t2i base | **inpaint 1 scene** | **outpaint 1.25** | Macro-F1: oversample | t2i base | **inpaint 1 scene** | **outpaint 1.25** |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.667 | 0.800 | 0.767 | 0.667 | 0.874 | 0.892 | 0.887 | 0.865 |
  | 1 | 0.633 | 0.800 | 0.733 | 0.600 | 0.873 | 0.900 | 0.887 | 0.860 |
  | 2 | 0.667 | 0.633 | 0.733 | 0.633 | 0.886 | 0.869 | 0.891 | 0.877 |
  | 3 | 0.700 | 0.733 | 0.733 | 0.700 | 0.891 | 0.887 | 0.896 | 0.887 |
  | 4 | 0.700 | 0.833 | 0.767 | 0.700 | 0.862 | 0.900 | 0.875 | 0.870 |
  | **Mean** | **0.673** | **0.760** | **0.747** | **0.660** | **0.877** | **0.889** | **0.887** | **0.872** |
  | SD | 0.028 | 0.080 | 0.018 | 0.043 | 0.011 | 0.013 | 0.008 | 0.010 |

  | Mean over seeds | real | oversample | augment | t2i base | img2img 0.7 | ip 0.3 | inpaint 1 scene | outpaint 1.25 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Mau recall | 0.500 | 0.673 | 0.633 | 0.760 | 0.767 | 0.747 | 0.747 | 0.660 |
  | Macro-F1 | 0.857 | 0.877 | 0.878 | 0.889 | 0.887 | 0.890 | 0.887 | 0.872 |
  | Other 7 breeds' recall | 0.914 | 0.908 | 0.915 | 0.909 | 0.904 | 0.910 | 0.908 | 0.904 |
  | Bengal recall | 0.933 | 0.900 | 0.887 | 0.927 | 0.880 | 0.913 | 0.867 | 0.893 |
  | Other photos called Mau | 0.0 | 0.2 | 1.0 | 0.8 | 1.2 | 0.2 | 1.8 | 0.6 |
  | Mau precision | 1.000 | 0.991 | 0.950 | 0.964 | 0.951 | 0.991 | 0.928 | 0.972 |
  | Mau photos called Bengal | 9.0 | 4.2 | 4.8 | 4.0 | 3.8 | 4.8 | 3.6 | 4.0 |
  | Mau photos called Russian Blue | 5.2 | 4.2 | 4.4 | 2.2 | 2.2 | 1.6 | 2.8 | 4.4 |

  ![Test results](evidence/m4-test-results.png)

  Files: [per seed](evidence/m4-test-seeds.csv),
  [summary](evidence/m4-test-summary.csv),
  [paired differences](evidence/m4-test-differences.csv),
  [recall per breed](evidence/m4-test-breed-recall.csv),
  [per Mau photo](evidence/m4-test-mau-photos.csv),
  [other photos called Mau](evidence/m4-test-false-mau.csv).

  - **Inpainting did better on test than on validation.** Mau recall 0.747
    beats `oversample` in all 5 seeds (+0.073), and so does macro-F1 (+0.010).
    It is now only −0.013 behind `m2-base` (0.4 of a photo; up in 1 seed, tied
    in 1, down in 3) and equal to IP 0.3. It is also the most stable synthetic
    run (SD 0.018, all seeds between 0.733 and 0.767). On validation it was
    0.07 behind `m2-base`, so the validation ranking under-rated it.
  - **The Bengal cost stays.** Bengal recall falls to 0.867, the lowest of all
    runs (−0.060 vs `m2-base`, down in 4 seeds), and other photos called Mau
    rise to 1.8 per seed, the most of all runs; Mau precision is the lowest
    (0.928). Almost all of these are Bengals (`Bengal_7`, `_54`, `_2`), as on
    validation, so the spotted-texture explanation fits the test photos too.
  - **Outpainting stays at the level of `oversample`.** Mau recall 0.660
    (−0.013, tied in 3 seeds, down in 2) and macro-F1 0.872, the lowest of the
    synthetic runs, though it is gentle on the other breeds (Mau precision
    0.972). Its Mau photos called Russian Blue are back at the `oversample`
    level (4.4 vs 2.2 for `m2-base`): without new cats, the confusion with grey
    breeds that new cats fixed in Meeting 2 returns.
  - **Answer to the question.** New backgrounds on the real cats help (on
    test, about as much as new cats), but they come with a cost to Bengal that
    new cats do not have; new framing (outpainting) does not help. The
    classifier gains most from new cats, and new backgrounds are a partial
    substitute.
  - **Reference for the final comparison:** `m2-base` (0.760, 0.889) is still
    the best single run on Mau recall, but inpainting, img2img 0.7 and IP 0.3
    are all within one photo of it.

## Final comparison

- **Runs chosen in Meetings 1–4:** each was chosen on validation and written
  down before its test; no choice was changed after a test result.

  | Meeting | Run | Method | Why it was chosen |
  | --- | --- | --- | --- |
  | 1 | `m1-real` | no added images | baseline (all three are tested) |
  | 1 | `m1-oversample` | repeat the 15 photos | baseline |
  | 1 | `m1-augment` | repeat with stronger augmentation | baseline |
  | 2 | `m2-base` | text-to-image, SD 1.5, four prompts | ties with three other settings, most stable |
  | 3 | `m3-strength-0.7` | img2img from the photos | best img2img on recall and macro-F1 |
  | 3 | `m3-ip-0.3` | IP-Adapter from the photos | clearly best scale |
  | 4 | `m4-background-one` | inpaint a new background | best inpainting, by a small margin |
  | 4 | `m4-outpaint-1.25` | outpaint a wider frame | best outpainting, by a small margin |

- **Commands:** no new tests; everything comes from the saved
  `test-results.json` and `results.json` files.

  ```bash
  uv run python evidence/m5_report.py
  ```

- **Results:** test photos, 30 Egyptian Mau (one photo = 0.033 recall), mean
  and spread over the 5 training seeds.

  | Method | Mau recall | SD | min–max | Macro-F1 | SD | Bengal recall |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | real | 0.500 | 0.097 | 0.433–0.667 | 0.857 | 0.008 | 0.933 |
  | oversample | 0.673 | 0.028 | 0.633–0.700 | 0.877 | 0.011 | 0.900 |
  | augment | 0.633 | 0.024 | 0.600–0.667 | 0.878 | 0.013 | 0.887 |
  | t2i base | 0.760 | 0.080 | 0.633–0.833 | 0.889 | 0.013 | 0.927 |
  | img2img 0.7 | **0.767** | 0.053 | 0.700–0.833 | 0.887 | 0.011 | 0.880 |
  | ip 0.3 | 0.747 | 0.045 | 0.700–0.800 | **0.890** | 0.008 | 0.913 |
  | inpaint 1 scene | 0.747 | 0.018 | 0.733–0.767 | 0.887 | 0.008 | 0.867 |
  | outpaint 1.25 | 0.660 | 0.043 | 0.600–0.700 | 0.872 | 0.010 | 0.893 |

  Differences from the two classical baselines, seed by seed (mean, range, and
  in how many of 5 seeds the method is higher / tied / lower):

  | Method | Mau recall − oversample | Mau recall − augment | Macro-F1 − oversample | Macro-F1 − augment |
  | --- | --- | --- | --- | --- |
  | t2i base | +0.087 (−0.033 to +0.167; 4/0/1) | +0.127 (0 to +0.200; 4/1/0) | +0.012 (−0.017 to +0.038; 3/0/2) | +0.012 (−0.020 to +0.044; 4/0/1) |
  | img2img 0.7 | +0.093 (0 to +0.167; 4/1/0) | +0.133 (+0.033 to +0.200; 5/0/0) | +0.010 (−0.008 to +0.027; 4/0/1) | +0.009 (−0.002 to +0.024; 4/0/1) |
  | ip 0.3 | +0.073 (0 to +0.167; 4/1/0) | +0.113 (+0.033 to +0.200; 5/0/0) | +0.013 (0 to +0.030; 5/0/0) | +0.012 (+0.002 to +0.024; 5/0/0) |
  | inpaint 1 scene | +0.073 (+0.033 to +0.100; 5/0/0) | +0.113 (+0.067 to +0.133; 5/0/0) | +0.010 (+0.004 to +0.014; 5/0/0) | +0.009 (−0.002 to +0.031; 4/0/1) |
  | outpaint 1.25 | −0.013 (−0.033 to 0; 0/3/2) | +0.027 (0 to +0.067; 3/2/0) | −0.005 (−0.013 to +0.008; 1/0/4) | −0.006 (−0.020 to +0.005; 2/0/3) |

  ![Final comparison on the test photos](evidence/m5-final.png)

  Files: [per seed](evidence/m5-seeds.csv),
  [summary, validation and test](evidence/m5-summary.csv),
  [differences](evidence/m5-differences.csv), [ranks](evidence/m5-ranks.csv),
  [costs](evidence/m5-costs.csv).

- **Did the validation ranking hold on the test photos?** Mostly, at the
  level of groups, not within them.

  | Method | Validation Mau recall | rank | Test Mau recall | rank |
  | --- | ---: | ---: | ---: | ---: |
  | img2img 0.7 | 0.810 | 1 | 0.767 | 1 |
  | t2i base | 0.800 | 2 | 0.760 | 2 |
  | ip 0.3 | 0.800 | 2 | 0.747 | 3 |
  | inpaint 1 scene | 0.730 | 4 | 0.747 | 3 |
  | augment | 0.700 | 5 | 0.633 | 7 |
  | oversample | 0.670 | 6 | 0.673 | 5 |
  | outpaint 1.25 | 0.670 | 6 | 0.660 | 6 |
  | real | 0.490 | 8 | 0.500 | 8 |

  ![Validation against test](evidence/m5-val-vs-test.png)

  - **What held:** the three groups. Methods that add new cats (text-to-image,
    img2img 0.7, IP 0.3) are on top on both splits; the classical baselines and
    outpainting are in the middle; `real` is last. The top two are in the same
    order.
  - **What changed, and why:**
    - **Inpainting moved up** from 4th to a tie for 3rd: on test it is within
      0.4 of a photo of `m2-base`, while on validation it was 1.4 photos behind.
    - **`augment` and `oversample` swapped:** `augment` led by 0.6 of a photo
      on validation and trails by 1.2 photos on test.
    - Both changes are of the size the data cannot separate. Validation has 20
      Mau photos and test has 30, and the same 5 seeds only vary training, not
      the photos; a few hard photos (`Egyptian_Mau_131`, `_155` on validation;
      `_215`, `_69` on test, missed by every run) decide much of the ranking.
      Within the top group the spread between methods (0.747–0.767 on test) is
      smaller than one photo, so the order inside it is not a result.
  - **Test is lower than validation for the top group** (−0.040 to −0.053),
    but not for `oversample`, `real` or outpainting (within ±0.01). The top
    runs were each picked as the best of several on validation, so their
    validation score is the maximum of several noisy numbers and is biased
    upward; the baselines were not picked. But `augment` also fell (−0.067)
    without being picked, and inpainting, which was picked, went the other way
    (+0.017), so the noise is as large as this bias. This is
    why the test photos are used only once, at the end.

- **What each method costs.** Times are for 110 images on one RTX 4070 Ti
  SUPER, from the manifests; `m2-base` was made on a Colab T4 (8.9 min), so I
  recreated it locally from its manifest, outside the repository, to time it
  on the same GPU. Failed images are counted by eye on numbered grids of every
  image ([img2img 0.7](evidence/m5-all-m3-strength-0.7.jpg),
  [IP 0.3](evidence/m5-all-m3-ip-0.3.jpg), and the Meeting 4 grids); the
  recreated `m2-base` images are not bit-identical to the Colab ones (a
  different GPU gives different floating-point results), so its count is an
  estimate of the same recipe, not of the exact images trained on.

  | Method | Generation, 110 images | Blocked | Visibly failed (by eye) | Main failure |
  | --- | ---: | ---: | ---: | --- |
  | oversample / augment | none | – | – | – |
  | t2i base | 2.5 min (1.35 s/image) | 0 | about 1 in 3 | wrong coat: the bronze prompt gives brown tabbies; extreme face close-ups |
  | img2img 0.7 | 1.8 min (0.98 s/image) | 0 | about 15% | deformed cats (a figurine, melted faces); Bengal-like blotches |
  | ip 0.3 | 2.5 min (1.34 s/image) | 0 | about 10% | caricature faces; Bengal-like rosettes |
  | inpaint 1 scene | 2.6 min (1.44 s/image) | 3 | about 25% | coat fills the background (16 of 110); leopard-print sofas |
  | outpaint 1.25 | 2.6 min (1.41 s/image) | 1 | about 30% | photo becomes a framed picture |

  Every pool also needs a one-time model download (about 3 GB for SD 1.5,
  3 GB for the inpainting model, plus the IP-Adapter weights), and training
  takes 1.5–2.5 min per run of 5 seeds on any of the three GPUs used (RTX 4060
  Ti, T4, RTX 4070 Ti SUPER). So the compute cost is small: a few minutes per
  pool. The real cost is the failed images, which nothing filters out — and,
  for inpainting, a mask per photo, which here came from the dataset's
  annotations but in a real project would have to be made.

- **Answers to the five questions:**
  1. **Does any synthetic method beat oversampling and augmentation on the test
     photos?** Yes, four of them, on Egyptian Mau recall: text-to-image,
     img2img 0.7, IP 0.3 and inpainting add +0.07 to +0.09 over `oversample`
     and +0.11 to +0.13 over `augment` (2 to 4 more of the 30 photos), without
     lowering macro-F1. IP 0.3 and inpainting are higher than `oversample` in
     every seed or tie; text-to-image is lower in one seed. Outpainting does not
     beat `oversample`.
  2. **Which generation setting mattered most in Meeting 2, and why?** Variety,
     not image quality. Guidance, steps and the scheduler changed nothing
     measurable; the two less varied pools (one prompt, and SDXL-Turbo, which
     repeats nearly the same image per prompt) were the only ones that lost
     recall, although SDXL-Turbo gave the most photographic images.
  3. **How close to the real photos should synthetic images be?** Not close.
     Near copies (img2img 0.3) behave like `oversample`; recall rises as the
     image moves away from the photo to new poses and scenes (strength 0.7),
     and a strong IP-Adapter makes cats more uniform and worse. Using the photos
     as a weak hint is as good as text alone, not better.
  4. **Does the classifier need new cats or new backgrounds?** Mostly new cats.
     New backgrounds on the real cats help on test about as much, but they make
     the model call more Bengals Mau (Bengal recall 0.867, the lowest of all
     runs); new framing (outpainting) does not help at all.
  5. **What does each method cost?** See the table above: a few minutes of GPU
     per pool, and 10–30% of images visibly wrong, with no automatic filter.

- **Recommendation: use synthetic data, but revise how it is checked before
  relying on it.**
  - **Result.** Adding 55 text-to-image (or img2img 0.7) Egyptian Mau images
    instead of repeating the 15 photos raises Mau recall on the test photos
    from 0.673 to 0.760–0.767, about +0.09, and macro-F1 from 0.877 to about
    0.888.
  - **Uncertainty.** Seed by seed the gain over `oversample` ranges from −0.033
    to +0.167 for text-to-image and from 0 to +0.167 for img2img 0.7. All
    synthetic methods that add new cats lie within one test photo of each
    other, so the test photos cannot say which of them is best.
  - **Trade-off.** Macro-F1 did not drop and the other breeds were not harmed
    on average (other-breed recall 0.904–0.910 against 0.908 for
    `oversample`). The exception is Bengal, the breed that looks most like Mau:
    img2img 0.7 and inpainting lower its recall (0.880 and 0.867 against
    0.900). A pool costs a few minutes of GPU, but about one image in three to
    one in ten is visibly wrong.
  - **Decision.** Use text-to-image (`m2-base`): it gives the highest recall
    of the group without the Bengal cost and needs no masks or photos, and of
    the photo-based methods IP 0.3 is the safest for the other breeds (Mau
    precision 0.991). Revise before relying on it: filter the failed images
    (wrong coat, deformed cats), and confirm the gain on more test photos or
    with several generation seeds, because 30 photos and 5 training seeds
    cannot separate the synthetic methods from each other. Reject outpainting
    for this task.
  - **Limitations.** One generation seed range per pool; the test photos were
    used once per chosen run, but the validation photos were used many times,
    so the validation numbers of the chosen runs are optimistic; failure counts
    are by eye; three different GPUs were used for training and generation,
    which changes the exact numbers but not, as far as I can see, the
    conclusions.

- **Technical report** (in Polish): [report/RAPORT.md](report/RAPORT.md).
