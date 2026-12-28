# Sweep of the training-target settings: `ramp_frames`, `soft_onset_mix`, `soft_onset_ramp_k`, `soft_target_scale`

2026-12-27/28. Scored on TIMIT **train** (never the TIMIT test clips). Why the settings are what they are:

| setting | value kept | why |
|---|---|---|
| `ramp_frames` | **3.0** | The user's choice, **not** the best score: 1 was 0.2-0.3 points better in both steps, and had also been best in an earlier comparison. 5 was worse still. |
| `soft_onset_mix` | 1.0 | No measurable difference from random weights (ramp 1). In step 1, 1.0 was ahead of 0 by about 0.1 at every ramp. 0 trains in half the time in these runs (below). |
| `soft_onset_ramp_k` | 0 | 1 and 2 were lower than 0 at every ramp and mix, by 0.1-0.3. |
| `soft_target_scale` | 0.3 | 0.1 and 1.0 gave the same score within 0.04, less than the gap between seeds. |

All of these effects are small: the whole range, worst to best of 21 settings, is 0.9 points of F1@25.

`boundary_bonus_weight` was left out on purpose: already tested by the user. Trained at bonus 0, the model barely
learned (TIMIT f1_25ms under 0.50, against 0.75), so train with the bonus on and vary it only at inference.

## Setup

- Data: the 9.1 h English LibriTTS-100 subset (12,000 files, 8,834 segments of at most 8 s kept), batch 32, noise 0.05,
  one GPU per run, `mbfa_hp_english` with overrides, `soft_onset_ramp_max` 10 (6 in the yamls; matters only when k > 0).
  Labels: ZerZabar 0.1.7. The LibriTTS label files (12,000 train, 5,736 dev) were regenerated for this.
- Step 1: all 21 settings, 2 epochs, lr 1e-4, fine-tuned from `abl_clean2h` epoch 4 (trained at 3 / 1.0 / 0), seed 42.
- Step 2: the current setting and the best three others from step 1, from random weights, 5 epochs, lr 3e-4, `align_prior_epochs` 1,
  seeds 43 and 44.
- Step 3: `soft_target_scale` 0.1 and 1.0 on step 2's recipe and seeds, at ramp 3 / mix 1.0 / k 0. Step 2 is its 0.3 row.
- Score: phone boundaries of 3,696 TIMIT train clips (SA sentences left out, 462 speakers, 139,214 boundaries), always at the
  last epoch. F1@25 = boundary F1 within 25 ms.

Mix 0 has no k or scale, because the soft onsets they shape are not used.

## Results

### Step 1

| ramp | mix | k | F1@25 | F1@10 | F1@50 | mean error (ms) | F1@25 without bonus* |
|---|---|---|---|---|---|---|---|
| start model |  |  | 75.74 | 57.52 | 85.78 | 14.31 | 72.93 |
| 1 | 1 | 0 | 75.77 | 57.67 | 85.73 | 14.31 | 73.12 |
| 1 | 0.5 | 0 | 75.73 | 57.66 | 85.72 | 14.33 | 73.09 |
| 1 | 0 | 0 | 75.66 | 57.62 | 85.69 | 14.34 | 72.99 |
| 1 | 1 | 1 | 75.57 | 57.45 | 85.70 | 14.39 | 72.67 |
| 1 | 0.5 | 1 | 75.53 | 57.43 | 85.67 | 14.41 | 72.60 |
| 1 | 0.5 | 2 | 75.48 | 57.36 | 85.66 | 14.43 | 72.32 |
| 3 | 1 | 0 | 75.48 | 57.28 | 85.68 | 14.45 | 72.39 |
| 1 | 1 | 2 | 75.47 | 57.32 | 85.67 | 14.44 | 72.36 |
| 3 | 0.5 | 0 | 75.43 | 57.25 | 85.66 | 14.46 | 72.35 |
| 3 | 0 | 0 | 75.36 | 57.20 | 85.63 | 14.50 | 72.22 |
| 3 | 1 | 1 | 75.32 | 57.10 | 85.64 | 14.52 | 71.93 |
| 3 | 0.5 | 1 | 75.27 | 57.09 | 85.61 | 14.53 | 71.90 |
| 3 | 1 | 2 | 75.25 | 57.04 | 85.61 | 14.55 | 71.74 |
| 3 | 0.5 | 2 | 75.22 | 57.04 | 85.59 | 14.56 | 71.69 |
| 5 | 1 | 0 | 75.11 | 56.86 | 85.57 | 14.62 | 71.25 |
| 5 | 0.5 | 0 | 75.07 | 56.83 | 85.55 | 14.63 | 71.20 |
| 5 | 0 | 0 | 74.99 | 56.78 | 85.52 | 14.67 | 71.11 |
| 5 | 1 | 1 | 74.96 | 56.72 | 85.52 | 14.68 | 70.83 |
| 5 | 0.5 | 1 | 74.93 | 56.69 | 85.51 | 14.70 | 70.82 |
| 5 | 1 | 2 | 74.92 | 56.68 | 85.51 | 14.70 | 70.75 |
| 5 | 0.5 | 2 | 74.90 | 56.68 | 85.50 | 14.72 | 70.74 |

### Steps 2 and 3

| ramp | mix | k | scale | seed 43 | seed 44 | F1@25 | F1@10 | F1@50 | mean error (ms) | F1@25 without bonus* |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 0.3 | 75.65 | 75.68 | 75.66 | 57.61 | 85.71 | 14.34 | 73.35 |
| 1 | 0.5 | 0 | 0.3 | 75.66 | 75.64 | 75.65 | 57.65 | 85.65 | 14.35 | 73.34 |
| 1 | 0 | 0 | (unused) | 75.70 | 75.61 | 75.65 | 57.63 | 85.67 | 14.34 | 73.27 |
| 3 | 1 | 0 | 0.3 | 75.48 | 75.45 | 75.47 | 57.26 | 85.68 | 14.45 | 72.68 |
| 3 | 1 | 0 | 0.1 | 75.50 | 75.42 | 75.46 | 57.17 | 85.69 | 14.47 | 72.50 |
| 3 | 1 | 0 | 1.0 | 75.44 | 75.42 | 75.43 | 57.18 | 85.65 | 14.47 | 72.52 |

\* on half the clips. "Without bonus" sets `boundary_bonus_weight` to 0 at inference only.

## Reading them

- **Ramp**: 1 > 3 > 5 everywhere. In step 2 both seeds of every ramp 1 setting are above both seeds of ramp 3 (75.61-75.70
  against 75.45-75.48). The gap is wider without the bonus (about 0.6).
- **Mix 0 is about twice as fast** here: 32 against 62 minutes per step 2 run. Not measured on full-size runs.
- Two epochs of fine-tuning did not improve the starting model; compare step 1's rows with each other, not with it.

## Limits

- English only, short runs, small data. The effects may differ in other languages and in long runs.
- Step 1 starts from a model trained at 3 / 1.0 / 0, which favours that setting; one seed. Step 2 has neither problem but only two seeds.
- At ramp 3, the mix and k values were compared only in step 1: no ramp 3 setting besides the current one reached step 2.
- Settings picked here have used English data, so English is no longer a fully clean unseen language for a model trained with
  them. Nothing changed from the values already in use, so this hardly matters in practice.

## Files

Scripts, score files (`<run>.json`) and `make_tables.py`, which prints the tables above: `tmp/sweep_ramp_onset/`.
Logs: `tmp/logs/sweep.log`, `sweep_scale.log`, `sw[123]_*.log`. Checkpoints: `tmp/training/p4mbfa/sw[123]_*`.
