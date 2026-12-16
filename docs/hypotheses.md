# Hypotheses

Written and committed before the matching run. Pass marks are not edited afterwards; outcomes are
added below each test, including failures. All intervals are 95% bootstraps that resample whole songs.

## Definitions
- **Logit difference (LD)**: logit of the chord that came, minus the mean logit of its three usual
  rivals (the chords that most often follow the current chord in training, other scale degrees only).
  At V to I the rivals are IV, vi and ii.
- **cadence_new**: V or V7 to I with no earlier V to I in the song. The main test set, because there is
  no earlier cadence to copy. **cadence_first_V** is stricter: no earlier V at all.
- **control_new**: other chord changes, also new in the song, that a bigram finds about as predictable
  (probability 0.25 to 0.75). **plagal_new**: IV to I, new in the song.
- **Mean ablation**: replace a head's output everywhere by its average over the training songs.
- **Drop**: LD without the ablation minus LD with it.
- Discovery uses validation songs and model seed 0. Seeds 1 to 4 and then the test songs are for checking.

## H0. The model is worth interpreting (experiment 01)
The transformer beats the bigram and the trigram on validation.
**Pass:** for every seed, the loss difference against each of them is below zero with the whole
interval below zero, and perplexity is at least 10% lower than the trigram's. The stronger "trigram +
copy" baseline is reported next to it whatever happens.
If this fails, nothing below is run.

## H1. One attention head detects the authentic cadence (experiments 02, 03, 04)
A head counts as a cadence head only if it passes **all** of these on validation:
- **A. Needed.** Mean ablation lowers LD on cadence_new, Holm-adjusted p < 0.05 over all heads, and the
  drop is at least 10% of the unablated LD.
- **B. Not an artefact of the method.** Zero ablation also lowers it, interval above zero.
- **C. About cadences.** The drop on cadence_new is larger than on control_new, interval of the
  difference above zero.
- **D. Not just damage.** The drop is larger than when the head's output is pushed the same distance in
  a random direction, interval of the difference above zero.
- **E. Carries the information.** On pairs that differ only in the final chord (V against another major
  chord), patching the head's clean output into the corrupted run restores at least 20% of the LD gap,
  lower end of the interval above 10%.
- **F. Not "I is common".** The drop on cadence_new is larger than on plagal_new, which has the same
  target chord without the dominant, interval of the difference above zero.

My guess before running: no head passes. The current chord is already in the residual stream at the
position that predicts the next one, so V to I can be learned as a lookup without attention.

### H1 positive control (experiment 04, `positive_control.py`)
A "no head passes" answer is only worth something if the checks can find a real one. Plant one: make a
last-layer head of seed 0 push I whenever the current chord is V.
**Pass:** when the planted push adds 1 or 2 logits, the checks name exactly that head and no other. The
smallest of 0.25, 0.5, 1 and 2 logits that is still found is reported as the sensitivity.

## H2. The finding holds across seeds (experiment 05)
**Pass:** whatever H1 shows on seed 0 (a head that passes all six, or none) shows in at least 4 of 5 seeds.

## H3. V to I does not need attention at all (experiment 06)
Mean-ablate every head at once.
**Pass:** at least 50% of LD on cadence_new survives, lower end of the interval above 50%, in at least
4 of 5 seeds. As a contrast, the same is measured with every MLP ablated.

## H4. The model knows more about V to I than a bigram does (experiment 06)
Two ways to fail to reduce to the bigram, tested separately:
- **H4a.** Among V and V7 chords with no earlier V to I in the song, the model's probability of I
  separates "goes to I" from "goes elsewhere" better than the trigram's does. **Pass:** AUC difference
  above zero with its whole interval, in at least 4 of 5 seeds.
- **H4b.** On cadence_new, swapping the chord *before* V for another chord of the same family changes LD.
  **Pass:** the mean change is above zero with its whole interval and is at least 10% of the change from
  swapping V itself, in at least 4 of 5 seeds.

## H5. What attention does instead is copying (experiment 07)
- **H5a.** Every seed has at least one induction head: on random chord sequences played twice it puts
  at least 0.3 of its attention, on average, on the chord that followed the current one last time.
- **H5b.** Mean-ablating those heads together costs at least three times more log probability on moves
  heard earlier in the song than on new moves, in at least 4 of 5 seeds.
- **H5c.** Changing what followed *earlier* V chords, and nothing near the current V, lowers LD at a
  repeated cadence, and patching only the induction heads back restores at least 50% of the loss, in at
  least 4 of 5 seeds.

## H6. Final confirmation on the locked test songs (experiment 08)
Run once, with code and choices frozen. **Pass:** every claim the write-up makes from validation gets the
same verdict on the test songs. Any that does not is reported as not confirmed.
