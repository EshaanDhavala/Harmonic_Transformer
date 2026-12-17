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

<!-- outcome H0 -->
**Outcome: passed for all five seeds.** Validation perplexity 2.94 against 15.18 (bigram), 13.33 (trigram) and 3.55
(trigram + copy). Two things it does not win: top guesses right (72% against 74% for trigram + copy), and
moves new to the song, where the bigram does better (30.68 against 38.53).
<!-- /outcome H0 -->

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

<!-- outcome H1 -->
**Outcome: no head passed, as I guessed.** 0 of 60 heads over five seeds; the most checks any head passed is
3 of 6. Seed 0's largest drop was 3%, over all seeds 13% (seed 1, L0H0), which failed C. Check E turned out to be
nearly empty, because swapping V barely moved LD. See H7.
<!-- /outcome H1 -->

### H1 positive control (experiment 04, `positive_control.py`)
A "no head passes" answer is only worth something if the checks can find a real one. Plant one: make a
last-layer head of seed 0 push I whenever the current chord is V.
**Pass:** when the planted push adds 1 or 2 logits, the checks name exactly that head and no other. The
smallest of 0.25, 0.5, 1 and 2 logits that is still found is reported as the sensitivity.

<!-- outcome H1 control -->
**Outcome: passed.** The checks named the planted head (L2H0) and no other at 0.5, 1 and 2 logits, and missed it at 0.25.
Sensitivity: 0.5 logits.
<!-- /outcome H1 control -->

## H2. The finding holds across seeds (experiment 05)
**Pass:** whatever H1 shows on seed 0 (a head that passes all six, or none) shows in at least 4 of 5 seeds.

<!-- outcome H2 -->
**Outcome: passed.** No cadence head in any of the five seeds.
<!-- /outcome H2 -->

## H3. V to I does not need attention at all (experiment 06)
Mean-ablate every head at once.
**Pass:** at least 50% of LD on cadence_new survives, lower end of the interval above 50%, in at least
4 of 5 seeds. As a contrast, the same is measured with every MLP ablated.

<!-- outcome H3 -->
**Outcome: passed on paper, but weak evidence.** 5 of 5 seeds; 73% to 103% of LD is left without attention. Removing
every MLP also leaves 57% to 93%. LD mostly reflects how common I is, so this does not show a V to I lookup. H7c is
the version that does.
<!-- /outcome H3 -->

## H4. The model knows more about V to I than a bigram does (experiment 06)
Two ways to fail to reduce to the bigram, tested separately:
- **H4a.** Among V and V7 chords with no earlier V to I in the song, the model's probability of I
  separates "goes to I" from "goes elsewhere" better than the trigram's does. **Pass:** AUC difference
  above zero with its whole interval, in at least 4 of 5 seeds.
- **H4b.** On cadence_new, swapping the chord *before* V for another chord of the same family changes LD.
  **Pass:** the mean change is above zero with its whole interval and is at least 10% of the change from
  swapping V itself, in at least 4 of 5 seeds.

<!-- outcome H4 -->
**Outcome: H4a passed (5 of 5), H4b failed (1 of 5).** AUC 0.80 to 0.84 against 0.69 for the trigram. A check added
afterwards, on validation only, suggests H4a is copying: on the first V of a song the model gets 0.69 to 0.78 against
0.74, so no advantage. Where an earlier V had gone somewhere else it gets 0.78 to 0.81 against 0.70, and
0.66 to 0.74 without the copying heads. The chord before V had no consistent effect, so nothing here shows that the model
knows more about V to I than chord-pair counts do.
<!-- /outcome H4 -->

## H5. What attention does instead is copying (experiment 07)
- **H5a.** Every seed has at least one induction head: on random chord sequences played twice it puts
  at least 0.3 of its attention, on average, on the chord that followed the current one last time.
- **H5b.** Mean-ablating those heads together costs at least three times more log probability on moves
  heard earlier in the song than on new moves, in at least 4 of 5 seeds.
- **H5c.** Changing what followed *earlier* V chords, and nothing near the current V, lowers LD at a
  repeated cadence, and patching only the induction heads back restores at least 50% of the loss, in at
  least 4 of 5 seeds.

<!-- outcome H5 -->
**Outcome: all three passed, 5 of 5 seeds each.** The copying heads are the four middle-layer heads every time. Removing them costs
0.86 to 0.93 log probability on moves heard before and improves new moves by 0.44 to 0.51. Changing earlier V endings takes LD
from 5.19 down to 0.39, and those heads restore 88% to 93%.
<!-- /outcome H5 -->

## H6. Final confirmation on the locked test songs (experiment 08)
Run once, with code and choices frozen. **Pass:** every claim the write-up makes from validation gets the
same verdict on the test songs. Any that does not is reported as not confirmed.

<!-- outcome H6 -->
**Outcome: passed.** Run once on 2026-12-16, together with H7. Every verdict was the same on the test songs. H5a uses random chords,
so it could not have changed.
<!-- /outcome H6 -->

---

## H7. Added after seeing the validation results of H0 to H5, before opening the test songs

**Why it was added.** Check E of H1 did not work as intended. Swapping V for another chord barely lowered LD
(for seed 1 from 2.83 to 2.80), so there was almost no gap for any head to restore. The reason is the
measure: LD compares I with IV, vi and ii, and the model ranks I above those three after nearly any chord. So
LD at V to I is mostly "I is common", E could hardly be passed, and H3 passing says little about V. The results
and verdicts above stay as they are. This test asks the same questions about V's own effect.

**Measure.** Score = log-odds that the next chord is on the target's scale degree (here I), against every other
chord except those on V's degree and on the swapped-in chord's degree. Those two are left out because a chord
never follows itself in this data, which would create a gap that has nothing to do with cadences.
**V effect** = score with V as the last chord minus score with the swapped chord, same song, same pairs as in 03.

- **H7a. The model uses V.** The V effect is at least 0.5 with its whole interval above zero, in at least 4 of 5
  seeds. If this fails, the model hardly reacts to V at new cadences, and H7b and H7c are not interpreted.
- **H7b. One head carries it.** A head counts if (i) patching its clean output into the swapped run restores at
  least 20% of the V effect, lower end above 10%; (ii) mean-ablating it in both runs shrinks the V effect by at
  least 10%, Holm-adjusted p < 0.05 over all heads; (iii) patching it restores more, in log-odds, than the same at
  control_new moves, interval of the difference above zero. **Pass:** such a head in at least 4 of 5 seeds.
- **H7c. The V effect does not need attention.** With every head mean-ablated in both runs, at least 50% of the V
  effect is left, lower end of the interval above 50%, in at least 4 of 5 seeds. The same with every MLP
  ablated is reported next to it.
- **Positive control.** The head planted at 1 logit in seed 0 is named by H7b, and no other.

My guess before running: H7a passes, H7b fails, H7c passes.

<!-- outcome H7 -->
**Outcome: as I guessed. H7a passed (5 of 5), H7b failed (0 of 5), H7c passed (5 of 5).** The planted head was found. V's effect is
1.13 to 1.64 (at other new moves the same swap gives 0.83 to 1.06). The best single head restores 19% [12%, 28%]
(seed 4, L0H0), all MLPs together 71% to 108%. Without any attention 181% to 265% of the effect is left, without
any MLP 23% to 53%. The test songs gave the same verdicts, with an effect of 0.95 to 1.68.
<!-- /outcome H7 -->
