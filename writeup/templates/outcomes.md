One section per place an outcome is shown. `H...` goes into docs/hypotheses.md, a number into that experiment's README.

## H0
**Outcome: passed for all five seeds.** Validation perplexity {{ppl_model}} against {{ppl_bi}} (bigram), {{ppl_tri}} (trigram) and {{ppl_tricopy}}
(trigram + copy). Two things it does not win: top guesses right ({{acc_model}} against {{acc_tricopy}} for trigram + copy), and
moves new to the song, where the bigram does better ({{ppl_bi_new}} against {{ppl_model_new}}).

## H1
**Outcome: no head passed, as I guessed.** {{n_cadence_heads}} of {{n_heads_all}} heads over five seeds; the most checks any head passed is
{{most_checks}} of 6. Seed 0's largest drop was {{seed0_max_drop}}, over all seeds {{max_drop}} ({{max_drop_head}}), which failed C. Check E turned out to be
nearly empty, because swapping V barely moved LD. See H7.

## H1 control
**Outcome: passed.** The checks named the planted head ({{planted_head}}) and no other at 0.5, 1 and 2 logits, and missed it at 0.25.
Sensitivity: {{smallest_found}} logits.

## H2
**Outcome: passed.** No cadence head in any of the five seeds.

## H3
**Outcome: passed on paper, but weak evidence.** {{H3_seeds}} seeds; {{kept_no_heads_cadence_new_range}} of LD is left without attention. Removing
every MLP also leaves {{kept_no_mlps_cadence_new_range}}. LD mostly reflects how common I is, so this does not show a V to I lookup. H7c is
the version that does.

## H4
**Outcome: H4a passed ({{H4a_seeds}}), H4b failed ({{H4b_seeds}}).** AUC {{auc_model_range}} against {{auc_tri}} for the trigram. A check added
afterwards, on validation only, suggests H4a is copying: on the first V of a song the model gets {{first_auc_model_range}} against
{{first_auc_tri}}, so no advantage. Where an earlier V had gone somewhere else it gets {{later_auc_model_range}} against {{later_auc_tri}}, and
{{later_auc_cut_range}} without the copying heads. The chord before V had no consistent effect, so nothing here shows that the model
knows more about V to I than chord-pair counts do.

## H5
**Outcome: all three passed, 5 of 5 seeds each.** The copying heads are the four middle-layer heads every time. Removing them costs
{{copy_cost_heard_range}} log probability on moves heard before and improves new moves by {{copy_gain_new_range}}. Changing earlier V endings takes LD
from {{history_clean_mean}} down to {{history_corrupt_mean}}, and those heads restore {{history_restored_range}}.

## H6
**Outcome: passed.** Run once on 2026-12-16, together with H7. Every verdict was the same on the test songs. H5a uses random chords,
so it could not have changed.

## H7
**Outcome: as I guessed. H7a passed ({{H7a_seeds}}), H7b failed ({{H7b_seeds}}), H7c passed ({{H7c_seeds}}).** The planted head was found. V's effect is
{{V_effect_range}} (at other new moves the same swap gives {{V_effect_control_range}}). The best single head restores {{V_best_head_restored}}
({{V_best_head}}), all MLPs together {{V_restored_mlps_range}}. Without any attention {{V_kept_no_heads_range}} of the effect is left, without
any MLP {{V_kept_no_mlps_range}}. The test songs gave the same verdicts, with an effect of {{t_V_effect_range}}.

## 01
**Passed.** Perplexity {{ppl_model}} on validation and {{t_ppl_model}} on test, against {{ppl_tri}} and {{t_ppl_tri}} for the trigram and {{ppl_tricopy}} and
{{t_ppl_tricopy}} for trigram + copy. It loses to the bigram on moves new to the song, and to trigram + copy on top guesses right.

## 02
**No head passes.** The largest drop is {{max_drop}} ({{max_drop_head}}) on validation and {{t_max_drop}} on test. The validation one costs about as much at
other new moves, so it is not about cadences.

## 03
**Not informative, and that was a flaw in the measure.** Swapping V moves the logit difference only from {{pair_clean_range}} to
{{pair_corrupt_range}}, so there is almost nothing to restore and the shares are unstable. [Experiment 09](../09_does_it_use_the_V/README.md)
repeats the question with a measure that does react to V.

## 04
**None.** {{n_cadence_heads}} of {{n_heads_all}} heads on validation and {{t_n_cadence_heads}} of {{t_n_heads_all}} on test. The planted head is found from
{{smallest_found}} logits up, and nothing else is.

## 05
**Passed.** All five models give the same answer: no cadence head.

## 06
**H3 passed, H4a passed, H4b failed, and both passes need care.** The logit difference that survives without attention is mostly "I is common".
The edge in H4a ({{auc_model_range}} against {{auc_tri}}) disappears on the first V of a song ({{first_auc_model_range}} against {{first_auc_tri}}), so it is
probably copying. That check is `first_V_check.py`, added afterwards.

## 07
**All three passed in all five seeds.** The four middle-layer heads copy. They restore {{history_restored_range}} of a repeated V to I on validation and
{{t_history_restored_range}} on test.

## 08
**All verdicts were the same as on validation.** Changed: {{t_changed}}. Run once, on 2026-12-16.

## 09
**The model uses V, no head carries it, and it does not need attention.** V effect {{V_effect_range}} on validation and {{t_V_effect_range}} on test. Best
single head {{V_best_head_restored}}; all MLPs {{V_restored_mlps_range}}; left without attention {{V_kept_no_heads_range}}. The planted head was found.
