# Does a small transformer grow a cadence detector?

Eshaan Dhavala

## Summary

I trained a small transformer from scratch to predict the next chord in pop songs, then tested whether any of its
attention heads detects the authentic cadence, the move from V to I. **None does.** Across five trained models and
{{n_heads_all}} heads, no head passed the tests, and the same held on songs kept locked until the end.

The model does use V: it raises the log-odds of I by {{V_effect_range}} at V to I moves that are new to the song. But that effect
does not need attention. It behaves like a lookup from the current chord to the next one, and most of it runs through the
MLP layers. Attention does something else: in every model, the four heads of the middle layer copy what followed the current
chord last time.

Pass marks were written and committed before each test was run. One of them had to be replaced by a better test, which is
described below.

## 1. Data

The McGill Billboard corpus has expert chord transcriptions of {{entries}} chart entries from 1958 to 1991. They are
{{distinct_songs}} different songs, because some charted in more than one sampled week. I kept one copy of each, kept covers
of the same title together, and split by song: {{train_songs}} for training, {{val_songs}} for validation and {{test_songs}} for
the final test.

Each chord is written relative to the key in force, so G in C major and D in G major are both V. A chord is a scale degree
(12) and a family (9, such as major, minor seventh or suspended). With the special tokens that makes {{vocab}} tokens. One token is
one chord change, which gives {{chord_changes}} in total. Chord lengths, bass notes and extensions are dropped.

"V to I" below means V or V7 moving to any chord on I in the same key. "New" means that the song has not made that move yet, so
it cannot be copied. Each song has at most one new V to I: {{n_cadence_new}} in validation and {{t_n_cadence_new}} in test.

## 2. Model

A decoder-only transformer with my own attention, rotary positions and blocks: {{layers}} layers, {{n_heads}} heads in total, width
{{width}}, {{parameters}} parameters. Settings were chosen on validation from {{n_settings}} options. Every number below covers five
models trained from different random starts (seeds). Heads are named by layer and number, counting from zero, so L1H0 is the first head
of the middle layer.

**Training needed a fix.** At first the models memorised the songs and never learned to copy, ending near a loss of
{{recipe_no_transpose}}. Transposing {{share_transposed}} of the training songs by a random interval in each epoch fixed it
({{recipe_full}}). The model is told when a song has been transposed, and real songs are left as they are.

| Perplexity (lower is better) | Validation | Test | Test, top guess right |
|---|---|---|---|
| bigram | {{ppl_bi}} | {{t_ppl_bi}} | {{t_acc_bi}} |
| trigram | {{ppl_tri}} | {{t_ppl_tri}} | {{t_acc_tri}} |
| copy what followed last time | {{ppl_copy}} | {{t_ppl_copy}} | {{t_acc_copy}} |
| trigram + copy after the longest match | {{ppl_tricopy}} | {{t_ppl_tricopy}} | {{t_acc_tricopy}} |
| **transformer, mean of 5 seeds** | **{{ppl_model}}** | **{{t_ppl_model}}** | **{{t_acc_model}}** |

![Perplexity by model and kind of move](figures/1_models.png)

*Figure 1. Validation songs. The transformer is best overall, but not on moves that are new to the song.*

The transformer beats every baseline on loss. It is not better everywhere. The trigram + copy rule gets more top guesses
right, and on moves that are new to the song a plain bigram does better (perplexity {{t_ppl_bi_new}} against {{t_ppl_model_new}} on
test). A model that bets on repetition pays for it when the song does something new.

## 3. Method

**Measure.** Logit difference: the score of the chord that came, minus the mean score of its three usual rivals. At V to I that is I
against IV, vi and ii.

**Ablation.** Replace one head's output by its average over the training songs and see how far the logit difference falls.

**Patching.** Take a new V to I, swap the V for a chord that rarely leads to I, then copy one part's original output back in and see
how much of the answer returns.

A head had to pass six checks to count as a cadence head:

| Check | What it rules out |
|---|---|
| A. Removing it costs at least 10%, after correcting for {{n_heads}} heads | no real effect, or luck from testing many heads |
| B. Setting it to zero agrees | a quirk of one ablation method |
| C. It costs more at V to I than at other new moves | a generally useful head |
| D. It costs more than a random push of the same size | any damage would do |
| E. Patching it restores at least 20% | the head does not carry the information |
| F. It costs more at V to I than at IV to I | a head that just likes I, the most common chord |

Intervals are 95% bootstraps that resample whole songs. To check that the tests can find something, I planted an artificial cadence head
in one model. They named it, and only it, when it added {{smallest_found}} logits or more.

## 4. Results

### No head is a cadence head

Of {{n_heads_all}} heads, {{n_cadence_heads}} passed all six checks, and none passed more than {{most_checks}}. One head
({{max_drop_head}}) cost {{max_drop}} at new V to I moves, but it cost about as much at other new moves, so it is not about cadences.
On the test songs the largest cost was {{t_max_drop}}.

![Cost of removing each head](figures/2_every_head.png)

*Figure 2. Validation songs. Grey dots are the same head's cost at other new moves, as a share of the same V to I score.*

### My first measure was mostly about I, not V

Swapping V for another chord took away only {{pair_share_lost_range}} of the logit difference, depending on the seed. The model
ranks I above IV, vi and ii after almost any chord, because I is so common. That left check E with little to restore, in some models almost nothing, and it
means that the logit difference "surviving" without attention says little about V.

So I added a second test after seeing the validation results and before opening the test songs, with its own pass marks. It uses the
log-odds of I against all other chords, leaving out V and the swapped-in chord. The **V effect** is how much that falls when V is
swapped out.

| V effect at new V to I moves | Validation | Test |
|---|---|---|
| size, log-odds | {{V_effect_range}} | {{t_V_effect_range}} |
| restored by the best single head | {{V_best_head_restored}} | {{t_V_best_head_restored}} |
| restored by all MLPs | {{V_restored_mlps_range}} | {{t_V_restored_mlps_range}} |
| left when all attention is removed | {{V_kept_no_heads_range}} | {{t_V_kept_no_heads_range}} |
| left when all MLPs are removed | {{V_kept_no_mlps_range}} | {{t_V_kept_no_mlps_range}} |

*Ranges run over the five seeds. The best single head is shown with its 95% interval.*

No head carries the V effect. The closest ({{V_best_head}}) falls just short of the 20% mark. Removing all attention does not weaken
the effect but makes it larger: without a history to copy, the current chord counts for more. The planted head
was found by this test too.

![Who carries the effect of V](figures/3_effect_of_V.png)

*Figure 3. Validation songs. Left: what brings V's effect back. Right: what is left of it.*

V is not special here. The same swap at other new moves has an effect of {{V_effect_control_range}} on validation and
{{t_V_effect_control_range}} on test. "V goes to I" looks like one entry in a general table of what follows what.

### What attention does instead

On random chords played twice, all four heads of the middle layer look back at the chord that followed the current one last time.
This is the pattern known as an induction head, and it appeared in all five seeds, along with first-layer heads that look at the
previous chord.

- Removing the four copying heads costs {{t_copy_cost_heard_range}} log probability on moves heard before. On new moves removing them
  *helps*, by {{t_copy_gain_new_range}}.
- Changing where *earlier* V chords went, while leaving the current V alone, drops the logit difference at a repeated V to I from
  {{t_history_clean_mean}} to {{t_history_corrupt_mean}}.
- Patching only those four heads brings back {{t_history_restored_range}} of it. (All three on test songs.)

![Copying heads](figures/4_copying.png)

*Figure 4. Validation songs.*

So the strongest V to I predictions are the model remembering the song, not knowing the cadence.

### Does it know anything a lookup table does not?

Two tests, with mixed results.

- **The chord before V.** Swapping it had no consistent effect ({{H4b_seeds}} seeds passed on validation, {{t_H4b_seeds}} on test).
- **Which Vs resolve.** The model tells them apart better than a trigram does (AUC {{t_auc_model_range}} against {{t_auc_tri}} on
  test), which passed. A later check on validation suggests this is copying again. On the first V of a song the model is
  no better than the trigram ({{first_auc_model_range}} against {{first_auc_tri}}, {{first_events}} chords). Its advantage comes from
  songs where an earlier V had already gone somewhere else.

## 5. Every test and its outcome

| | Claim | Validation | Test |
|---|---|---|---|
| H0 | Beats the bigram and trigram | {{H0}} | {{t_H0}} |
| H1 | Some head passes all six checks (seeds) | {{seeds_with_head}} | {{t_seeds_with_head}} |
| H2 | Same answer in at least 4 of 5 seeds | {{H2}} | {{t_H2}} |
| H3 | Half the logit difference survives without attention (weak evidence, see above) | {{H3_seeds}} | {{t_H3_seeds}} |
| H4a | Tells which Vs resolve better than a trigram (probably copying) | {{H4a_seeds}} | {{t_H4a_seeds}} |
| H4b | Uses the chord before V | {{H4b_seeds}} | {{t_H4b_seeds}} |
| H5a | Has copying heads | {{H5a_seeds}} | {{t_H5a_seeds}} |
| H5b | Copying heads matter mainly for repeated moves | {{H5b_seeds}} | {{t_H5b_seeds}} |
| H5c | Copying heads carry the repeated V to I | {{H5c_seeds}} | {{t_H5c_seeds}} |
| H7a | The model uses V (added later) | {{H7a_seeds}} | {{t_H7a_seeds}} |
| H7b | One head carries V's effect (added later) | {{H7b_seeds}} | {{t_H7b_seeds}} |
| H7c | V's effect survives without attention (added later) | {{H7c_seeds}} | {{t_H7c_seeds}} |

H5a uses random chords, so its test column is not new evidence. The full wording, pass marks and order of events are in
[docs/hypotheses.md](../docs/hypotheses.md).

## 6. Limits

- **The key is given.** A model that had to find the key itself might need attention to know what V is.
- **Cadence here means two chords.** Phrase endings, metre and melody are part of a real cadence and are mostly missing from these
  tokens.
- **A small model and {{train_songs}} songs.** A larger model could build something this one does not. The result is about these
  models, not about transformers in general.
- **Training on transposed songs** may make V to I less special than it would be otherwise. The models that did not use them
  never learned to copy and were not studied further.
- **Small samples.** There are {{n_cadence_new}} and {{t_n_cadence_new}} new V to I moves, one per song. A head that adds less than about
  {{smallest_found}} logits could be missed. Several heads together could also share the work in a way that one-at-a-time tests do not show,
  though removing all of them at once did not weaken the effect.
- **The swapped-in chord is always new to the song** and usually rarer than V, so that nothing can be copied from it. Part of the V effect may
  be the model reacting to an unfamiliar chord and not to the loss of V.
- **The second test was designed after seeing validation results.** Only its test-song numbers are a clean confirmation.

## 7. Reproducing this

`make all` goes from the raw files to this paper. `make report` redraws the figures and refills every number from `results/`.

## References

- Burgoyne, Wild and Fujinaga (2011). An expert ground truth set for audio chord recognition and music analysis. ISMIR.
- de Haas and Burgoyne (2012). Parsing the Billboard chord transcriptions. Utrecht University, UU-CS-2012-018.
- Vaswani et al. (2017). Attention is all you need.
- Su et al. (2021). RoFormer: enhanced transformer with rotary position embedding.
- Olsson et al. (2022). In-context learning and induction heads.
- Wang et al. (2022). Interpretability in the wild: a circuit for indirect object identification in GPT-2 small.
