# Decisions

Newest at the bottom. Each entry: the choice, why, and what was rejected.

### 1. Read the format from its documentation, not by guessing
The dataset's project page is gone (404), but de Haas and Burgoyne (2012), "Parsing the Billboard
Chord Transcriptions" (UU-CS-2012-018), documents the format. The parser follows it and raises an
error on anything outside it; all 890 files pass. The `xN` rule was also checked against the audio
timestamps: with repeats expanded 94% of those phrases run at the song's normal tempo, with
repeats ignored none do (`results/repeat_check.json`).
Rejected: the exploration script's loose regex, which skips what it does not understand.

### 2. Chord timing inside a bar
One symbol fills the bar; two symbols in a four-beat bar are half each; otherwise one symbol per
beat and "." extends the chord before it. 6/8 and 12/8 are counted in dotted quarters, as the
annotators do. `&pause` is skipped. `*` ("too elaborate to transcribe") becomes N, because the
harmony there is unknown. Rejected: dropping `*` bars, which would invent a chord change that
nobody annotated.

### 3. One token per chord change
A chord that is held or restruck is one token. Otherwise over half of all targets would be "the
same chord again", which makes the loss look good without any harmony being learned.
Rejected: one token per bar or per beat. What this loses: how long each chord lasts.
Durations are still stored with the data.

### 4. Key-relative tokens: 12 scale degrees x 9 chord families, plus N
Roots are semitones above the annotated tonic, so V to I is one pattern instead of twelve. The 93
chord qualities are sorted into 9 families by their actual notes (third, fifth, seventh), not by
name. Every token can be predicted, so there is no "unknown" token. Vocabulary: 111 including
padding and the start marker.
Rejected: raw strings (975, mostly rare); absolute roots with transposition augmentation, which
keeps twelve copies of each pattern and would make the model infer the key before it can use it.
What this loses: bass notes, upper extensions, and the question of how a model finds the key,
because we hand it over.

### 5. Key changes
The tonic in force when a chord begins sets its scale degree. A chord still sounding when the key
changes stays one token in its old key. No "key change" token is added, since it would be a target
that has nothing to do with harmony. A transition that spans two keys never counts as a cadence.

### 6. One copy of each song; covers grouped
890 entries are 739 distinct songs by title and artist, and the repeated entries have identical
annotations, so only one copy is kept (keeping all would weight some songs up to several times).
Songs that share a title (covers) go to the same split even when the artist differs, giving 729
groups. A scan for near-identical 12-chord runs and near-identical titles found nothing crossing
splits. Split: 70/15/15 by group, seed 20261216, listed in `data/splits.json`.

### 7. Test songs are locked
`load_split("test")` raises unless given a reason, and logs the time and reason to
`results/test_access_log.json`.

### 8. What counts as an authentic cadence
V or V7 moving to any chord on I, in the same key. Minor v, Vsus and vii° are left out so the label
stays textbook-narrow. Corpus "phrase" lines let us also mark cadences that close a phrase.
Labels never reach the model; they only pick positions for the experiments.

### 9. Baselines include a strong copier
Unigram, bigram and trigram use count-weighted back-off, with the weights tuned on validation.
"Copy" repeats whatever followed the current chord last time. A harder one was added: trigram plus
a copy of what followed the longest matching recent run. On validation it reaches 74% accuracy
against 33% for the trigram, so most of what is predictable in this data is repetition. Beating only
the n-grams would say very little.

### 10. Model
Pre-norm decoder-only transformer. Own attention, positions, block. Two position encodings are
implemented (rotary and scaled sinusoidal) and validation picks one. The output matrix is not tied to
the embedding, so "reading V" and "predicting V" can be studied apart. Each head's contribution to
the residual stream is computed separately, which lets a hook edit exactly one head. Padding is on
the right, so the causal mask already hides it and no padding mask is needed.

### 11. Whole songs as context
Training windows are up to 256 chords and nearly every song fits. Short windows would hide the
repetition that the controls need to see.

### 12. The first training recipe did not work, and what fixed it
The first sweep stalled near 2.0 validation loss at every size tried: better than the trigram (2.59) but
far behind the trigram + copy baseline (1.27), and none of the models examined had a head that copies.
Three checks located the problem, all on training and validation songs and all before any hypothesis was tested:
- The baselines were recomputed independently and do not see the future.
- The same model code learns near-perfect copying from random chords played twice, so it has no bug.
- On the real songs, memorising the 518 training songs comes first and copying never forms.

Two changes, both kept:
- In each epoch 90% of training songs are transposed by a random interval. A learned vector is added to
  every chord of a transposed song, so the model can tell it is out of its key. Real songs get no such
  vector, so the model we analyse has no extra part and no chord has to look elsewhere to find this out.
- Token vectors start at 0.2 instead of GPT-2's 0.02, which is meant for models that share input and output
  vectors.

**Corrected after the sweep.** I first wrote that both changes were needed, from short probes with two-layer
models. The sweep takes each one away again (one run each, `recipe` in `results/training.json`). Without
transposed songs the loss stays near 2.0. Without the larger vectors it ends just as low (1.08), but copying
appears at epoch 117 instead of 62. So the transposed songs are the fix and the larger vectors only speed it up.

Training went from 60 to 300 epochs because copying forms late.
Rejected: a special start marker for transposed songs (every chord would then need attention to know
whether the key is real, which would bias the cadence test towards attention); artificial repeated
sequences (that would plant the copying we want to ask about).
What this costs: the model has practised moving patterns to other degrees, so it may lean less on V to I
being special than a model trained on real keys alone. `docs/hypotheses.md` was not changed.

### 13. Training on the CPU
The models are small enough, and a rerun with the same number of threads gives the same numbers. Three
runs at a time, two threads each.

### 14. Settings chosen by the sweep
3 layers, 4 heads, width 128, dropout 0.1, rotary positions (424,704 parameters). Ten settings, two seeds each.
Validation loss decided, and no smaller model came within 0.01. All five final seeds beat every baseline.

### 15. The logit difference was the wrong measure for "is this about V?"
Swapping V out barely changed it, because the model ranks I above IV, vi and ii after almost any chord. I kept the
original results and verdicts, wrote H7 with a measure that does react to V, and committed its pass marks before running
it (experiment 09). The test songs were still locked, so they are a fair check of both.
Rejected: quietly replacing check E, or reporting H3 as proof of a lookup.

### 16. The H4a pass is reported as probably copying
The model beats the trigram at telling which Vs resolve, and the pass mark was met. A check added afterwards
(`first_V_check.py`, validation only) shows no advantage on the first V of a song, so the edge comes from remembering
where an earlier V went. The verdict stays "passed", and the explanation goes next to it wherever it appears.
Rejected: running that check on the test songs, since it was not planned before they were opened.

### 17. One source for every number
`writeup/numbers.py` reads `results/` and names each value. The paper, README and outcome notes are templates filled by
`make report`, and the dashboard is exported by `make dashboard`. Figures show validation songs, where the work was done;
the paper's tables put the test numbers next to them.

### 18. The dashboard steps through validation songs
The model never trained on them, and the test songs stay out of anything browsable. Songs are picked by a rule (most weeks on
the chart, with a first and a repeated V to I in the first 40 chords, no key change), not by which look best.
