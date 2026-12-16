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
