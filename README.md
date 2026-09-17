# Harmonic Transformer

A small transformer, implemented from scratch on top of PyTorch autograd (custom
attention, positional encoding, and transformer block — no `nn.Transformer` /
`nn.MultiheadAttention`), trained to predict the next chord in a chord progression.
The point of the project is what happens after training: using genuine mechanistic
interpretability — hand-built activation hooks, ablation, and activation patching,
not just attention-weight pictures — to find and causally verify a specific circuit
inside the model, starting with authentic-cadence (V→I) detection.

Status: early / in progress. See `writeup/` for the paper-structured technical
write-up once results exist, and the dashboard link (added once published) for an
interactive walkthrough of a progression with the model's internals alongside the
ablation evidence for each claim.

## Why this project

Most "attention visualization" interpretability content shows where a model looks,
not what causes its output. This project is scoped specifically to make causal
claims: does ablating a particular head change the model's prediction at a cadence
point, and does patching that head's activation from a clean run into a corrupted
run restore the original prediction? The model is kept deliberately small (a few
layers, a few heads) so that this kind of exhaustive, per-head analysis is actually
tractable, rather than a spot-check.

## Dataset

[McGill Billboard corpus](https://ddmal.music.mcgill.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/)
(Burgoyne, Wild, Fujinaga — CC0), via the official `salami_chords` annotation
release. 890 songs sampled from the Billboard Hot 100 (1958–91) with expert chord
transcriptions plus structural (verse/chorus) and key/tonic annotations, including
inline key-change points mid-song. That last part matters here specifically: it
gives Roman-numeral / cadence ground truth by transposition against the annotated
tonic, without building a separate key-estimation step, and gives free ground truth
for key-change/modulation detection if that stretch goal is reached.

Raw annotations are committed under `data/raw/McGill-Billboard/` (small, CC0 —
no reason to make this repo depend on re-downloading from Dropbox to be
reproducible). Source archive: `billboard-2.0-salami_chords.tar.gz`, index:
`billboard-2.0-index.csv`, both from the dataset's official Dropbox-hosted release
referenced by the `mirdata` project.

## Repo layout

```
data/
  raw/            # McGill Billboard chord+key annotations (committed, CC0)
  processed/      # derived Roman-numeral / tokenized datasets (generated, not committed)
src/
  data/           # annotation parsing, Roman-numeral derivation, tokenizer, dataloaders
  model/          # attention, positional encoding, transformer block, model
  train/          # training loop, baselines
  interp/         # hand-built hook manager, ablation, activation patching
experiments/       # circuit hypothesis testing (cadence detection first)
dashboard/         # static site: step through a progression, see the evidence
writeup/           # paper-structured technical write-up
```

## Setup

```
pip install -r requirements.txt
```

## Development log / milestones

Tracked as we go — see commit history and `writeup/` for the substantive design
decisions and results.
