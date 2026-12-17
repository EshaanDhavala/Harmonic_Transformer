PY ?= python3

.PHONY: all test data baselines train experiments test-songs report dashboard clean

# everything from the raw annotations to the paper (about 3 hours on an M3 CPU, mostly `train`)
all: data baselines train experiments test-songs report dashboard

test:
	$(PY) -m pytest -q tests

data:
	$(PY) -m src.data.dataset
	$(PY) -m src.data.check_repeats

baselines: data
	$(PY) -m src.train.baselines

train:
	$(PY) -m src.train.sweep

experiments:
	$(PY) experiments/01_model_vs_baselines/run.py
	$(PY) experiments/02_head_ablation/run.py
	$(PY) experiments/03_patching/run.py
	$(PY) experiments/04_is_it_a_cadence_head/run.py
	$(PY) experiments/04_is_it_a_cadence_head/positive_control.py
	$(PY) experiments/05_other_seeds/run.py
	$(PY) experiments/06_is_it_just_a_bigram/run.py
	$(PY) experiments/07_what_attention_does/run.py
	$(PY) experiments/09_does_it_use_the_V/run.py
	$(PY) experiments/06_is_it_just_a_bigram/first_V_check.py

# the locked songs were used once; --again only recomputes those same saved numbers
test-songs:
	$(PY) experiments/08_locked_test/run.py --again

# tables, figures, paper and README numbers, from the saved files in results/ (no training needed)
report:
	$(PY) -m writeup.build

dashboard:
	$(PY) dashboard/build.py

clean:
	rm -rf checkpoints data/processed
