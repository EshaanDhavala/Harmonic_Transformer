import numpy as np

from src.data.tokenizer import BOS, VOCAB_SIZE
from src.train.baselines import Copy, LongestMatchCopy, NGram, last_follower, longest_match

SONGS = [{"ids": [BOS, 5, 6, 5, 6, 7]}, {"ids": [BOS, 5, 7]}]


def test_bigram_counts_by_hand():
    # after 5: 6, 6, 7. With a tiny k the estimate is the raw proportion.
    p = NGram(2, SONGS, (1e-9, 1e-9, 1e-9)).prob([BOS, 5])
    assert np.isclose(p[6], 2 / 3) and np.isclose(p[7], 1 / 3)


def test_everything_is_a_distribution():
    tri = NGram(3, SONGS)
    for m in (NGram(1, SONGS), NGram(2, SONGS), tri, Copy(tri, 0.4), LongestMatchCopy(tri, [0.3] * 8)):
        for history in ([BOS], [BOS, 5, 6, 5], [BOS, 50, 60, 50]):
            p = m.prob(history)
            assert p.shape == (VOCAB_SIZE,) and np.isclose(p.sum(), 1) and (p > 0).all()


def test_copy_rules():
    assert last_follower([1, 5, 6, 5, 7, 5]) == 7
    assert last_follower([1, 5, 6]) is None
    # "8 5" matched "8 5" at the start (followed by 9) beats the later single "5"
    assert longest_match([8, 5, 9, 4, 5, 7, 8, 5]) == (9, 2)
    assert longest_match([1, 2, 3]) is None
