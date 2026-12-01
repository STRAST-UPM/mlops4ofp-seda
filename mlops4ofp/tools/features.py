"""
Model inputs from the events of an observation window (OW).

Shared by P05 (training and evaluation) and P07 (the deployed service), so that
the deployed model receives exactly the inputs it was trained with. The
parameters (family, vocabulary, length) are learned in P05 from the training
partition and saved in preprocessing.json.
"""
import numpy as np


class Preprocessing:
    """
    Turns the event list of an OW into the input of the model. Learned from the
    training partition only: events never seen in training are ignored.
      dense_bow  count of every known event in the OW (order ignored)
      sequence   the last max_len known events, as indices 1..V (0 = padding); a window
                 without known events gets the token V+1 ("no events"), so that the
                 average of sequence_embedding is always defined
    """

    def __init__(self, family, vocab, max_len):
        self.family, self.vocab, self.max_len = family, [int(v) for v in vocab], int(max_len)
        size = (max(self.vocab) if self.vocab else 0) + 1
        self.index = np.zeros(size, np.int32)                     # event id -> 1..V (0: unknown)
        self.index[self.vocab] = np.arange(1, len(self.vocab) + 1)
        self.empty_token = len(self.vocab) + 1

    @classmethod
    def fit(cls, family, off, vals, idx):
        lens = np.diff(off)
        in_train = np.zeros(lens.size, bool)
        in_train[idx] = True
        events = np.unique(vals[np.repeat(in_train, lens)])
        max_len = max(int(np.percentile(lens[idx], 95)), 1) if idx.size else 1
        return cls(family, events, max_len)

    def map(self, vals):
        out = np.zeros(vals.size, np.int32)
        known = vals < self.index.size
        out[known] = self.index[vals[known]]
        return out

    def transform(self, off, vals, rows):
        """Model input for the windows `rows` (vectorised over the whole batch)."""
        rows = np.asarray(rows)
        n = rows.size
        a, z = off[rows], off[rows + 1]
        lens = z - a
        starts = np.concatenate([[0], np.cumsum(lens)])
        elem = np.repeat(a - starts[:-1], lens) + np.arange(starts[-1])     # positions in `vals`
        row = np.repeat(np.arange(n), lens)
        tok = self.map(vals[elem])
        keep = tok > 0                                                       # events seen in training
        tok, row = tok[keep], row[keep]
        if self.family == "dense_bow":
            x = np.zeros((n, len(self.vocab)), np.float32)
            np.add.at(x, (row, tok - 1), 1.0)
            return x
        # sequences: the last max_len known events of each window, right-aligned (0 = padding)
        count = np.bincount(row, minlength=n)
        first = np.concatenate([[0], np.cumsum(count)])[:-1]
        from_end = count[row] - (np.arange(row.size) - first[row])          # 1 = last event of its window
        keep = from_end <= self.max_len
        x = np.zeros((n, self.max_len), np.int32)
        x[row[keep], self.max_len - from_end[keep]] = tok[keep]
        x[count == 0, -1] = self.empty_token
        return x

    def to_json(self):
        return {"family": self.family, "vocabulary": self.vocab, "max_len": self.max_len,
                "empty_token": None if self.family == "dense_bow" else self.empty_token}
