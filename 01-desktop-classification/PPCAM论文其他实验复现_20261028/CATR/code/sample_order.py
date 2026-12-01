"""The exact 68400 completed PPCAM batch identities; no new sample selection."""
import numpy as np
from common import ROOT


class PairedBatchSampler:
    def __init__(self):
        self.batches=np.load(ROOT/'data/paired_batches.npy',allow_pickle=False)
        assert self.batches.shape==(100,684,8)
        self.epoch=0

    def __len__(self):return 684

    def __iter__(self):
        assert self.epoch<100
        batches=self.batches[self.epoch]
        self.epoch+=1
        for row in batches:yield row.tolist()
