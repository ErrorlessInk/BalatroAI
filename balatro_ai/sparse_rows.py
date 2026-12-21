"""Slot rows of a rollout, stored without the empty ones.

Most slot rows of a frame are padding. On gold-stake play nine in ten entity rows, six in ten
inventory rows and half the candidate rows hold nothing, yet a dense rollout of 8,192 lanes
x 32 steps keeps all of them: 10.5 GB. `SparseRows` keeps a [decisions, slots, features]
array as its occupied rows only and gives dense tensors back, bit for bit, in exactly the
forms the trainer reads a rollout:

    rows[:]                 the store itself
    rows[index]             dense [len(index), slots, features]; index is a 1-D integer tensor
    rows[index, :bound]     the same, first `bound` slots only
    rows[:, :bound]         a view limited to the first `bound` slots (shares the storage)
    rows[:, :, column]      dense [decisions, slots] of one feature
    rows[keep]              the decisions a 1-D boolean tensor keeps, still packed

Anything else raises TypeError. A row is empty when every bit of it is zero, so negative
zeros and NaNs are data and come back unchanged. The store lives on the CPU.
"""
import numpy as np
import torch


class SparseRows:
    def __init__(self, offsets, slots, data, slot_count, width=None):
        # offsets [decisions + 1]: where each decision's rows start in `slots` and `data`
        self.offsets, self.slots, self.data = offsets, slots, data
        self.slot_count = int(slot_count)
        self.width = self.slot_count if width is None else int(width)

    @staticmethod
    def pack(block):
        """One [lanes, slots, features] array as (rows per lane, slot of each kept row, kept rows, slots)."""
        block = np.ascontiguousarray(block)
        if block.ndim != 3 or block.dtype.itemsize != 4:
            raise ValueError('expected a [rows, slots, features] array of 4-byte values')
        if block.shape[1] > 256:
            raise ValueError('at most 256 slots: the slot of a row is stored in a byte')
        occupied = (block.view(np.int32) != 0).any(axis=2)
        return occupied.sum(axis=1), np.nonzero(occupied)[1].astype(np.uint8), block[occupied], block.shape[1]

    @classmethod
    def from_pieces(cls, pieces):
        """Join packed blocks, in order, into one store."""
        counts = np.concatenate([piece[0] for piece in pieces])
        offsets = np.zeros(len(counts) + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        return cls(torch.from_numpy(offsets), torch.from_numpy(np.concatenate([piece[1] for piece in pieces])),
                   torch.from_numpy(np.concatenate([piece[2] for piece in pieces])), pieces[0][3])

    @classmethod
    def from_blocks(cls, blocks):
        return cls.from_pieces([cls.pack(block) for block in blocks])

    def __len__(self):
        return len(self.offsets) - 1

    @property
    def shape(self):
        return torch.Size((len(self), self.width, self.data.shape[1]))

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.offsets, self.slots, self.data))

    def to(self, device):
        if torch.device(device).type != 'cpu':
            raise NotImplementedError('a packed rollout stays on the CPU; use rollout_device cpu')
        return self

    def _rows_of(self, index):
        """For the stored rows of the given decisions: position in `index`, and position in the store."""
        start = self.offsets[index]
        counts = self.offsets[index + 1] - start
        owner = torch.repeat_interleave(torch.arange(len(index)), counts)
        first = torch.cumsum(counts, 0) - counts
        source = torch.arange(int(counts.sum())) - first[owner] + start[owner]
        return owner, source, counts

    def _within(self, width, owner, source):
        slot = self.slots[source].long()
        if width < self.slot_count:
            keep = slot < width
            owner, source, slot = owner[keep], source[keep], slot[keep]
        return owner, source, slot

    def _dense(self, index, width):
        owner, source, _ = self._rows_of(index.long())
        owner, source, slot = self._within(width, owner, source)
        out = torch.zeros((len(index), width, self.data.shape[1]), dtype=self.data.dtype)
        out[owner, slot] = self.data[source]
        return out

    def _column(self, column):
        owner, source, _ = self._rows_of(torch.arange(len(self)))
        owner, source, slot = self._within(self.width, owner, source)
        out = torch.zeros((len(self), self.width), dtype=self.data.dtype)
        out[owner, slot] = self.data[source, column]
        return out

    def _select(self, keep):
        _, source, counts = self._rows_of(keep.nonzero().squeeze(1))
        offsets = torch.zeros(len(counts) + 1, dtype=torch.int64)
        offsets[1:] = torch.cumsum(counts, 0)
        return SparseRows(offsets, self.slots[source], self.data[source], self.slot_count, self.width)

    def __getitem__(self, key):
        def whole(part):
            return isinstance(part, slice) and part == slice(None)

        def prefix(part):
            return isinstance(part, slice) and part.start is None and part.step is None and isinstance(part.stop, int)

        def vector(part):
            return isinstance(part, torch.Tensor) and part.dim() == 1

        if whole(key):
            return self
        if vector(key):
            return self._select(key) if key.dtype == torch.bool else self._dense(key, self.width)
        if isinstance(key, tuple) and len(key) == 2 and prefix(key[1]):
            width = min(self.width, key[1].stop)
            if whole(key[0]):
                return SparseRows(self.offsets, self.slots, self.data, self.slot_count, width)
            if vector(key[0]) and key[0].dtype != torch.bool:
                return self._dense(key[0], width)
        if isinstance(key, tuple) and len(key) == 3 and whole(key[0]) and whole(key[1]) and isinstance(key[2], int):
            return self._column(key[2])
        raise TypeError(f'a packed rollout is not read this way: {key!r}')
