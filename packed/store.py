"""Store small, unpack when needed: one layer's keys and values kept as packed low-bit codes.

What one layer stores (the same numbers the fake versions in methods/ produce, just kept small):
- context tokens at `low` bits: packed codes plus one step and bias per group,
- for selective methods, the picked tokens at 8 bits instead, with their positions,
- new tokens (question, answer) rounded to 8 bits; the newest 512 are kept unpacked,
- tokens that leave that window, packed at `low` bits.
Each time attention needs the layer, everything is unpacked into one temporary full-size copy.
`lib` is packed.mlx_lib or packed.hf_lib; both offer the same functions.
"""

WINDOW_TOKENS, WINDOW_BITS = 512, 8


class PackedStore:
    def __init__(self, lib, k, v, low, group_size, keep=None, high=8):
        """keep: optional numpy int array [kv_heads, n_keep] of token positions to store at `high` bits."""
        self.lib, self.low, self.group_size = lib, low, group_size
        self.high, self.n_context = None, k.shape[2]
        if keep is not None:  # picked tokens at high bits, the others at low bits; each stored once
            index = lib.to_index(keep, k)
            hk, hv = lib.gather(k, index), lib.gather(v, index)
            self.high = (index, lib.pack(hk, high, group_size), lib.pack(hv, high, group_size))
            rest = lib.complement(index, self.n_context)
            k, v = lib.gather(k, rest), lib.gather(v, rest)
        self.context = (lib.pack(k, low, group_size), lib.pack(v, low, group_size))
        self.old, self.window = [], None
        self.length = self.n_context
        lib.materialize(self.arrays())

    def append(self, k, v):
        """Store new tokens; return all keys and values, unpacked."""
        lib, g = self.lib, self.group_size
        k, v = lib.fake_quantize(k, WINDOW_BITS, g), lib.fake_quantize(v, WINDOW_BITS, g)
        self.window = (k, v) if self.window is None else (lib.cat([self.window[0], k]), lib.cat([self.window[1], v]))
        extra = self.window[0].shape[2] - WINDOW_TOKENS
        if extra > 0:  # the oldest window tokens drop to low bits
            wk, wv = self.window
            self.old.append((lib.pack(wk[:, :, :extra], self.low, g), lib.pack(wv[:, :, :extra], self.low, g)))
            self.window = (wk[:, :, extra:], wv[:, :, extra:])
        self.length += k.shape[2]
        return self.unpack()

    def unpack(self):
        lib = self.lib
        k, v = lib.unpack(self.context[0]), lib.unpack(self.context[1])
        if self.high is not None:
            index, hk, hv = self.high
            order = lib.arg_order(lib.complement(index, self.n_context), index)  # put tokens back in place
            k, v = lib.gather(lib.cat([k, lib.unpack(hk)]), order), lib.gather(lib.cat([v, lib.unpack(hv)]), order)
        keys = [k] + [lib.unpack(ok) for ok, _ in self.old] + ([self.window[0]] if self.window else [])
        values = [v] + [lib.unpack(ov) for _, ov in self.old] + ([self.window[1]] if self.window else [])
        return lib.cat(keys), lib.cat(values)

    def arrays(self):
        """Every array this layer keeps."""
        packs = list(self.context) + [p for pair in self.old for p in pair]
        out = [a for p in packs for a in self.lib.arrays(p)]
        if self.high is not None:
            out += [self.high[0]] + self.lib.arrays(self.high[1]) + self.lib.arrays(self.high[2])
        if self.window is not None:
            out += list(self.window)
        return out

    def nbytes(self):
        return sum(self.lib.nbytes(a) for a in self.arrays())
