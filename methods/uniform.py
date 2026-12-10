"""Uniform: every context token in every layer rounded to the same number of bits."""

from methods.window import protect


def uniform(bits, group_size=64):
    def convert(cache, ops):
        for i, (k, v) in enumerate(ops.layers(cache)):
            ops.set_layer(cache, i, ops.fake_quantize(k, bits, group_size), ops.fake_quantize(v, bits, group_size))
        protect(cache, ops, bits, group_size)

    convert.bits = bits + 32 / group_size  # plus one BF16 scale and bias per group
    return convert
