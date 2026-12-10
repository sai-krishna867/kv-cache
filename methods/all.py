"""Every method in the study, by name. Used by both runners."""

from methods.attention import attention
from methods.random_pick import random_pick
from methods.residual import residual
from methods.selective import selective
from methods.sinks_recency import sinks_recency
from methods.uniform import uniform
from packed.convert import packed_selective, packed_uniform

METHODS = {
    "B0": lambda cache, ops: None,  # BF16, untouched
    "U8": uniform(8),
    "U4": uniform(4),
    "U3": uniform(3),
    "U2g32": uniform(2, 32),
    "Q82": selective(residual, 0.164),  # about 3.5 bits, like U3
    "A82": selective(attention, 0.164),
    "S82": selective(sinks_recency, 0.164),
    "R82": selective(random_pick, 0.164),
    "Q82b3": selective(residual, 0.082),  # about 3.0 bits, like U2g32
}

# The same methods really stored small (packed codes, unpacked before each attention step).
# Same answers as the fake versions above; adds the measured cache size to each row. Run with --methods.
PACKED = {
    "P-U8": packed_uniform(8),
    "P-U4": packed_uniform(4),
    "P-U3": packed_uniform(3),
    "P-U2g32": packed_uniform(2, 32),
    "P-Q82": packed_selective(residual, 0.164),
    "P-A82": packed_selective(attention, 0.164),
    "P-S82": packed_selective(sinks_recency, 0.164),
    "P-R82": packed_selective(random_pick, 0.164),
    "P-Q82b3": packed_selective(residual, 0.082),
}
