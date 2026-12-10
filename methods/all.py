"""Every method in the study, by name. Used by both runners."""

from methods.attention import attention
from methods.random_pick import random_pick
from methods.residual import residual
from methods.selective import selective
from methods.sinks_recency import sinks_recency
from methods.uniform import uniform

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
