"""Allocate whole blocks to the race study prior to any selection or tests."""
from .layouts import TEST as RESERVED

TEST=RESERVED[:12]
UNUSED=RESERVED[12:]
assert len(TEST)==12 and len(UNUSED)==4 and set(TEST).isdisjoint(UNUSED)
