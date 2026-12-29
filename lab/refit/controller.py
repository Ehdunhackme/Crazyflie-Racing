"""Resolve the declared control program, with no post-selection changes."""
from crossgate.policy import make as previous
from .recovery import Variant,pilot

def make(entry,seed):
    if 'new' in entry:
        assert list(entry)==['new']
        return pilot(Variant(**entry['new']),seed)
    return previous(entry,seed)
