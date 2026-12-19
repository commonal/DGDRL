# Selected DGDRL implementation; PAAC-derived routines are acknowledged in README.md.
import numpy as np

def split_bacth_items(items, popular):
    """Sort batch occurrences by training interaction count and split at floor(n/2). Historical spelling is retained. Caller deduplicates each half separately."""
    items = np.asarray(items)
    ordered = items[np.argsort(np.asarray(popular)[items])]
    return ordered[:len(items)//2], ordered[len(items)//2:]


def median_groups(ids, counts):
    """Partition distinct IDs. Median ties go to the high-count group."""
    ids = np.unique(ids)
    degrees = np.asarray(counts)[ids]
    high = degrees >= np.median(degrees)
    return ids[high], ids[~high]
