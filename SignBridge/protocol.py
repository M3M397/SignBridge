"""Whole-recording split rules and training-only camera variation."""
import numpy as np
from features import check


def partitions(sources, ids):
    ids = np.asarray(ids, dtype=int)
    # Half-open ranges [0,a) training, [a,b) validation, [b,end) testing.
    # Preserve webcam IDs 10–19 for a paired check against the previous model.
    limits = {'laptop_data':(40,50), 'webcam_data':(8,10), 'mobile_data':(20,24)}
    if not set(sources) <= limits.keys() or np.any(ids<0):
        raise ValueError('Unexpected source or recording ID')
    split = np.full(len(ids),'train',dtype='<U10')
    for source,(a,b) in limits.items():
        mask = sources==source
        split[mask & (ids>=a)] = 'validation'
        split[mask & (ids>=b)] = 'test'
    return split


def vary(seq,rng):
    """Simulate small changes of framing and signing speed, never change the label."""
    hands = check(seq)
    speed = rng.uniform(.88,1.12)
    start = rng.uniform(-3,3)
    idx = np.rint((np.arange(60)-29.5)*speed+29.5+start).clip(0,59).astype(int)
    out = hands[idx].copy()
    present = out.any(axis=(2,3))
    angle = rng.uniform(-.10,.10)
    c,s = np.cos(angle),np.sin(angle)
    matrix = np.array([[c,s],[-s,c]])*rng.uniform(.9,1.1,size=2)
    offset = rng.uniform(-.055,.055,size=2)
    xy = out[...,:2]
    xy[present] = (xy[present]-.5)@matrix+.5+offset
    return out.reshape(60,126)
