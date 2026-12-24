"""One transform for both recorded and incoming Holistic landmarks."""
import numpy as np

WORDS = {
    'hello': 'Hello',
    'goodbye': 'Goodbye',
    'water': 'Water',
    'bring': 'Bring',
    'both': 'Both',
    'welldone': 'Well done',
    'door': 'Door',
    'bicycle': 'Bicycle',
    'thankyou': 'Thank you',
    'excuseme': 'Excuse me',
    'goodmorning': 'Good morning',
    'have_a_good_day': 'Have a good day',
    'ihaveacomplaint': 'I have a complaint',
    'donttouch': "Don't touch",
    'we': 'We',
    'all': 'All',
    'mine': 'Mine',
    'absolutely': 'Absolutely',
    'mobile_phone': 'Mobile phone',
    'atm': 'ATM',
    'bed': 'Bed',
    'garden': 'Garden',
    'umbrella': 'Umbrella',
    'tissue': 'Tissue paper',
    'toothbrush': 'Toothbrush',
    'toothpaste': 'Toothpaste',
    'shower': 'Shower',
    'shampoo': 'Shampoo',
}
LABELS = list(WORDS.values())
FRAMES = 60


def lookup(text):
    word = ' '.join(text.lower().replace('’', "'").split()).rstrip('!.?')
    if word == 'dont touch':
        word = "don't touch"
    return next((w for w in LABELS if w.lower()==word), None)


def check(seq):
    x = np.asarray(seq, dtype=np.float32)
    if x.shape != (60,126) or not np.isfinite(x).all():
        raise ValueError('Expected 60 finite frames of 126 coordinates')
    return x.reshape(60,2,21,3)


def visible(seq):
    return check(seq).any(axis=(2,3)).any(axis=1).sum()


def features(seq):
    x = check(seq)
    present = x.any(axis=(2,3))
    wrist = x[:,:,0,:2]
    # Palm size removes most scale variation. Limit jumps from tracking loss.
    relative = x[:,:,:,:2] - wrist[:,:,None,:]
    scale = np.linalg.norm(relative[:,:,[5,9,13,17]],axis=-1).mean(2)
    shape = np.clip(relative / scale.clip(.025)[:,:,None,None],-3,3)
    velocity = np.diff(wrist,axis=0,prepend=wrist[:1])
    velocity[1:] *= (present[1:] & present[:-1])[:,:,None]
    location = (wrist-.5)*present[:,:,None]
    return np.concatenate([present,location.reshape(60,-1),velocity.reshape(60,-1),
                           shape[:,:,1:].reshape(60,-1)],axis=1).astype('float32')

