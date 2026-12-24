"""Training-only CNN and common CPU scorer."""
import os
from pathlib import Path
import numpy as np
from features import features, LABELS

ROOT = Path(__file__).parent/'assets'


def train_cnn(x,y,val,truth):
    os.environ['KERAS_BACKEND']='jax'
    import keras as k
    k.utils.set_random_seed(17)
    L = k.layers
    net = k.Sequential([L.Input(shape=x.shape[1:]),
                        L.Conv1D(48,5,padding='same',activation='relu'),
                        L.Conv1D(32,3,padding='same',activation='relu'),
                        L.GlobalAveragePooling1D(),L.Dropout(.25),
                        L.Dense(len(LABELS),activation='softmax')])
    net.compile(k.optimizers.Adam(.002),'sparse_categorical_crossentropy',metrics=['accuracy'])
    net.fit(x,y,validation_data=(val,truth),epochs=32,batch_size=32,verbose=2,
            callbacks=[k.callbacks.EarlyStopping(patience=6,restore_best_weights=True)])
    weights = net.get_weights()
    np.testing.assert_allclose(forward(val,weights),net.predict(val,verbose=0),atol=2e-5)
    return weights


def forward(x,weights):
    # Channels last, same padding and cross-correlation as Keras Conv1D.
    for w,b in (weights[:2],weights[2:4]):
        radius = len(w)//2
        pads = np.pad(x,((0,0),(radius,radius),(0,0)))
        x = np.maximum(0,sum(pads[:,i:i+x.shape[1]]@kernel for i,kernel in enumerate(w))+b)
    z = x.mean(axis=1)@weights[4]+weights[5]
    p = np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def pool(x):
    return x.reshape(len(x),6,10,-1).mean(2).reshape(len(x),-1)


class Predictor:
    def __init__(self,path=ROOT/'model.npz'):
        with np.load(path,allow_pickle=False) as f:
            self.params = dict(f)
        self.mean,self.std = self.params['mean'],self.params['std']
        self.threshold = float(self.params['threshold'])
        self.name = str(self.params['name'])
        if list(self.params['labels'])!=LABELS:
            raise ValueError('Model and vocabulary differ')

    def predict(self,seq):
        x = np.clip((features(seq)-self.mean)/self.std,-5,5)[None]
        p = self.params
        if self.name=='CNN':
            return forward(x,[p[str(i)] for i in range(6)])[0]
        x = pool(x)
        if self.name=='KNN':
            d = np.linalg.norm(p['train']-x,axis=1)
            ids = np.argsort(d)[:5]
            weights = (d[ids]==0).astype(float) if d[ids[0]]==0 else 1/d[ids]
            prob = np.bincount(p['y'][ids],weights=weights,minlength=len(LABELS))
        else:
            z = np.log(p['prior'])-.5*(np.log(p['var'])+(x-p['theta'])**2/p['var']).sum(1)
            prob = np.exp(z-z.max())
        return prob/prob.sum()
