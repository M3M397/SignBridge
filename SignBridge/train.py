"""Train offline. Compare the frozen previous model only after validation."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from protocol import partitions,vary
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from features import features,LABELS
from models import train_cnn,forward,pool,Predictor,ROOT


def wilson(k,n):
    z = 1.96
    p = k/n
    mid = p+z*z/(2*n)
    half = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(mid+s*half)/(1+z*z/n) for s in (-1,1)]


def operating_point(probs,truth):
    correct = probs.argmax(1)==truth
    # Wrong confirmations cost four times a missed acceptance.
    def utility(t):
        accepted = probs.max(1)>=t
        return np.sum(accepted*np.where(correct,1,-4)), t
    return max([.65,.7,.75,.8,.85,.9,.95],key=utility)


def run():
    d = np.load('data.npz')
    seq = d['seq']
    y = np.array([LABELS.index(w) for w in d['word']])
    src = d['source']
    split = partitions(src,d['id'])
    train,val,test = (np.flatnonzero(split==part) for part in ('train','validation','test'))
    pd.DataFrame(dict(source=src,word=d['word'],sample=d['id'],split=split)).to_csv(ROOT/'split.csv',index=False)
    raw = np.stack([features(s) for s in seq])
    mean,std = raw[train].mean((0,1)),raw[train].std((0,1)).clip(.01)
    x = np.clip((raw-mean)/std,-5,5)
    rng = np.random.default_rng(17)
    jitter = np.stack([features(vary(seq[j],rng)) for j in train])
    fit_x = np.concatenate([x[train],np.clip((jitter-mean)/std,-5,5)])
    fit_y = np.tile(y[train],2)
    a = pool(fit_x)
    knn = KNeighborsClassifier(5,weights='distance',algorithm='ball_tree').fit(a,fit_y)
    nb = GaussianNB(var_smoothing=.05).fit(a,fit_y)
    w = train_cnn(fit_x,fit_y,x[val],y[val])
    models = {'CNN':lambda b:forward(b,w),'KNN':lambda b:knn.predict_proba(pool(b)),
              'Gaussian NB':lambda b:nb.predict_proba(pool(b))}
    params = {'CNN':{str(i):m for i,m in enumerate(w)},'KNN':dict(train=a,y=fit_y),
              'Gaussian NB':dict(prior=nb.class_prior_,theta=nb.theta_,var=nb.var_)}
    validation = {name:f(x[val]) for name,f in models.items()}
    scores = {name:f1_score(y[val],p.argmax(1),average='macro') for name,p in validation.items()}
    # Prefer compact temporal model on a tie.
    best = max(scores,key=scores.get)
    threshold = operating_point(validation[best],y[val])
    np.savez_compressed(ROOT/'model.npz',labels=LABELS,name=best,threshold=threshold,
                        mean=mean,std=std,**params[best])
    live = Predictor()
    np.testing.assert_allclose([live.predict(seq[i]) for i in val],validation[best],atol=1e-4)
    result = dict(selected=best,threshold=threshold,train=len(train),validation=len(val),test=len(test),models={})
    # Gallery contains only training examples with good visibility.
    examples = []
    for i in range(len(LABELS)):
        ids = train[(y[train]==i) & (src[train]=='laptop_data')]
        examples.append(max(ids,key=lambda j:seq[j].any(1).sum()))
    np.savez_compressed(ROOT/'gallery.npz',seq=seq[examples],ids=d['id'][examples])
    for name,f in models.items():
        prob = np.concatenate([f(x[batch]) for batch in np.array_split(test,10)])
        pred = prob.argmax(1)
        report = classification_report(y[test],pred,target_names=LABELS,output_dict=True,zero_division=0)
        times = []
        for i in np.resize(val,101):
            start = time.perf_counter()
            f(x[i:i+1])
            times.append((time.perf_counter()-start)*1000)
        result['models'][name] = dict(val_f1=scores[name],ms=float(np.median(times[1:])),
            report=report,cm=confusion_matrix(y[test],pred).tolist(),
            ci=wilson(int((pred==y[test]).sum()),len(test)))
        if name==best:
            take = prob.max(1)>=threshold
            result.update(accepted=int(take.sum()),correct=int((take & (pred==y[test])).sum()))
            previous = Predictor(ROOT/'previous.npz')
            prior = np.stack([previous.predict(seq[i]) for i in test])
            log = pd.DataFrame(dict(source=src[test],sample=d['id'][test],word=d['word'][test],
                previous=np.array(LABELS)[prior.argmax(1)],prediction=np.array(LABELS)[pred],
                score=prob.max(1),accepted=take))
            log.to_csv(ROOT/'predictions.csv',index=False)
            log['before'] = log.previous==log.word
            log['after'] = log.prediction==log.word
            summary = log.groupby('word').agg(total=('word','size'),old_correct=('before','sum'),
                                               new_correct=('after','sum'),accepted=('accepted','sum'))
            summary.to_csv(ROOT/'comparison_by_sign.csv')
            print(summary,log.groupby('source')[['before','after']].sum(),flush=True)
        print(name,scores[name],report['accuracy'],report['macro avg'],flush=True)
    (ROOT/'metrics.json').write_text(json.dumps(result,indent=2))
    print(best,threshold,result['accepted'],result['correct'])


if __name__=='__main__':
    run()
