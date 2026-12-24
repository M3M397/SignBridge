"""Rebuild analysis figures from saved measurements."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from features import LABELS
from models import ROOT


def save(fig,name):
    fig.tight_layout(pad=1.6)
    fig.savefig(ROOT/(name+'.png'),dpi=140)
    plt.close(fig)


def explore():
    df = pd.read_csv(ROOT/'audit.csv')
    clean = df[df.status=='ok'].copy()
    clean['camera'] = clean.source.map({'laptop_data':'Laptop','webcam_data':'Webcam','mobile_data':'Mobile'})
    clean.groupby('word')[['visible','motion','outside']].describe().to_csv(ROOT/'summary.csv')
    fig,axes = plt.subplots(2,2,figsize=(17,16))
    sns.countplot(data=clean,y='word',hue='camera',palette=['#20c9b5','#8096ff','#ffbb61'],ax=axes[0,0])
    sns.countplot(data=df,y='word',hue='status',palette={'ok':'#20c9b5','sparse':'#ffbb61','invalid':'#ef769c','duplicate':'#8096ff'},ax=axes[0,1])
    sns.histplot(data=df,x='visible',bins=20,color='#20c9b5',ax=axes[1,0])
    axes[1,0].axvline(36,color='#ffbb61',ls='--')
    sns.boxplot(data=clean,x='motion',y='word',color='#8096ff',ax=axes[1,1])
    for ax,title,label in zip(axes.flat,['Usable recordings','Quality audit','Frames with a hand','Wrist movement'],
                              ['Sequences','Sequences','Frames per recording','Image units per frame, both hands']):
        ax.set(title=title,xlabel=label,ylabel='')
    save(fig,'eda')


def evaluate():
    results = json.loads((ROOT/'metrics.json').read_text())
    rows = []
    for name,m in results['models'].items():
        fig,ax = plt.subplots(figsize=(14,13))
        sns.heatmap(m['cm'],xticklabels=LABELS,yticklabels=LABELS,cmap='crest',annot=True,
                    fmt='d',cbar=False,ax=ax)
        ax.tick_params(axis='x',rotation=90)
        ax.set(title=name+'  /  Held-out webcam and mobile recordings',xlabel='Predicted',ylabel='Recorded label')
        save(fig,name.replace(' ',''))
        r = m['report']
        rows.append([name,r['accuracy'],*[r['macro avg'][k] for k in ['precision','recall','f1-score']]])
    table = pd.DataFrame(rows,columns=['Model','Accuracy','Precision','Recall','F1']).set_index('Model')
    ax = table.plot.barh(figsize=(9,4.5),color=['#20c9b5','#8096ff','#ffbb61','#f5f7fa'])
    ax.set(xlim=(0,1.02),ylabel='',xlabel='Held-out score   /   Macro averages for precision, recall and F1')
    ax.legend(loc='lower center',ncol=4,bbox_to_anchor=(.5,1))
    save(ax.figure,'comparison')


if __name__=='__main__':
    plt.style.use('dark_background')
    plt.rcParams.update({'figure.facecolor':'#172235','axes.facecolor':'#172235','axes.edgecolor':'#526682'})
    explore()
    evaluate()
