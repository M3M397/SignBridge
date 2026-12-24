import json
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from features import LABELS, WORDS
from models import ROOT

SOURCE = 'https://huggingface.co/datasets/mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset'
REFS = ['65-sentences/4309-hello','65-sentences/4305-goodbye','31-drinks/7070-water',
        '72-verbs/4871-bring','63-pronouns/4096-both','65-sentences/4381-well-done!',
        '10-around-the-house/412-door','70-transport/4644-bicycle',
        '65-sentences/4369-thank-you',
        '65-sentences/4299-excuse-me',
        '65-sentences/4303-good-morning',
        '81-kfc/6740-have-a-good-day!',
        '81-kfc/6741-i-have-an-complaint',
        '65-sentences/4297-don-t-touch',
        '63-pronouns/4123-we',
        '63-pronouns/4092-all',
        '63-pronouns/4106-mine',
        '2-adverbs/209-absolutely',
        '9-appliances/296-mobile-phone',
        '12-banking/576-atm-automated-teller-machine',
        '16-bedroom/717-bed',
        '10-around-the-house/421-garden',
        '14-beach/628-umbrella',
        '13-bathroom/569-tissue-paper',
        '13-bathroom/572-toothbrush',
        '13-bathroom/573-toothpaste',
        '13-bathroom/565-shower',
        '13-bathroom/564-shampoo']


def gallery(word):
    i = LABELS.index(word)
    try:
        with np.load(ROOT/'gallery.npz') as d:
            seq = d['seq'][i].reshape(60,2,21,3)[:,:,:,:2]
            sample = d['ids'][i]
    except (OSError,ValueError,IndexError,KeyError):
        st.warning('The recorded reference is unavailable.')
        return
    st.subheader(word)
    metrics = json.loads((ROOT/'metrics.json').read_text())
    row = metrics['models'][metrics['selected']]['report'][word]
    if row['recall'] < .8:
        n = int(row['support'])
        st.warning(f'The model recognized {round(n*row["recall"])} of {n} held-out recordings of {word}. Check the suggestion carefully.')
    # Preserve recorded frame order and gaps. Frame rate is for illustration only.
    components.html("""
    <style>body{margin:0;color:#c3cede;font:14px system-ui} canvas{width:100%;height:226px;object-fit:contain;
    background:#172235;border-radius:18px}button{background:#20c9b5;color:#0b1220;border:0;
    border-radius:9px;padding:10px 18px;font-weight:700;margin-right:12px}</style>
    <canvas width="1000" height="452"></canvas><p><button>Play</button>60 recorded frames · Camera view</p>
    <script>
    const frames=DATA, canvas=document.querySelector('canvas'), c=canvas.getContext('2d'),
    btn=document.querySelector('button'), points=frames.flat(2).filter(([x,y])=>x||y);
    let range=[0,1].map(k=>[Math.min(...points.map(p=>p[k])),Math.max(...points.map(p=>p[k]))]);
    let scale=Math.min(900/(range[0][1]-range[0][0]),390/(range[1][1]-range[1][0]));
    let i=frames.findIndex(f=>f.flat(2).some(Boolean)),playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
    function draw(){
      c.clearRect(0,0,1000,452);
      for(const [side,hand] of frames[i].entries()){
        if(!hand.flat().some(Boolean))continue;
        let xy=hand.map(p=>p.map((v,k)=>(v-(range[k][0]+range[k][1])/2)*scale+(k?226:500)));
        c.lineWidth=5;c.strokeStyle=side?'#20c9b5':'#91a5ff';
        for(const ids of [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]]){
          c.beginPath();for(const j of ids)c.lineTo(...xy[j]);c.stroke();
        }
        for(const pt of xy){c.beginPath();c.fillStyle='#fff';c.arc(...pt,5,0,7);c.fill()}
      }
      btn.textContent=playing?'Pause':'Play';
    }
    btn.onclick=()=>{playing=!playing;draw()};draw();
    setInterval(()=>{if(playing){i=(i+1)%60;draw()}},75);
    </script>""".replace('DATA',json.dumps(seq.round(5).tolist())),height=302)
    st.markdown(f"Hand landmarks only · [SignSpeak dataset]({SOURCE}) · Apache 2.0 · "
                f"V2/laptop_data/{list(WORDS)[i]}/{sample} · [PSL dictionary ↗](https://psl.org.pk/dictionary/{REFS[i]})")
    st.caption('This trace shows the recorded hand movement. Check body position and facial cues in the dictionary. Playback speed is illustrative.')


def actions(value):
    safe = json.dumps(value).replace('<',r'\u003c')
    components.html("""
    <style>body{margin:0;font:14px system-ui;color:#c3cede}button{background:#22334e;color:white;
    border:1px solid #425472;border-radius:10px;font:bold 15px system-ui;padding:11px 21px;margin-right:8px}
    button:hover{border-color:#20c9b5;cursor:pointer}</style>
    <button id="copy">Copy</button><button id="say">Speak English</button><div id="msg" role="status"></div>
    <script>const text=VALUE, msg=document.querySelector('#msg');
    document.querySelector('#copy').onclick=async()=>{try{await navigator.clipboard.writeText(text);msg.textContent='Copied'}
    catch{msg.textContent='Select the text above and copy manually.'}};
    document.querySelector('#say').onclick=()=>{
      if(!window.speechSynthesis){msg.textContent='Speech unavailable. Use the text above.';return}
      const voice=speechSynthesis.getVoices().find(v=>v.localService && /^en/i.test(v.lang));
      if(!voice){msg.textContent='No local English voice available. Use the text above.';return}
      const u=new SpeechSynthesisUtterance(text);u.voice=voice;u.lang=voice.lang;
      u.onerror=()=>msg.textContent='Speech unavailable. Use the text above.';
      speechSynthesis.cancel();speechSynthesis.speak(u)};
    window.speechSynthesis?.getVoices()</script>""".replace('VALUE',safe),height=76)


def insights():
    import pandas as pd
    data = json.loads((ROOT/'metrics.json').read_text())
    st.title('Model Insights')
    st.write(f"{data['train']:,} training · {data['validation']} validation · {data['test']} held-out recordings")
    changes = pd.read_csv(ROOT/'comparison_by_sign.csv').set_index('word')
    st.caption('The previous and updated versions scored the same held-out recordings. Training now includes other recordings from both test sources. These scores do not measure accuracy on new signers.')
    cols=st.columns(2)
    for col,label in zip(cols,['Mobile phone','Garden']):
        row=changes.loc[label]
        col.metric(label,f"{row.new_correct}/{row.total}",help=f"Previously {row.old_correct}/{row.total} correct on these recordings.")
        col.caption(f"Previously {row.old_correct} of {row.total} correct")
    with st.expander('Compare all 28 signs'):
        st.dataframe(changes.rename(columns={'total':'Test count','old_correct':'Previous correct','new_correct':'Updated correct','accepted':'Above cutoff'}),width='stretch')
    st.caption('Validation macro F1 selected the model. Latency is median CPU scoring time per sequence, excluding capture and hand detection.')
    rows = []
    for name,m in data['models'].items():
        r = m['report']
        rows.append([name,*[f'{v:.1%}' for v in [m['val_f1'],r['accuracy'],*[r['macro avg'][k] for k in ['precision','recall','f1-score']]]],round(m['ms'],2)])
    st.dataframe(pd.DataFrame(rows,columns=['Model','Validation F1','Accuracy','Macro P','Macro R','Macro F1','ms']),hide_index=True)
    st.write(f"Running {data['selected']} at a {data['threshold']:.0%} score cutoff. "
             f"It accepted {data['accepted']} complete windows and got {data['correct']} of those right. The table includes every window.")
    choice = st.selectbox('Inspect a model',list(data['models']))
    m = data['models'][choice]
    st.write(f"95% Wilson interval for test accuracy · {m['ci'][0]:.1%} to {m['ci'][1]:.1%}")
    st.dataframe(pd.DataFrame({w:m['report'][w] for w in LABELS}).T.round(3),width='stretch')
    st.image(str(ROOT/(choice.replace(' ','')+'.png')),width='stretch')
    st.subheader('Recording quality and movement')
    st.image(str(ROOT/'eda.png'),width='stretch')
    audit = pd.read_csv(ROOT/'audit.csv')
    counts = audit.status.value_counts()
    st.write(f"We kept {counts['ok']:,} of {len(audit):,} sequences across {len(LABELS)} signs. "
             f"{counts.get('sparse',0)} had fewer than 36 visible frames. "
             f"Invalid recordings · {counts.get('invalid',0)}. Exact duplicates · {counts.get('duplicate',0)}.")
    st.caption('Each frame describes finger positions relative to the wrist, hand presence, wrist location and velocity. Only training frames set scaling.')
    st.caption('Repeated signers may violate the independence assumption and narrow the interval. Signer IDs were unavailable. This test measures recorded sequences, not live accuracy or generalization to new people. Unsupported movements can still score highly.')
    st.markdown(f'[SignSpeak team · Mohib Ullah Khan Sherwani · Apache 2.0]({SOURCE})')

