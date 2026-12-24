"""Run with python -m streamlit run streamlit_app.py."""
import av
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer
from camera import Stream,replay,classify_window
from features import lookup,LABELS
from models import Predictor,ROOT
from views import actions,gallery,insights

st.set_page_config(page_title='SignBridge · PSL',page_icon='🫱',layout='wide')
st.html('<style>'+ (ROOT.parent/'style.css').read_text()+'</style>')
st.html('<div class="brand"><span class="mark">∿</span> SignBridge <small>PAKISTAN SIGN LANGUAGE</small></div>')
s = st.session_state
s.setdefault('message','')
s.setdefault('replay_result',('Waiting',None,None))
s.setdefault('upload_id',0)


@st.cache_resource
def load():
    return Predictor()


if 'stream' not in s:
    s.stream = Stream(load())
stream = s.stream
page = st.segmented_control('View',['Live Translator','Sign Lookup','Model Insights'],
                            default='Live Translator',label_visibility='collapsed') or 'Live Translator'


def clear():
    s.message=''
    s.editor=''


def reset():
    stream.reset()
    s.replay_result=('Waiting',None,None)
    s.upload_id+=1


def confirm(word):
    s.message=(s.message.strip()+' '+word).strip()
    s.editor=s.message
    stream.reset()
    s.replay_result=('Waiting',None,None)
    s.refresh_history=True


def panel(result):
    status,p,word = result
    color = '#ffbb61' if status=='Not sure' else '#20c9b5'
    bars=''
    for rank,i in enumerate(np.argsort(-p)[:3] if p is not None else [-1]*3):
        width = float(p[i])*100 if i>=0 else 0
        label = LABELS[i] if i>=0 else f'Choice {rank+1}'
        val = f'{width:.1f}%' if i>=0 else '—'
        bars+=f'<div class="row">{label}<b>{val}</b></div><div class="track"><div style="width:{width}%"></div></div>'
    st.html(f"""<div class="readout"><div class="row"><small>ENGLISH</small>
       <span style="color:{color}" class="{'pulse' if word else ''}">● &nbsp;{status}</span></div>
       <div class="word">{word or ('Try again' if status=='Not sure' else 'Ready' if status=='Waiting' else 'Tracking')}</div>
       <small>MODEL CONFIDENCE</small>{bars}</div>""")
    st.button('Confirm word',icon=':material/check:',type='primary',width='stretch',
              disabled=not word,on_click=confirm,args=(word,),key='accept')


def live():
    a,b = st.columns([1.4,1],gap='medium')
    active=False
    with a:
        mode=st.radio('Input',['Live camera','Video replay'],horizontal=True,label_visibility='collapsed',on_change=reset)
        if mode=='Live camera':
            face=st.selectbox('Camera',['Front camera','Rear camera'],label_visibility='collapsed',on_change=reset)
            servers=[{'urls':['stun:stun.l.google.com:19302']}]
            try:
                if 'turn' in st.secrets:
                    servers.append(dict(st.secrets['turn']))
            except FileNotFoundError:
                pass
            ctx=webrtc_streamer(key='camera'+face,video_frame_callback=stream.video,
                on_video_ended=stream.close,async_processing=True,
                rtc_configuration={'iceServers':servers},media_stream_constraints={
                    'video':{'facingMode':{'ideal':'user' if face.startswith('Front') else 'environment'},
                             'width':{'ideal':640},'height':{'ideal':480},'frameRate':{'ideal':20}},
                    'audio':False})
            active=ctx.state.playing
            if not active:
                st.markdown('**Press START and allow camera access.** Keep your upper body in view and perform one sign across 60 processed frames.')
            st.caption('Stop before switching cameras. Hosted sessions send frames to the app server for processing. No recording.')
        else:
            st.subheader('Video replay')
            st.caption('Fallback only · One isolated sign, 12–360 frames, up to 10 seconds and 24 MB. Processed in memory on the server.')
            clip=st.file_uploader('Choose a short clip',type=['mp4','mov','webm'],key=f'file{s.upload_id}',
                                  on_change=lambda:s.update(replay_result=('Waiting',None,None)))
            if clip:
                st.video(clip.getvalue(),format=clip.type)
                if st.button('Analyze replay',icon=':material/play_arrow:'):
                    try:
                        with st.spinner('Tracking hands across the clip…'):
                            s.replay_result=replay(clip.getvalue(),load())
                    except (av.error.FFmpegError,ValueError,RuntimeError,OverflowError):
                        st.error('Could not analyze this file. Try a short standard MP4 with one clear sign.')
            elif (ROOT/'gallery.npz').exists():
                st.markdown('**Landmark replay · training example**')
                st.caption('No camera or video required. This runs the model on a known example and does not measure accuracy.')
                demo=st.selectbox('Recorded sign',LABELS,on_change=reset)
                if st.button('Run landmark replay'):
                    with np.load(ROOT/'gallery.npz') as d:
                        s.replay_result=classify_window(d['seq'][LABELS.index(demo)],load())
                gallery(demo)
        st.button('Reset recognition',on_click=reset,icon=':material/restart_alt:')
        st.caption('28 signs · Check every suggestion before confirming. Other movements may also score highly.')
    with b:
        @st.fragment(run_every=.35 if active else None)
        def update():
            if s.pop('refresh_history',False):
                st.rerun()
            panel(stream.view() if active else s.replay_result if mode=='Video replay' else ('Waiting',None,None))
        update()
    st.subheader('Communication history')
    s.setdefault('editor',s.message)
    s.message=st.text_area('Edit your message',key='editor',height=90,placeholder='Confirmed words appear here. You can also type or edit.',label_visibility='collapsed')
    if s.message.strip():
        actions(s.message)
    st.button('Clear history',on_click=clear,disabled=not s.message,icon=':material/delete:')
    with st.expander(f'Practice all {len(LABELS)} signs'):
        st.write('At a service counter, try Good morning, Water and Thank you separately. Confirm each sign before continuing. This prototype is for isolated signs only and has no clinical use.')
        gallery(st.selectbox('Reference',sorted(LABELS)))


if page=='Live Translator':
    live()
elif page=='Sign Lookup':
    st.title('Sign Lookup')
    st.write('Enter one English word or phrase to see its recorded hand movement.')
    def pick():
        if s.get('choice'):
            s.query=s.choice

    text=st.text_input('English word or phrase',placeholder='Try Thank you',key='query',
                       label_visibility='collapsed',on_change=lambda:s.update(choice=None))
    if text.strip():
        if word:=lookup(text):
            gallery(word)
        else:
            st.warning('Unsupported word. Choose a sign below.')
    st.pills(f'Browse all {len(LABELS)} signs',sorted(LABELS),key='choice',on_change=pick)
else:
    insights()
