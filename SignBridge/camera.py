"""Per-stream tracking and decision state. Never retain video frames."""
from collections import deque
from threading import RLock
from time import monotonic
import io
import av
import cv2
import numpy as np
from features import FRAMES, LABELS, visible


class Tracker:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp.solutions
        self.net = self.mp.holistic.Holistic(min_detection_confidence=.4,min_tracking_confidence=.4)

    def read(self,image,draw=True):
        r = self.net.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        out = np.zeros((2,21,3),np.float32)
        d = self.mp.drawing_utils
        for i,hand in enumerate((r.left_hand_landmarks,r.right_hand_landmarks)):
            if hand:
                out[i] = [(p.x,p.y,p.z) for p in hand.landmark]
                if draw:
                    d.draw_landmarks(image,hand,self.mp.holistic.HAND_CONNECTIONS,
                        d.DrawingSpec((250,247,245),2,3),d.DrawingSpec((181,201,32),2))
        return out.ravel()


def decide(p,threshold):
    return LABELS[int(p.argmax())] if p.max()>=threshold else None


def replay(data,model):
    frames = []
    with av.open(io.BytesIO(data)) as container:
        if not container.streams.video:
            raise ValueError('No video track')
        track = container.streams.video[0]
        if track.width*track.height>4096*2160:
            raise ValueError('Use a smaller video')
        for frame in container.decode(video=0):
            if len(frames)>=360 or (frame.time or 0)>10:
                raise ValueError('Trim to one sign, up to 10 seconds and 360 frames')
            ratio = min(1,480/max(frame.width,frame.height))
            frames.append(frame.reformat(width=int(frame.width*ratio),height=int(frame.height*ratio),
                                         format='bgr24').to_ndarray())
    if len(frames)<12:
        raise ValueError('At least 12 frames required')
    tracker = Tracker()
    try:
        seq = np.stack([tracker.read(frames[i],False) for i in np.linspace(0,len(frames)-1,60).round().astype(int)])
    finally:
        tracker.net.close()
    return classify_window(seq,model)


def classify_window(seq,model):
    if visible(seq)<36:
        return 'Not sure',None,None
    p = model.predict(seq)
    word = decide(p,model.threshold)
    return ('Confident' if word else 'Not sure'),p,word


class Stream:
    def __init__(self,model):
        self.model = model
        self.lock = RLock()
        self.tracker = None
        self.reset()

    def reset(self):
        with self.lock:
            self.frames = deque(maxlen=FRAMES)
            self.scores = deque(maxlen=3)
            self.last = self.until = self.gap = self.count = 0
            self.result = ('Waiting',None,None)

    def close(self):
        with self.lock:
            self.reset()
            if self.tracker:
                self.tracker.net.close()
                self.tracker = None

    def view(self):
        with self.lock:
            if monotonic()-self.last>2:
                self.reset()
            return self.result

    def push(self,row,now):
        with self.lock:
            if now-self.last>2:
                self.reset()
            self.last = now
            if now<self.until:
                return
            if self.until:
                self.reset()
                self.last = now
            self.gap = 0 if row.any() else self.gap+1
            if self.gap>=10:
                self.reset()
                return
            if not row.any() and not self.frames:
                return
            self.frames.append(row)
            self.count+=1
            if self.count<60:
                self.result=(f'Recognizing · {self.count}/60',None,None)
                return
            if self.count%4:
                return
            seq = np.stack(self.frames)
            if visible(seq)<36 or self.gap:
                self.scores.clear()
                self.result=('Not sure',None,None)
                return
            self.scores.append(self.model.predict(seq))
            p = np.mean(self.scores,axis=0)
            stable = len(self.scores)>=2 and all(s.argmax()==p.argmax() for s in self.scores)
            word = decide(p,self.model.threshold) if stable else None
            self.result = ('Confident' if word else 'Not sure' if len(self.scores)>1 else 'Recognizing',p,word)
            if word:
                self.until = now+4

    def video(self,frame):
        image = frame.to_ndarray(format='bgr24')
        with self.lock:
            if self.tracker is None:
                self.tracker = Tracker()
            row = self.tracker.read(image)
        self.push(row,monotonic())
        return av.VideoFrame.from_ndarray(image,format='bgr24')
