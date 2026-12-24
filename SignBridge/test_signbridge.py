import io
import csv
import json
import unittest
import av
import numpy as np
from camera import Stream, decide, replay
from features import features,visible,lookup,LABELS
from models import ROOT, Predictor
from protocol import partitions,vary


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=Predictor()
        cls.samples=np.load(ROOT/'gallery.npz')['seq']

    def test_shape(self):
        sample=self.samples[0]
        self.assertEqual(features(sample).shape,(60,90))
        with self.assertRaises(ValueError):
            features(sample[:-1])
        with self.assertRaises(ValueError):
            features(sample*np.nan)
        self.assertEqual(visible(np.zeros_like(sample)),0)

    def test_geometry(self):
        x=self.samples[0].copy()
        y=x.reshape(60,2,21,3).copy()
        y[:,:,:,0]+=y.any((2,3))[:,:,None]*.03
        np.testing.assert_allclose(features(x)[:,10:],features(y.reshape(60,126))[:,10:],atol=1e-5)

    def test_load(self):
        for seq in self.samples:
            p=self.net.predict(seq)
            self.assertEqual(len(p),len(LABELS))
            self.assertAlmostEqual(float(p.sum()),1,places=5)
            np.testing.assert_allclose(p,Predictor().predict(seq))

    def test_uncertainty(self):
        self.assertIsNone(decide(np.full(len(LABELS),1/len(LABELS)),self.net.threshold))
        a,b=Stream(self.net),Stream(self.net)
        for i,row in enumerate(self.samples[0]):
            a.push(row,1+i/15)
        self.assertIsNone(a.result[2])
        self.assertFalse(b.frames)
        for i in range(12):
            a.push(np.zeros(126),6+i/15)
        self.assertFalse(a.frames)

    def test_lookup(self):
        self.assertEqual(len(LABELS),28)
        self.assertEqual(len(self.samples),len(LABELS))
        for word in LABELS:
            self.assertEqual(lookup(word.upper()+'!'),word)
        self.assertEqual(lookup('Don’t touch'),"Don't touch")
        self.assertEqual(lookup(' WELL  done '),'Well done')
        self.assertIsNone(lookup('hospital'))
        self.assertIsNone(lookup(''))

    def test_stream_rehearsal(self):
        # Training traces check integration only. They are never test metrics.
        for word,seq in zip(LABELS,self.samples):
            session=Stream(self.net)
            for i,row in enumerate(np.tile(seq,(2,1))):
                session.push(row,1+i/20)
            self.assertEqual(session.result[2],word)
            session.reset()
            self.assertIsNone(session.result[2])

    def test_replay(self):
        with self.assertRaises(av.error.FFmpegError):
            replay(b'broken file',self.net)
        out=io.BytesIO()
        with av.open(out,'w',format='mp4') as container:
            stream=container.add_stream('mpeg4',rate=15)
            stream.width,stream.height=192,144
            for i in range(15):
                frame=av.VideoFrame.from_ndarray(np.zeros((144,192,3),np.uint8),format='bgr24')
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        self.assertEqual(replay(out.getvalue(),self.net),('Not sure',None,None))

    def test_report(self):
        r=json.loads((ROOT/'metrics.json').read_text())
        self.assertEqual(len(r['models']),3)
        for m in r['models'].values():
            self.assertEqual(np.sum(m['cm']),r['test'])
            self.assertAlmostEqual(np.trace(m['cm'])/r['test'],m['report']['accuracy'])
        self.assertEqual(r['selected'],self.net.name)

    def test_partition_and_predictions(self):
        with (ROOT/'split.csv').open() as f:
            rows=list(csv.DictReader(f))
        def identity(row):
            return row['source'],row['word'],row['sample']
        self.assertEqual(len(rows),len({identity(r) for r in rows}))
        computed=partitions(np.array([r['source'] for r in rows]),[r['sample'] for r in rows])
        self.assertEqual(computed.tolist(),[r['split'] for r in rows])
        with (ROOT/'predictions.csv').open() as f:
            scored=list(csv.DictReader(f))
        self.assertEqual({identity(r) for r in rows if r['split']=='test'},{identity(r) for r in scored})
        self.assertEqual({r['word'] for r in scored},set(LABELS))
        with (ROOT/'comparison_by_sign.csv').open() as f:
            for line in csv.DictReader(f):
                group=[r for r in scored if r['word']==line['word']]
                self.assertEqual(len(group),int(line['total']))
                for key,col in [('previous','old_correct'),('prediction','new_correct')]:
                    self.assertEqual(sum(r[key]==r['word'] for r in group),int(line[col]))

    def test_camera_variation(self):
        empty=np.zeros((60,126),np.float32)
        self.assertFalse(vary(empty,np.random.default_rng(17)).any())
        sample=self.samples[0].copy()
        a=vary(sample,np.random.default_rng(17))
        np.testing.assert_array_equal(a,vary(sample,np.random.default_rng(17)))
        self.assertFalse(np.array_equal(sample,a))
        np.testing.assert_array_equal(sample,self.samples[0])


if __name__=='__main__':
    unittest.main()
