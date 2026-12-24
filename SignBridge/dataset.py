"""Audit the V2 release directly inside its ZIP."""
from collections import defaultdict
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from features import WORDS, visible, check

URL = 'https://huggingface.co/datasets/mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset/resolve/1ba8b9fc58ad01431e50031fe3fe31e4d01f689d/PakistanSignLanguageDatasetV2.zip'
SHA = '6eb55f9724e1890d1dc62f6b861d5c1c6979492edd82558831a443f4caad4830'


def prepare(path):
    path = Path(path)
    if not path.exists():
        urllib.request.urlretrieve(URL,path)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Check archive version or download again')
    groups = defaultdict(dict)
    rows, valid, seen = [], [], set()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            parts = name.split('/')
            if len(parts)==5 and name.endswith('.npy'):
                _,source,key,sample,file = parts
                groups[source,key,sample][file] = name
        inventory = pd.DataFrame(groups.keys(),columns=['source','key','id'])
        inventory.groupby(['key','source']).size().unstack().to_csv('assets/inventory.csv')
        for (source,key,sample),files in sorted(groups.items()):
            if key not in WORDS or source not in ['laptop_data','mobile_data','webcam_data']:
                continue
            row = dict(source=source,word=WORDS[key],sample=sample,status='invalid')
            rows.append(row)
            try:
                if len(files)!=60:
                    continue
                seq = np.stack([np.load(io.BytesIO(z.read(files[f'{i}.npy'])),allow_pickle=False)
                                for i in range(60)]).astype('float32')
                hands = check(seq)
            except (KeyError,ValueError,EOFError,zipfile.BadZipFile):
                continue
            digest = hashlib.sha256(seq.tobytes()).digest()
            n = visible(seq)
            mask = hands.any((2,3))
            motion = np.linalg.norm(np.diff(hands[:,:,0,:2],axis=0),axis=-1)
            movement = (motion*(mask[1:] & mask[:-1])).sum()/60
            row.update(visible=int(n),motion=float(movement),left=int(mask[:,0].sum()),
                       right=int(mask[:,1].sum()),outside=int(((hands[...,:2]<0)|(hands[...,:2]>1)).sum()))
            row['status'] = 'duplicate' if digest in seen else 'sparse' if n<36 else 'ok'
            seen.add(digest)
            if row['status']=='ok':
                valid.append(seq)
    df = pd.DataFrame(rows)
    df.to_csv('assets/audit.csv',index=False)
    clean = df[df.status=='ok'].reset_index(drop=True)
    print(df.groupby(['source','word','status']).size().unstack(),flush=True)
    print(clean.describe(),flush=True)
    np.savez_compressed('data.npz',seq=valid,word=clean.word.to_numpy(str),
                        source=clean.source.to_numpy(str),id=clean['sample'].to_numpy(str))


if __name__=='__main__':
    import sys
    Path('assets').mkdir(exist_ok=True)
    prepare(sys.argv[1] if len(sys.argv)>1 else 'v2.zip')
