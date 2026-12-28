"""Offline AWGN stress embeddings from actual noisy PCM and frozen Wav2Vec."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,wave
from pathlib import Path
import numpy as np
import torch
from transformers import Wav2Vec2ForCTC,Wav2Vec2FeatureExtractor
from encoders.extract_features import awgn,normalize,validate_loading
ROOT=Path(__file__).resolve().parents[1]

def prepare(snr=-10.):
    path=ROOT/'assets'/f'acoustic_awgn_{snr:g}.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(meta.read_text())['sha256']:raise ValueError('AWGN cache checksum mismatch')
        return path
    local=ROOT/'assets'/'pretrained'/'acoustic'
    processor=Wav2Vec2FeatureExtractor.from_pretrained(local,local_files_only=True)
    model,info=Wav2Vec2ForCTC.from_pretrained(local,local_files_only=True,output_loading_info=True)
    loading=validate_loading('acoustic',info);model.eval().requires_grad_(False);features=[];signals=[]
    with torch.inference_mode():
        for anchor in range(3):
            with wave.open(str(ROOT/'assets'/'audio'/f'anchor_{anchor}.wav')) as f:
                x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            noisy=awgn(x,snr,seed=900+anchor);signals.append(noisy)
            inputs=processor(noisy,sampling_rate=16000,return_tensors='pt')
            features.append(model.wav2vec2(**inputs).last_hidden_state.mean(1).numpy()[0])
    np.savez_compressed(path,embeddings=normalize(np.stack(features)),waveforms=np.stack(signals))
    meta.write_text(json.dumps({'model_id':'facebook/wav2vec2-base-960h','local_path':str(local),'SNR_dB':snr,'seeds':[900,901,902],'executed':True,'frozen':True,'local_files_only':True,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),**loading},indent=2)+'\n');return path
if __name__=='__main__':print(prepare())
