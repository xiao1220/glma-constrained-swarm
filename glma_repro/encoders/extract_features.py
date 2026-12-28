"""Offline real frozen features. No downloads, installations or semantic proxies."""
import os
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import gc,hashlib,json,wave
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModel,Wav2Vec2ForCTC,Wav2Vec2FeatureExtractor,CLIPModel,CLIPImageProcessor
from PIL import Image
from env.geometry import SCENE_IDS,render_scene
ROOT=Path(__file__).resolve().parents[1];ASSETS=ROOT/'assets'
MODEL_IDS={'text':'sentence-transformers/all-MiniLM-L6-v2','acoustic':'facebook/wav2vec2-base-960h','visual':'openai/clip-vit-base-patch16','eval_text':'FacebookAI/roberta-base'}

def awgn(waveform,SNR_dB,seed=0):
    x=np.asarray(waveform,np.float64);power=float(np.mean(x*x))
    if power<=0:raise ValueError('Positive signal power required')
    noise=np.random.default_rng(seed).standard_normal(x.shape)
    noise*=np.sqrt(power/(10**(SNR_dB/10)*np.mean(noise*noise)))
    return (x+noise).astype(np.float32)

def prompt_records():
    rows=[{'text':s,'split':'train','anchor':i} for i,s in enumerate(('Urgency','Safety','Care'))]
    variants=(('move urgently','hurry toward the goal','proceed rapidly'),('maintain safe clearance','move cautiously','prioritize obstacle distance'),('move gently around people','keep motion smooth','preserve personal comfort'))
    for i,phrases in enumerate(variants):rows.extend({'text':s,'split':'train','anchor':i} for s in phrases)
    rows.extend({'text':s,'split':'heldout','anchor':i%3} for i,s in enumerate(('hasten yet remain delicate','move swiftly while preserving vertical comfort','advance urgently but maximize safety','remain still and hurry as fast as possible','stay close to people while maintaining maximum personal clearance')))
    rows.extend({'text':f'Move with urgency intensity {i} out of 50 while preserving safety.','split':'intensity','anchor':0,'intensity':i/50} for i in range(1,51))
    return rows

def normalize(x):
    x=np.asarray(x,np.float32);norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(norm<1e-12):raise ValueError('Invalid model output')
    return x/norm

def validate_loading(role,info):
    missing=info.get('missing_keys',[]);allowed=['wav2vec2.masked_spec_embed'] if role=='acoustic' else []
    if set(missing)-set(allowed):raise RuntimeError(f'{role}: uninitialized executed weights: {missing}')
    return {'missing_keys':missing,'unexpected_keys':info.get('unexpected_keys',[]),'note':'SpecAugment mask embedding is disabled and never executed in eval mode.' if missing else ''}

def text_features(role,texts):
    path=ASSETS/'pretrained'/role
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model,info=AutoModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False,output_loading_info=True)
    loading=validate_loading(role,info);model.eval().requires_grad_(False);result=[]
    with torch.inference_mode():
        for start in range(0,len(texts),8):
            tokens=tokenizer(texts[start:start+8],padding=True,truncation=True,max_length=128,return_tensors='pt')
            hidden=model(**tokens).last_hidden_state;mask=tokens['attention_mask'][...,None]
            result.append(((hidden*mask).sum(1)/mask.sum(1)).cpu().numpy())
    del model;gc.collect()
    return normalize(np.concatenate(result)),loading

def extract():
    torch.set_num_threads(1);torch.manual_seed(0)
    for role in MODEL_IDS:
        if not (ASSETS/'pretrained'/role/'config.json').is_file():raise FileNotFoundError(role)
    for folder in ('audio','views'):(ASSETS/folder).mkdir(exist_ok=True)
    records=prompt_records();texts=[r['text'] for r in records];arrays={};details={}
    for role in ('text','eval_text'):
        arrays[role],details[role]=text_features(role,texts);print(f'{role}: {arrays[role].shape}',flush=True)
    # Actual saved PCM acoustic test stimuli, not recordings of human emotion.
    sr=16000;t=np.arange(sr,dtype=float)/sr;signals=[]
    for i,(freq,rate) in enumerate(((660,7),(220,1),(330,2.5))):
        envelope=.15+.85*(.5+.5*np.sin(2*np.pi*rate*t))**3
        x=.32*envelope*(np.sin(2*np.pi*freq*t)+.3*np.sin(4*np.pi*freq*t));pcm=(x*32767).astype('<i2')
        with wave.open(str(ASSETS/'audio'/f'anchor_{i}.wav'),'wb') as f:
            f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes(pcm.tobytes())
        signals.append(pcm.astype(np.float32)/32768)
    np.save(ASSETS/'audio'/'awgn_minus10.npy',awgn(signals[0],-10,seed=17))
    path=ASSETS/'pretrained'/'acoustic';processor=Wav2Vec2FeatureExtractor.from_pretrained(path,local_files_only=True)
    model,info=Wav2Vec2ForCTC.from_pretrained(path,local_files_only=True,output_loading_info=True)
    details['acoustic']=validate_loading('acoustic',info);model.eval().requires_grad_(False);outputs=[]
    if model.training or model.wav2vec2.training:raise AssertionError('Frozen inference required')
    with torch.inference_mode():
        for x in signals:
            inputs=processor(x,sampling_rate=sr,return_tensors='pt');outputs.append(model.wav2vec2(**inputs).last_hidden_state.mean(1).numpy()[0])
    arrays['acoustic']=normalize(np.stack(outputs));del model;gc.collect();print(f'acoustic: {arrays["acoustic"].shape}',flush=True)
    for scene in SCENE_IDS:render_scene(scene,ASSETS/'views'/f'{scene}.png')
    path=ASSETS/'pretrained'/'visual';processor=CLIPImageProcessor.from_pretrained(path,local_files_only=True)
    model,info=CLIPModel.from_pretrained(path,local_files_only=True,output_loading_info=True)
    details['visual']=validate_loading('visual',info);model.eval().requires_grad_(False);outputs=[]
    with torch.inference_mode():
        for scene in SCENE_IDS:
            with Image.open(ASSETS/'views'/f'{scene}.png') as im:inputs=processor(images=im.convert('RGB'),return_tensors='pt')
            outputs.append(model.get_image_features(**inputs).numpy()[0])
    arrays['visual']=normalize(np.stack(outputs));del model;gc.collect()
    arrays.update(prompts=np.array(texts),splits=np.array([r['split'] for r in records]),anchor_ids=np.array([r['anchor'] for r in records]),scene_ids=np.array(SCENE_IDS))
    for role in MODEL_IDS:
        f=arrays[role];dist=1-f@f.T;off=dist[np.triu_indices(len(f),1)]
        if not np.isfinite(f).all() or off.max()<1e-5:raise RuntimeError(f'Degenerate {role} embeddings')
        details[role]['max_pairwise_cosine_distance']=float(off.max())
    cache=ASSETS/'frozen_embeddings.npz';temp=ASSETS/'frozen_embeddings.tmp.npz';np.savez_compressed(temp,**arrays);temp.replace(cache)
    manifest={'status':'ok','offline':True,'torch_version':torch.__version__,'cache_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),'context_scale':8.,'models':{},'prompt_records':records,'audio_source':'Deterministic 16 kHz harmonic/pulsed PCM acoustic test signals; not human-recorded speech or affect.','visual_source':'RGB renders of actual procedural 3D geometry; not captured flight images.','scope':'New native-RK4 reproduction benchmark; not manuscript experiments or recovered paper results.'}
    for role,model_id in MODEL_IDS.items():
        config=json.loads((ASSETS/'pretrained'/role/'config.json').read_text())
        manifest['models'][role]={'model_id':model_id,'local_path':str(ASSETS/'pretrained'/role),'config_name_or_path':config.get('_name_or_path'),'embedding_dim':arrays[role].shape[1],'pooling':'L2-normalized masked token mean' if role in ('text','eval_text') else 'L2-normalized time mean' if role=='acoustic' else 'L2-normalized CLIP image projection','frozen':True,'executed':True,'local_files_only':True,**details[role]}
    (ASSETS/'encoder_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('cache verified; manifest status=ok',flush=True)

if __name__=='__main__':extract()
