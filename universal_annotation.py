#!/usr/bin/env python3
"""Universal annotation schema 1.0, guideline 2.1. Local transcript-first or audio-only batch pipeline."""
import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import wave

SR=16000
DIAR="nvidia/diar_streaming_sortformer_4spk-v2.1"
LID="openai/whisper-large-v3-turbo"
LID_REV="41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
GENDER="prithivMLmods/Common-Voice-Gender-Detection-IND-En"
EMOTION="emotion2vec/emotion2vec_plus_large"
DIALECTS={"ar":"NAMAA-Space/nadi26-adi20-xls-r-300m",
          "en":"MilesPurvis/english-accent-classifier","pt":"lgris/portuguese-accent-classifier"}
ZONES={
 "ar":{"bah":"gulf","ksa":"gulf","kuw":"gulf","oma":"gulf","qat":"gulf","uae":"gulf",
       "yem":"southern_arabian_peninsula","ira":"mesopotamia","jor":"levant","leb":"levant",
       "pal":"levant","syr":"levant","egy":"north_africa","lib":"north_africa","tun":"north_africa",
       "alg":"north_africa","mor":"north_africa","mau":"northwest_africa","sud":"northeast_africa"},
 "en":{"us":"north_america","canada":"north_america","england":"europe","indian":"south_asia",
       "australia":"oceania","latin":"latin_america"},
 "pt":{"pt_br":"brazil","pt_pt":"portugal"}}
NAMES={"ar":dict(zip("msa bah ksa kuw oma qat uae yem ira jor leb pal syr egy lib tun alg mor mau sud".split(),
             ["Modern Standard Arabic","Bahraini Arabic","Saudi Arabic","Kuwaiti Arabic","Omani Arabic",
              "Qatari Arabic","Emirati Arabic","Yemeni Arabic","Iraqi Arabic","Jordanian Arabic",
              "Lebanese Arabic","Palestinian Arabic","Syrian Arabic","Egyptian Arabic","Libyan Arabic",
              "Tunisian Arabic","Algerian Arabic","Moroccan Arabic","Mauritanian Arabic","Sudanese Arabic"])),
       "en":{"us":"US English","canada":"Canadian English","england":"England English",
             "indian":"Indian English","australia":"Australian English",
             "latin":"Latin American Spanish-influenced English"},
       "pt":{"pt_br":"Brazilian Portuguese","pt_pt":"European Portuguese"}}
LOW={"","unknown","uncertain","unassessed","other","none"}

def say(x):
    print(x,flush=True)

def local_hub(repo,a,files=None,revision=None):
    from huggingface_hub import snapshot_download
    kw=dict(repo_id=repo,local_files_only=not a.download_models)
    if files: kw["allow_patterns"]=files
    if revision: kw["revision"]=revision
    return Path(snapshot_download(**kw))

def decode(p,limit):
    import numpy as np
    if not shutil.which("ffmpeg"):
        raise ValueError("FFmpeg is missing in this WSL environment.")
    demux={".wav":"wav",".mp3":"mp3"}.get(p.suffix.lower())
    if not p.is_file() or not demux:
        raise ValueError("Choose an existing local .mp3 or .wav file.")
    cmd=["ffmpeg","-nostdin","-v","error","-protocol_whitelist","file,pipe","-f",demux,
         "-i",str(p.resolve()),"-map","0:a:0","-t",str(limit+1),"-ac","1","-ar",str(SR),
         "-f","f32le","-c:a","pcm_f32le","pipe:1"]
    result=subprocess.run(cmd,capture_output=True,timeout=180,check=True)
    x=np.frombuffer(result.stdout,dtype="<f4")
    truncated=x.size>SR*limit
    x=x[:SR*limit].copy()
    if x.size<SR*1.5 or not np.isfinite(x).all() or np.std(x)<.0003:
        raise ValueError("Audio too short, silent, or invalid.")
    return x,truncated

def diarize(x,a):
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel
    if a.diar_model:
        file=a.diar_model.resolve(strict=True)
    else:
        ls=list(local_hub(DIAR,a,["*.nemo"]).glob("*.nemo"))
        if len(ls)!=1: raise ValueError("Could not select the streaming .nemo checkpoint.")
        file=ls[0]
    dev=torch.device(a.device)
    m=SortformerEncLabelModel.restore_from(restore_path=str(file),map_location=dev).to(dev).eval()
    with torch.inference_mode():
        turns=m.diarize(audio=[x],batch_size=1,sample_rate=SR)
    del m
    clear(a)
    return turns

def clear(a):
    gc.collect()
    if a.device=="cuda":
        import torch
        torch.cuda.empty_cache()

def parse(res,duration):
    if isinstance(res,tuple): res=res[0]
    if not isinstance(res,list) or len(res)!=1 or not isinstance(res[0],list):
        raise ValueError("Unexpected result from streaming speaker detector.")
    rows=[]
    for item in res[0]:
        f=item.split() if isinstance(item,str) else item
        if not isinstance(f,(tuple,list)) or len(f)<3:
            raise ValueError("Unrecognized speaker detector turn.")
        t,u=float(f[0]),float(f[1])
        who=re.fullmatch(r"(?:speaker_)?([0-9]+)",str(f[2]))
        if not math.isfinite(t) or not math.isfinite(u) or not who:
            raise ValueError("Unrecognized time or speaker ID from detector.")
        t,u=max(0,t),min(duration,u)
        if t<u: rows.append((t,u,int(who[1])))
    onset={}
    for t,u,k in sorted(rows):
        onset.setdefault(k,t)
    keys=sorted(onset,key=lambda k:(onset[k],k))
    ids={k:f"speaker_{i}" for i,k in enumerate(keys)}
    return ([(t,u,ids[k]) for t,u,k in sorted(set(rows))],
            [[ids[k],ids[h]] for k,h in zip(keys,keys[1:]) if onset[h]-onset[k]<.08])

def pieces(beg,end,who,rows):
    cur=beg
    for l,r,w in rows:
        if l>=end: break
        if w==who or r<=cur: continue
        if cur<l: yield cur,min(l,end)
        cur=max(cur,r)
        if cur>=end: return
    if cur<end: yield cur,end

def windows(x,parts,max_length=6,min_length=1.5):
    import numpy as np
    for s,e in parts:
        if e-s<min_length: continue
        n=math.ceil((e-s)/max_length)
        step=(e-s)/n
        for i in range(n):
            t,u=s+i*step,s+(i+1)*step
            v=x[round(t*SR):round(u*SR)]
            if v.size>=round(min_length*SR) and np.std(v)>=.0003:
                yield t,u,v

class HF:
    def __init__(self,repo,a,lid=False):
        import torch
        from transformers import AutoFeatureExtractor,AutoModelForSpeechSeq2Seq,AutoModelForAudioClassification
        opt=dict(local_files_only=not a.download_models,trust_remote_code=False)
        if lid: opt["revision"]=LID_REV
        self.t,self.a,self.lid=torch,a,lid
        self.f=AutoFeatureExtractor.from_pretrained(repo,**opt)
        cls=AutoModelForSpeechSeq2Seq if lid else AutoModelForAudioClassification
        self.m=cls.from_pretrained(repo,use_safetensors=True,**opt).to(a.device).eval()
        self.rate=int(getattr(self.f,"sampling_rate",SR))
        if lid:
            self.ids={k[2:-2]:v for k,v in self.m.generation_config.lang_to_id.items()
                      if re.fullmatch(r"<\|[a-z]{2,3}\|>",k)}
            if len(self.ids)<20: raise ValueError("Whisper language token map unavailable.")
            self.index=torch.tensor(list(self.ids.values()),dtype=torch.long,device=a.device)

    def __call__(self,x):
        if self.rate!=SR:
            from scipy.signal import resample_poly
            g=math.gcd(SR,self.rate)
            x=resample_poly(x,self.rate//g,SR//g)
        inputs=self.f(x,sampling_rate=self.rate,return_tensors="pt")
        inputs={k:v.to(self.a.device) for k,v in inputs.items()}
        with self.t.inference_mode():
            if self.lid:
                token=self.t.tensor([[self.m.config.decoder_start_token_id]],device=self.a.device)
                z=self.m(**inputs,decoder_input_ids=token,use_cache=False).logits[0,-1]
                vals=z.index_select(0,self.index).float().softmax(0).cpu().tolist()
                return {("fil" if k=="tl" else k):float(v) for k,v in zip(self.ids,vals)}
            z=self.m(**inputs).logits[0].float().softmax(0).cpu().tolist()
        return {str(self.m.config.id2label.get(i,i)).strip().lower():float(v) for i,v in enumerate(z)}

class LocalPilot:
    """The previously trained binary Tamil/Punjabi JSON head, for comparison only."""
    def __init__(self,path):
        import numpy as np
        self.np=np
        d=json.loads(path.read_text(encoding="utf-8-sig"))
        if d.get("schema")!="audio_agent_pilot_v1" or d.get("backend")!="whisper" or d.get("encoder_revision")!=LID_REV:
            raise ValueError("Use the Whisper Tamil/Punjabi pilot saved by the previous training run.")
        h=d["heads"]["language"]
        self.labels=list(h["classes"])
        if len(self.labels)!=2 or set(self.labels)!={"ta","pa"}:
            raise ValueError("Expected a Tamil/Punjabi language head.")
        self.weights,self.bias,self.mean,self.scale=(np.asarray(h[k],dtype=np.float64)
                                                    for k in ("coef","bias","mean","scale"))
        arrays=(self.weights,self.bias,self.mean,self.scale)
        if not all(np.isfinite(x).all() for x in arrays) or self.bias.shape!=(1,) or self.mean.ndim!=1 or self.weights.shape!=(1,self.mean.size) or self.scale.shape!=self.mean.shape or (self.scale<=0).any():
            raise ValueError("Invalid local pilot weights.")

    def __call__(self,m,x):
        np=self.np
        # Same 16 kHz feature input and real-frame mean/std as pilot training.
        v=m.f(x,sampling_rate=SR,return_tensors="pt").input_features.to(device=m.a.device,dtype=m.m.dtype)
        with m.t.inference_mode():
            z=m.m.get_encoder()(v).last_hidden_state[0,:max(1,math.ceil(len(x)/320))].float()
            emb=m.t.cat((z.mean(0),z.std(0,unbiased=False))).cpu().numpy()
        if emb.shape!=self.mean.shape:
            raise ValueError("Local pilot feature size does not match the Whisper checkpoint.")
        logit=float((self.weights@((emb-self.mean)/self.scale)+self.bias)[0])
        if not math.isfinite(logit): raise ValueError("Non-finite local pilot score.")
        p=1./(1.+math.exp(-max(-100.,min(100.,logit))))
        return {self.labels[0]:1.-p,self.labels[1]:p}

class IndicLanguage:
    """Published ONNX audio input; no execution of remote model code."""
    def __init__(self,a):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        self.labels_map=dict(zip(
            "assamese bengali bodo dogri english gujarati hindi kannada kashmiri konkani maithili malayalam manipuri marathi nepali odia punjabi sanskrit santali sindhi tamil telugu urdu".split(),
            "as bn brx doi en gu hi kn ks kok mai ml mni mr ne or pa sa sat sd ta te ur".split()))
        def fetch(name):
            return hf_hub_download("CIIL/Anuvani-LID",name,revision="3b9caa41c0a5ec5a09d38f3aecb2fa1dd6602531",
                                   local_files_only=not a.download_models)
        self.labels=[self.labels_map[n.casefold()] for n in Path(fetch("labels.txt")).read_text(encoding="utf-8").split()]
        if set(self.labels)!=set(self.labels_map.values()) or len(self.labels)!=23:
            raise ValueError("Unexpected Indic language classes")
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        self.session=ort.InferenceSession(fetch("triton_inference/assets/model/anuvani_lid.onnx"),
                                          sess_options=options,providers=["CPUExecutionProvider"])

    def __call__(self,x):
        import numpy as np
        z=self.session.run(["logits"],{"audio":np.ascontiguousarray(x[None,:],dtype=np.float32),
                                       "audio_length":np.asarray([len(x)],dtype=np.int64)})[0][0]
        if z.shape!=(23,) or not np.isfinite(z).all():
            raise ValueError("Unexpected Indic model output")
        z=np.exp(z-z.max())
        return dict(zip(self.labels,map(float,z/z.sum())))

class Emotion:
    def __init__(self,a):
        from funasr import AutoModel
        if a.emotion_model:
            source=Path(a.emotion_model).resolve(strict=True)
            if not source.is_dir(): raise ValueError("--emotion-model must be a local model directory.")
        else:
            h=Path(os.environ.get("MODELSCOPE_CACHE",Path.home()/".cache"/"modelscope"/"hub"))
            paths=[r/"iic"/"emotion2vec_plus_large" for r in [h/"models",h]]
            source=next((p for p in paths if (p/"model.pt").is_file() and (p/"config.yaml").is_file()),None)
            if source is None:
                source=local_hub(EMOTION,a,["configuration.json","config.yaml","tokens.txt","model.pt"])
        self.m=AutoModel(model=str(source),device=a.device,disable_update=True,trust_remote_code=False)

    def __call__(self,x):
        import numpy as np
        with tempfile.TemporaryDirectory(prefix="call_emotion_") as d:
            p=Path(d)/"clip.wav"
            with wave.open(str(p),"wb") as out:
                out.setparams((1,2,SR,0,"NONE","not compressed"))
                out.writeframes(np.clip(x*32768,-32768,32767).astype("<i2").tobytes())
            pred=self.m.generate(input=str(p),granularity="utterance",extract_embedding=False)
        if not pred: return {}
        return {str(k).split("/")[-1].strip().lower():float(v)
                for k,v in zip(pred[0].get("labels",[]),pred[0].get("scores",[]))}

def status(s):
    return {"label":None,"status":s}

def pool(items,min_count,minimum,margin,allowed=None):
    good=[(p,w) for p,w in items if p and all(math.isfinite(v) for v in p.values())]
    if len(good)<min_count: return status("not_enough_usable_audio")
    totals=defaultdict(float)
    votes=Counter()
    den=sum(w for _,w in good)
    for p,w in good:
        leader=max(p,key=p.get)
        votes[leader]+=1
        for k,v in p.items(): totals[k]+=v*w/den
    rank=sorted(totals,key=lambda k:-totals[k])
    k=rank[0]
    lead=totals[k]-(totals[rank[1]] if len(rank)>1 else 0.)
    if k in LOW or k.startswith("label_") or (allowed is not None and k not in allowed):
        return status("no_supported_label")
    ok=totals[k]>=minimum and lead>=margin and votes[k]/len(good)>=.6
    return {"label":k if ok else None,"status":"estimated" if ok else "weak_or_mixed_evidence",
            "top_candidate":k,"classifier_score":round(totals[k],4),"scored_windows":len(good)}

def spread(seq,n):
    return seq if len(seq)<=n else [seq[round(i*(len(seq)-1)/(n-1))] for i in range(n)]


def merge_language_votes(wide, indic):
    """Use model agreement, and never treat an Indic-only head as open-set."""
    wp=pool([(wide,1)],1,.72,.18)["label"] if wide else None
    ip=pool([(indic,1)],1,.90,.40)["label"] if indic else None
    if not ip:
        return wide,"wide_only" if wp else "neither_accepted"
    if wp==ip:
        return wide,"agree"
    if wp in {"en","ar","fr","de","pt","ru","ja","ko","zh","yue","fil"}:
        return wide,"strong_wide_language_preserved"
    if wp and wide[wp]>=.88 and wide.get(ip,0)<.10:
        return {},"detectors_disagree"
    # Indic confirms Tamil/Punjabi/etc. only when the unconstrained model
    # also assigns it meaningful probability, not merely because it is
    # the largest logit in a closed set of Indian languages.
    if wide.get(ip,0)>=.14 and sorted(wide,key=wide.get,reverse=True).index(ip)<3:
        return indic,"indic_supported_by_wide"
    return wide,"indic_only_not_promoted"

def language_evidence(items, min_windows=1, mixed_windows=1, disputed_seconds=0.0):
    """Summarize accepted windows without inventing a label for weak windows."""
    counts=Counter()
    seconds=defaultdict(float)
    scored=float(disputed_seconds)
    for item,pred in items:
        t,u,_=item
        if not pred:
            continue
        span=u-t
        scored+=span
        label=pool([(pred,1)],1,.72,.18)["label"]
        if label:
            counts[label]+=1
            seconds[label]+=span
    ranked=sorted(seconds,key=lambda k:(-seconds[k],k))
    accepted=sum(seconds.values())
    result={"label":None,"status":"weak_or_mixed_evidence" if scored else "not_enough_usable_audio",
            "language_seconds":{k:round(seconds[k],3) for k in ranked},
            "language_windows":dict(counts),"scored_window_seconds":round(scored,3),
            "accepted_window_seconds":round(accepted,3)}
    if not ranked:
        return result
    top=ranked[0]
    result["top_candidate"]=top
    repeated=[k for k in ranked if counts[k]>=mixed_windows and seconds[k]>=.2*accepted]
    if len(repeated)>=2:
        result["status"]="mixed_languages"
    elif counts[top]>=min_windows and seconds[top]>=.70*accepted and seconds[top]>=.50*scored:
        result.update(label=top,status="estimated")
    return result

def keyed(s):
    return s.strip().lower().replace("-","_").replace(" ","_")

def model_spec(x):
    rules={}
    for item in x:
        k,sep,v=item.partition("=")
        if not sep or not re.fullmatch("[a-z]{2,3}",k) or not v:
            raise ValueError("Use --dialect-model LANGUAGE=LOCAL_FOLDER (e.g. ta=models/accents/ta).")
        p=Path(v).resolve(strict=True)
        if not p.is_dir(): raise ValueError("Dialect model must be a local directory.")
        rules[k]=p
    return rules

# Cross-model and same-speaker acoustic evidence. New models are local only;
# SpeechX is loaded from safetensors, without executing repository Python.
SPEECHX="AhmedReda25300/SpeechX"
SPEECHX_REV="3a4532c759f6f6d1e31c12b7b39b0ab4aea946f8"
SPEECHX_SHA="bd7d02ca4521cacec8fc1bb01e32177bdefeee1fd76f67f5e3268cfe2c979272"
EMOTION_CHECK="Aniemore/wav2vec2-emotion-v1-crosslingual"
EMOTION_CHECK_REV="6634a4213bbc63f2e9613f4d827a1d29e3b5e0da"

class SpeechXGender:
    """Native Whisper-base encoder and gender head, verified checkpoint contract."""
    def __init__(self,a):
        import hashlib
        import torch
        from transformers import WhisperConfig,WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download
        def fetch(file):
            return Path(hf_hub_download(SPEECHX,file,revision=SPEECHX_REV,local_files_only=not a.download_models))
        cfg=json.loads(fetch("config.json").read_text())
        if cfg.get("base_model")!="openai/whisper-base" or cfg.get("d_model")!=512 or cfg.get("id2gender")!={"0":"female","1":"male"}:
            raise ValueError("Unexpected SpeechX configuration")
        path=fetch("model.safetensors")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=SPEECHX_SHA: raise ValueError("Unexpected SpeechX checkpoint SHA256")
        self.f=WhisperFeatureExtractor.from_pretrained(SPEECHX,revision=SPEECHX_REV,local_files_only=not a.download_models)
        # Explicit architecture from the published Whisper-base config.
        c=WhisperConfig(d_model=512,encoder_layers=6,encoder_attention_heads=8,encoder_ffn_dim=2048,
                       num_mel_bins=80,max_source_positions=1500,activation_function="gelu",
                       scale_embedding=False,dropout=0.,attention_dropout=0.,activation_dropout=0.,encoder_layerdrop=0.)
        self.enc=WhisperEncoder(c)
        self.head=torch.nn.Linear(512,2)
        sd=load_file(str(path),device="cpu")
        self.enc.load_state_dict({k[len("encoder."):]:v for k,v in sd.items() if k.startswith("encoder.")},strict=True)
        self.head.load_state_dict({k[len("gender_head."):]:v for k,v in sd.items() if k.startswith("gender_head.")},strict=True)
        self.enc.to(a.device).eval();self.head.to(a.device).eval()
        self.t,self.device=torch,a.device
    def __call__(self,x):
        v=self.f(x,sampling_rate=SR,return_tensors="pt").input_features.to(self.device)
        with self.t.inference_mode():
            logits=self.head(self.enc(v).last_hidden_state.mean(dim=1))[0]
            p=logits.float().softmax(0).cpu().tolist()
        return dict(zip(("female","male"),map(float,p)))

EMO_MAP={"anger":"angry","fear":"fearful","happiness":"happy","sadness":"sad","disgust":"disgusted","surprise":"surprised"}
COMMON_EMO={"angry","fearful","happy","sad","disgusted","neutral"}
ALLOWED_EMO=COMMON_EMO|{"surprised"}
ALLOWED_GENDER={"female","male"}

def usable_voice(v,min_duration=.65):
    import numpy as np
    if len(v)<SR*min_duration or not np.isfinite(v).all(): return False
    v=v-np.mean(v)
    rms=float(np.sqrt(np.mean(v*v)))
    if rms<.00035 or np.mean(np.abs(v)>=.995)>.05: return False
    frames=v[:len(v)//320*320].reshape(-1,320)
    act=np.sqrt(np.mean(frames*frames,axis=1))
    return bool(len(act) and np.mean(act>=max(.00025,float(np.percentile(act,85))*.08))>=.30)

def voice_parts(x,t,u,w,rows,max_len=8.,min_len=.65):
    for a,b in pieces(t,u,w,rows):
        if b-a<min_len: continue
        n=max(1,math.ceil((b-a)/max_len))
        for i in range(n):
            l=a+(b-a)*i/n;r=a+(b-a)*(i+1)/n
            v=x[round(l*SR):round(r*SR)]
            if usable_voice(v,min_len):
                yield l,r,v

def speaker_voice_blocks(x,rows,who):
    import numpy as np
    # Union same speaker's overlapping source intervals to avoid double counting.
    merged=[]
    for a,b,w in rows:
        if w!=who: continue
        if merged and a<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b)
        else: merged.append([a,b])
    clips=[z for a,b in merged for z in voice_parts(x,a,b,who,rows)]
    blocks=[]; parts=[]; total=0.
    def flush():
        nonlocal parts,total
        if total>=1.3:
            joined=np.concatenate([z for i,p in enumerate(parts) for z in ([p[2]] if i==0 else [np.zeros(int(SR*.08),np.float32),p[2]])])
            blocks.append({"parts":[[round(p[0],3),round(p[1],3)] for p in parts],"seconds":total,"wave":joined})
        parts=[];total=0.
    for t,u,v in clips:
        if parts and total+(u-t)>8.: flush()
        parts.append((t,u,v)); total+=u-t
        if total>=4.: flush()
    flush()
    return spread(blocks,12)

def emotion_blocks(x,t,u,w,rows):
    # Never join separate turns or borrow another speaker's emotion.
    return spread([{"parts":[[round(a,3),round(b,3)]],"seconds":b-a,"wave":v}
                   for a,b,v in voice_parts(x,t,u,w,rows,8.,.65)],6)

def acoustic_summary(model,blocks,allowed,aliases,minimum,margin,min_seconds):
    results=[]; errors=[]
    for item in blocks:
        try:
            p=model(item["wave"])
            if not p: continue
            q=defaultdict(float)
            for k,v in p.items():
                key=str(k).strip().lower().split("/")[-1]
                key=aliases.get(key,key)
                f=float(v)
                if not math.isfinite(f) or f<0 or f>1: raise ValueError("invalid probability")
                q[key]+=f
            if not q or not .85<=sum(q.values())<=1.15: raise ValueError("non-probability model output")
            results.append({"parts":item["parts"],"seconds":item["seconds"],"scores":dict(q)})
        except Exception as e:
            if len(errors)<3: errors.append(type(e).__name__+": "+str(e)[:240])
    if not results:
        return {**status("model_window_error" if errors else "not_enough_usable_audio"),"windows":[],"window_errors":errors,
                "speech_seconds":0,"scored_windows":0}
    den=sum(z["seconds"] for z in results)
    totals=defaultdict(float); counts=Counter()
    for z in results:
        p=z["scores"]
        counts[max(p,key=p.get)]+=1
        for k,v in p.items(): totals[k]+=v*z["seconds"]/den
    rank=sorted(totals,key=totals.get,reverse=True)
    k=rank[0]; lead=totals[k]-(totals[rank[1]] if len(rank)>1 else 0)
    vote=counts[k]/len(results)
    ok=k in allowed and den>=min_seconds and totals[k]>=minimum and lead>=margin and vote>=.60
    return {"label":k if ok else None,"status":"estimated" if ok else "weak_or_mixed_evidence",
            "top_candidate":k,"classifier_score":round(totals[k],4),"margin":round(lead,4),"vote_fraction":round(vote,4),
            "speech_seconds":round(den,3),"scored_windows":len(results),
            "distribution":{z:round(totals[z],4) for z in rank},"windows":results,"window_errors":errors}

def consensus(primary,secondary,allowed,kind):
    p=primary or status("model_unavailable")
    q=secondary or status("model_unavailable")
    first,second=p.get("label"),q.get("label")
    pt,qt=p.get("top_candidate"),q.get("top_candidate")
    combined={"label":None,"status":"weak_or_mixed_evidence","models":{"primary":p,"secondary":q},"score_type":"uncalibrated_classifier_scores"}
    # Model agreement does not establish factual identity or measured accuracy.
    if pt==qt and pt in allowed and p.get("speech_seconds",0)>=(2.0 if kind=="gender" else .65) and q.get("speech_seconds",0)>=(2.0 if kind=="gender" else .65):
        if first==second==pt or ((first==pt or second==pt) and min(p.get("classifier_score",0),q.get("classifier_score",0))>=(.72 if kind=="gender" else .48) and min(p.get("vote_fraction",0),q.get("vote_fraction",0))>=.60 and min(p.get("margin",0),q.get("margin",0))>=.12):
            combined.update(label=pt,status="acoustic_model_agreement")
            return combined
    # Do not replace a clearly conflicting candidate.
    if pt in allowed and qt in allowed and pt!=qt and min(p.get("classifier_score",0),q.get("classifier_score",0))>=.55:
        combined.update(status="acoustic_models_disagree");return combined
    # Secondary model has no surprise class. Treat strong primary surprise
    # as single-model evidence only, not agreement. Enthusiasm is not happy.
    if kind=="emotion" and pt=="surprised" and first=="surprised" and p.get("classifier_score",0)>=.82 and p.get("speech_seconds",0)>=1.3:
        combined.update(label=first,status="single_model_class_not_shared");return combined
    for z,other in ((p,q),(q,p)):
        if other.get("scored_windows",0)==0 and z.get("label") in allowed and z.get("classifier_score",0)>=(.90 if kind=="gender" else .82) and z.get("speech_seconds",0)>=(3.0 if kind=="gender" else 1.3):
            combined.update(label=z["label"],status="strong_single_model_estimate");return combined
    if p.get("scored_windows",0)==q.get("scored_windows",0)==0: combined["status"]="not_enough_usable_audio_or_model_unavailable"
    return combined

class CrosslingualEmotion(HF):
    def __init__(self,a):
        import torch
        from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
        opt={"local_files_only":not a.download_models,"trust_remote_code":False,"revision":EMOTION_CHECK_REV}
        self.t,self.a,self.lid=torch,a,False
        self.f=AutoFeatureExtractor.from_pretrained(EMOTION_CHECK,**opt)
        self.m=AutoModelForAudioClassification.from_pretrained(EMOTION_CHECK,use_safetensors=True,**opt).to(a.device).eval()
        self.rate=int(getattr(self.f,"sampling_rate",SR))
        got={str(v).lower() for v in self.m.config.id2label.values()}
        if got!={"anger","disgust","enthusiasm","fear","happiness","neutral","sadness"}: raise ValueError("Unexpected secondary emotion label set")


def annotations(x,rows,a):
    errors={}
    custom=model_spec(a.dialect_model)
    maps={l:{keyed(k):v for k,v in m.items()} for l,m in ZONES.items() if l not in custom}
    names={l:m.copy() for l,m in NAMES.items() if l not in custom}
    if a.region_map:
        extra=json.loads(a.region_map.read_text(encoding="utf-8-sig"))
        for lang,m in extra.items():
            maps.setdefault(lang,{}).update({keyed(k):v for k,v in m.items() if isinstance(v,str) and v.strip()})
    by=defaultdict(list)
    seg=[]
    for t,u,w in rows:
        ws=list(windows(x,pieces(t,u,w,rows)))
        for z in ws: by[w].append(z)
        by[w]
        seg.append((t,u,w,ws))
    sp={w:{"speaker_id":w,"language":status("not_assessed"),"voice_gender":status("not_assessed"),
           "dialect":status("not_assessed"),"accent_region":status("not_assessed")} for w in by}

    def phase(name,make,run):
        say("Scoring "+name+"...")
        m=None
        try:
            m=make()
            return run(m)
        except Exception as e:
            errors[name]=f"{type(e).__name__}: {e}"
            say("  "+name+" unavailable; see report model_errors.")
            return None
        finally:
            del m
            clear(a)

    selected={w:spread(sorted(v,key=lambda z:z[0]),8) for w,v in by.items()}

    def vote(m,ws,n,s,margin,allowed=None):
        return pool([(m(v),u-t) for t,u,v in ws],n,s,margin,allowed)

    # Keep per-turn results; do not pool all speaker audio into one class first.
    pilot=None
    pilot_rows={}
    if a.pilot_language_model:
        try:
            pilot=LocalPilot(a.pilot_language_model)
        except (OSError,ValueError,KeyError,ImportError) as e:
            errors["local_language_pilot"]=str(e)

    def score_language(m):
        store={}
        for t,u,w,ws in seg:
            for item in spread(ws,3):
                j,k,v=item
                key=(w,round(j,6),round(k,6))
                if key not in store:
                    wp=m(v)
                    store[key]=(item,wp)
                    if pilot is not None and "local_language_pilot" not in errors:
                        try:
                            pilot_rows[key]=pool([(pilot(m,v),1)],1,.80,.20)
                        except Exception as e:
                            pilot_rows.clear()
                            errors["local_language_pilot"]=f"{type(e).__name__}: {e}"
        return store

    scored=phase("language",lambda:HF(LID,a,lid=True),score_language) if seg else {}
    compare={"indic_window_labels":{},"window_decisions":{}}
    pilot_summary=dict(Counter(v["label"] or "unlabeled" for v in pilot_rows.values()))
    raw_wide=scored
    diag={}
    if scored:
        eligible={k:item for k,(item,p) in scored.items() if len(item[2])>=SR*3}
        if eligible:
            alt=phase("indic_language_check",lambda:IndicLanguage(a),
                      lambda m:{k:m(v) for k,(_,_,v) in eligible.items()})
            if alt is not None:
                votes=Counter()
                decisions=Counter()
                scored=dict(scored)
                for k,ip in alt.items():
                    item,wp=raw_wide[k]
                    new,status_key=merge_language_votes(wp,ip)
                    scored[k]=(item,new)
                    wi=pool([(wp,1)],1,.72,.18)["label"] if wp else None
                    ii=pool([(ip,1)],1,.90,.40)["label"] if ip else None
                    diag[k]={"wide_label":wi,"indic_label":ii,"decision":status_key}
                    votes[ii or "unlabeled"]+=1
                    decisions[status_key]+=1
                compare={"indic_window_labels":dict(votes),"window_decisions":dict(decisions)}
    def disputed(keys):
        return sum(scored[k][0][1]-scored[k][0][0] for k in set(keys) if diag.get(k,{}).get("decision")=="detectors_disagree")
    lang_by=defaultdict(list)
    if scored is not None:
        for (w,_,_),item in scored.items():
            lang_by[w].append(item)
    for w in sp:
        sp[w]["language"]=language_evidence(lang_by[w],2,2,disputed(k for k in scored if k[0]==w)) if scored is not None else status("model_unavailable")

    def language_turn(w,ws):
        if scored is None: return status("model_unavailable")
        keys=[(w,round(t,6),round(u,6)) for t,u,_ in spread(ws,3)]
        out=language_evidence([scored[k] for k in keys],disputed_seconds=disputed(keys))
        out["second_opinion"]=[{"start":k[1],"end":k[2],**diag[k]} for k in keys if k in diag]
        if a.pilot_language_model:
            out["local_tamil_punjabi_check"]=[{"start":k[1],"end":k[2],**pilot_rows[k]} for k in keys if k in pilot_rows]
        if not out["label"] and out["status"]!="mixed_languages" and any(x["decision"]=="detectors_disagree" for x in out["second_opinion"]):
            out["status"]="detectors_disagree"
        return out
    gender_source=str(a.gender_model.resolve(strict=True)) if a.gender_model else GENDER
    gblocks={w:speaker_voice_blocks(x,rows,w) for w in sp}
    eblocks=[emotion_blocks(x,t,u,w,rows) for t,u,w,_ in seg]
    def gscore(m):
        return {w:acoustic_summary(m,bs,ALLOWED_GENDER,{},.85,.25,2.0) for w,bs in gblocks.items()}
    def escore(m):
        return [acoustic_summary(m,bs,ALLOWED_EMO,EMO_MAP,.62,.14,.65) for bs in eblocks]
    gender=phase("voice_gender",lambda:HF(gender_source,a),gscore) if sp else {}
    em_primary=phase("emotion",lambda:Emotion(a),escore) if seg else []
    secondary_enabled=not getattr(a,"single_voice_model",False)
    gender2=phase("voice_gender_speechx",lambda:SpeechXGender(a),gscore) if sp and secondary_enabled else None
    em_secondary=phase("emotion_crosslingual",lambda:CrosslingualEmotion(a),escore) if seg and secondary_enabled else None
    for w in sp:
        gp=(gender or {}).get(w)
        gs=(gender2 or {}).get(w)
        result=consensus(gp,gs,ALLOWED_GENDER,"gender") if secondary_enabled else (gp or status("model_unavailable"))
        result["validation_note"]="Perceived acoustic voice class, not gender identity; models not validated for all client languages."
        result["models_used"]=[gender_source]+([SPEECHX] if secondary_enabled else [])
        sp[w]["voice_gender"]=result
    em=[]
    for i in range(len(seg)):
        ep=em_primary[i] if em_primary is not None else None
        es=em_secondary[i] if em_secondary is not None else None
        result=consensus(ep,es,ALLOWED_EMO,"emotion") if secondary_enabled else (ep or status("model_unavailable"))
        result["models_used"]=[EMOTION]+([EMOTION_CHECK] if secondary_enabled else [])
        em.append(result)

    dialect_config={**DIALECTS,**{k:str(v) for k,v in custom.items()}}
    for w,s in sp.items():
        lang=s["language"]["label"]
        s["dialect"]=status("no_dialect_model_for_language" if lang else "language_not_clear")
        s["accent_region"]=status("no_accepted_dialect")
    for lang in sorted({s["language"]["label"] for s in sp.values()} & dialect_config.keys()):
        speakers=[w for w in sp if sp[w]["language"]["label"]==lang]
        # Do not pass a code-switched window to the wrong dialect model.
        eligible={w:spread([item for item,p in lang_by[w]
                            if p and pool([(p,1)],1,.75,.20)["label"]==lang],8)
                  for w in speakers}
        d=phase("dialect_"+lang,lambda:HF(dialect_config[lang],a),
                lambda m:{w:vote(m,eligible[w],2,.75,.18) for w in speakers})
        for w in speakers:
            z=d[w] if d is not None else status("model_unavailable")
            if z["label"] and lang not in custom and keyed(z["label"]) not in names.get(lang,{}):
                z=status("unrecognized_dialect_class")
            if z["label"]:
                raw=keyed(z["label"])
                z["class"]=raw
                z["label"]=names.get(lang,{}).get(raw,z["label"])
                zone=maps.get(lang,{}).get(raw)
                sp[w]["accent_region"]={"label":zone,"status":"mapped_from_dialect"} if zone else status("dialect_has_no_region_mapping")
            sp[w]["dialect"]=z
    out=[{"start":round(t,3),"end":round(u,3),"speaker_id":w,
          "language":language_turn(w,ws),
          "emotion":em[j] if em is not None else status("model_unavailable")} for j,(t,u,w,ws) in enumerate(seg)]
    return list(sp.values()),out,errors,compare,pilot_summary


# The fields below follow the uploaded schema. Unknown values are null, never
# simulated. Model scores and review reasons live in a separate internal file.
import unicodedata
import datetime
import sys

NLI="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NER="Davlan/xlm-roberta-base-ner-hrl"
LANG_ALIAS={"fil":"tl"}
SCRIPT_LANG={
 "Tamil":{"ta"}, "Telugu":{"te"}, "Kannada":{"kn"}, "Malayalam":{"ml"},
 "Gujarati":{"gu"}, "Gurmukhi":{"pa"}, "Oriya":{"or"},
 "Devanagari":{"hi","mr","ne","sa","mai","doi","kok"},
 "Bengali":{"bn","as"}, "Arabic":{"ar","ur","fa","ps","sd","ks"},
 "Cyrillic":{"ru","uk","bg","sr","kk","mk","be"},
 "Hangul":{"ko"}, "Hiragana":{"ja"}, "Katakana":{"ja"},
 "Han":{"zh","yue","ja"}, "Thai":{"th"}, "Hebrew":{"he"},
 "Greek":{"el"}, "Latin":None}
PATTERNS=[
 ("EMAIL",r"(?iu)(?<!\w)[\w.+-]+@[\w.-]+\.[a-z]{2,}(?!\w)"),
 ("DATE",r"(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})(?!\d)"),
 ("DATE",r"(?i)\b(?:\d{1,2}\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,4}(?:,?\s+\d{4})?\b"),
 ("ID",r"(?<!\w)[A-Z]{5}\d{4}[A-Z](?!\w)"),
 ("PHONE_OR_ID",r"(?<!\d)(?:\+?\d[\s().-]*){8,19}\d(?!\d)"),
 ("URL",r"(?i)\b(?:https?://|www\.)[^\s]+"),
]
def code(z):
    return LANG_ALIAS.get(z,z)

def script_set(s):
    found=set()
    for c in s:
        if not c.isalpha(): continue
        n=unicodedata.name(c,"")
        for k,p in (("Oriya","ORIYA"),("Han","CJK"),("Han","IDEOGRAPH")):
            if p in n: found.add(k); break
        else:
            for k in SCRIPT_LANG:
                if k.upper() in n: found.add(k); break
    return found

def word_lang(w, candidates):
    scripts=script_set(w)
    if len(scripts)!=1: return None
    script=next(iter(scripts))
    langs=SCRIPT_LANG[script]
    if langs is None:
        # Latin letters do not establish English in a mixed/transliterated call.
        return next(iter(candidates)) if len(candidates)==1 and next(iter(candidates)) in {"en","fr","de","es","pt","it","tl","id","vi","tr","nl","sw","ro","pl"} else None
    possible=langs & candidates
    if len(possible)==1: return code(next(iter(possible)))
    if len(langs)==1: return code(next(iter(langs)))
    return None

def split_rows(rows,limit=28.0):
    result=[]
    for t,u,w in rows:
        n=max(1,math.ceil((u-t)/limit))
        for i in range(n):
            result.append((t+(u-t)*i/n,t+(u-t)*(i+1)/n,w))
    return sorted(set(result))

def probe(path):
    r=subprocess.run(["ffprobe","-v","error","-select_streams","a:0","-show_entries",
        "stream=sample_rate,channels,duration:format=duration,format_name",
        "-of","json",str(path)],capture_output=True,text=True,check=True,timeout=45)
    d=json.loads(r.stdout); st=d["streams"][0]
    raw=d["format"].get("duration") or st.get("duration")
    return {"id":path.stem,"path":path.name,"duration_sec":round(float(raw),3) if raw not in (None,"N/A") else None,
            "sample_rate":int(st["sample_rate"]),"channels":int(st["channels"]),"format":path.suffix.lower().lstrip("."),
            "domain":None,"recording_date":None}

def quality(x):
    import numpy as np
    rms=float(np.sqrt(np.mean(x*x)))
    clip=float(np.mean(np.abs(x)>=.999))
    issues=[]
    if rms<.012: issues.append("low_volume")
    if clip>.01: issues.append("clipping")
    # Provisional engineering quality rating, not a MOS or human assessment.
    rating=max(1,5-2*len(issues)) if issues else None
    return {"rating":rating,"noise_types":[],"issues":issues},{"rms":rms,"clipped_fraction":clip,"rating_basis":"heuristic; noise taxonomy not assessed"}

def hf_pipe(task,repo,a,model_class,**kwargs):
    from transformers import AutoTokenizer,pipeline
    opt={"local_files_only":not a.download_models,"trust_remote_code":False}
    if repo==LID: opt["revision"]=LID_REV
    if repo==LID and a.device=="cuda":
        import torch
        opt["torch_dtype"]=torch.float16
    m=model_class.from_pretrained(repo,**opt,use_safetensors=True).eval()
    tok=AutoTokenizer.from_pretrained(repo,**opt)
    return pipeline(task,model=m,tokenizer=tok,device=0 if a.device=="cuda" else -1,**kwargs)

def get_asr(a):
    from transformers import AutoFeatureExtractor,AutoModelForSpeechSeq2Seq
    fe=AutoFeatureExtractor.from_pretrained(LID,revision=LID_REV,local_files_only=not a.download_models,trust_remote_code=False)
    return hf_pipe("automatic-speech-recognition",LID,a,AutoModelForSpeechSeq2Seq,feature_extractor=fe)

def get_nli(a):
    from transformers import AutoModelForSequenceClassification
    return hf_pipe("zero-shot-classification",a.text_model,a,AutoModelForSequenceClassification)

def get_ner(a):
    from transformers import AutoModelForTokenClassification
    return hf_pipe("token-classification",a.ner_model,a,AutoModelForTokenClassification,aggregation_strategy="simple")

def classify(model,text,labels,prompt):
    if not text.strip(): return None
    p=model(text, candidate_labels=list(labels),hypothesis_template=prompt,multi_label=False)
    scores=p.get("scores",[])
    if len(scores)>1 and scores[0]>=.70 and scores[0]-scores[1]>=.18:
        return labels[p["labels"][0]]
    return None

def words_from_prediction(pred,t,u,candidates):
    words=[]; flags=[]
    for c in pred.get("chunks",[]):
        w=str(c.get("text","")).strip()
        if not w: continue
        st,en=c.get("timestamp",(None,None))
        if st is None or en is None or not math.isfinite(st) or not math.isfinite(en):
            flags.append("missing_word_timestamps"); continue
        st=max(t,t+float(st)); en=min(u,t+float(en))
        if en<=st:
            flags.append("invalid_word_timestamps"); continue
        if round(en,3)<=round(st,3):
            flags.append("invalid_word_timestamps"); continue
        words.append(dict(w=w,start=round(st,3),end=round(en,3),lang=word_lang(w,candidates),conf=None))
    if any(w["lang"] is None for w in words): flags.append("word_language_review")
    text=str(pred.get("text","")).strip()
    if text and not words: flags.append("word_alignment_missing")
    return text,words,flags

def spoken(text,lang):
    # Don't transform numbers when the actual spoken rendering is unknown.
    # Explicitly retain unresolved values for a reviewer.
    if not re.search(r"\d",text): return text,[]
    if not lang or "-" in lang: return text,["spoken_number_review"]
    try:
        from num2words import num2words
        def repl(m):
            k=m.group(1)
            # Leading zeros, numbers in dates/IDs, decimal and thousands
            # separators are not safe generic cardinal expansions.
            if len(k)>6 or (len(k)>1 and k.startswith("0")): raise ValueError()
            return num2words(int(k),lang=lang)
        if re.search(r"\d[.,/:-]\d|\d(?:[ -]\d){5,}",text): raise ValueError()
        # Percent semantics, not verified pronunciation.
        normalized=re.sub(r"(?<!\w)(\d+)(?!\w)",repl,text)
        percent={"hi":" प्रतिशत","en":" percent","fr":" pour cent","es":" por ciento","ar":" بالمئة","pt":" por cento"}
        if "%" in normalized:
            if lang not in percent: raise ValueError()
            normalized=normalized.replace("%",percent[lang])
        if re.search(r"\d",normalized): raise ValueError()
        return normalized,["spoken_normalization_estimated"]
    except (ImportError,NotImplementedError,ValueError,TypeError,OverflowError):
        return text,["spoken_number_review"]

def with_offsets(words):
    # Keep a deterministic text-to-word index for entity timestamps.
    spans=[]; pos=0; chunks=[]
    for w in words:
        if chunks: pos+=1
        v=w["w"]; chunks.append(v)
        spans.append((pos,pos+len(v),w)); pos+=len(v)
    return " ".join(chunks),spans

def entities(words,model=None):
    text,spans=with_offsets(words)
    found=[]
    def add(kind,l,r):
        match=[w for a,b,w in spans if a<r and b>l]
        if match and all(w["start"] is not None and w["end"] is not None for w in match):
            obj={"type":kind,"start":min(w["start"] for w in match),"end":max(w["end"] for w in match)}
            if obj not in found: found.append(obj)
    for kind,pattern in PATTERNS:
        for m in re.finditer(pattern,text):
            add(kind,m.start(),m.end())
    if model and text:
        for ent in model(text):
            k={"PER":"PERSON","LOC":"LOCATION","ORG":"ORGANIZATION"}.get(ent.get("entity_group"))
            if k and ent.get("score",0)>=.60 and isinstance(ent.get("start"),int) and isinstance(ent.get("end"),int):
                add(k,ent["start"],ent["end"])
    return sorted(found,key=lambda k:(k["start"],k["end"],k["type"]))

def overlaps(t,u,w,rows):
    hits=sorted((max(t,a),min(u,b)) for a,b,v in rows if v!=w and max(t,a)<min(u,b))
    merged=[]
    for a,b in hits:
        if merged and a<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b)
        else: merged.append([a,b])
    return [{"type":"overlap","start":round(a,3),"end":round(b,3)} for a,b in merged if round(b,3)>round(a,3)]

def label(a): return a.get("label") if isinstance(a,dict) else None

def language_record(turns,segments):
    seconds=Counter()
    for t in turns:
        for c,d in t["language"].get("language_seconds",{}).items():
            seconds[code(c)]+=float(d)
    # Only accepted acoustic evidence; script names describe actual text.
    order=[c for c,_ in seconds.most_common()]
    scripts=sorted(set().union(*(script_set(s["text_display"]) for s in segments)))
    return {"primary":order[0] if order else None,"secondary":order[1:],
            "code_switching":True if len(order)>1 else None,"scripts":scripts}

# Existing ASR transcript integration. Never assign estimated timings to words
# that are not matched to the source text.
from difflib import SequenceMatcher

TS_BODY=r'(?:\d{1,3}:)?\d{1,3}:\d{2}(?:[,.]\d{1,3})?'
ARROW=r'\s*(?:-->|->|→|–>|—>|[-–—])\s*'
SPKWORDS=r'speaker|spk|person|participant|agent|user|customer|caller|client|host|guest|interviewer|interviewee|sprecher|hablante|locuteur|falante|parlante|спикер|говорящий|वक्ता|متحدث|说话人|說話人|話者|화자'
SPKLABEL=r'(?:(?:'+SPKWORDS+r')[ \t_:.-]*[A-Za-z0-9]{0,8}|[A-Za-z]|\d{1,2}|S\d+)'
MARK_INLINE=re.compile(r'('+TS_BODY+r')'+ARROW+r'('+TS_BODY+r')\s*\[\s*('+SPKLABEL+r')\s*\]',re.I)
MARK_BLOCK=re.compile(r'(?im)^[ \t]*\[?('+SPKLABEL+r')\]?[ \t]*\r?\n[ \t]*('+TS_BODY+r')'+ARROW+r'('+TS_BODY+r')[ \t]*(?:\r?\n|$)')
MARK_BRACKET=re.compile(r'(?im)^[ \t]*\[\s*('+TS_BODY+r')'+ARROW+r'('+TS_BODY+r')\s*\][ \t]*:?[ \t]*')
MARK_SPEAKER_FIRST=re.compile(r'(?im)^[ \t]*\[?('+SPKLABEL+r')\]?[ \t]*:?[ \t]+\[?('+TS_BODY+r')'+ARROW+r'('+TS_BODY+r')\]?[ \t]*:?[ \t]*')

def time_value(v):
    if isinstance(v,(int,float)) and not isinstance(v,bool): return float(v)
    s=str(v).replace(",",".").strip()
    if ":" not in s: return float(s)
    val=0.
    for part in s.split(":"): val=val*60+float(part)
    return val

def transcript_key(p):
    s=unicodedata.normalize("NFKC",p.stem).casefold()
    while True:
        v=re.sub(r'(?:[ _.-]+(?:asr|transcript(?:ion)?|wav|mp3))$','',s)
        if v==s: break
        s=v
    return re.sub(r'[^\w]+','',s).replace("_","")

def find_transcript(audio,root):
    if root.is_file(): return root
    eligible=[p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".txt",".json"} and transcript_key(audio)==transcript_key(p)]
    if len(eligible)!=1: raise ValueError(f"Expected one matching ASR transcript; found {len(eligible)} for {audio.name}")
    return eligible[0]

def parse_source(path,duration):
    flags=[]
    if path.suffix.lower()==".json":
        d=json.loads(path.read_text(encoding="utf-8-sig"))
        seq=d if isinstance(d,list) else d.get("segments")
        if not isinstance(seq,list): raise ValueError("ASR JSON requires a segments array")
        vals=[]
        for r in seq:
            text=r.get("text_display",r.get("text",r.get("transcript","")))
            if not isinstance(text,str): raise ValueError("Invalid transcript text")
            who=r.get("speaker_id",r.get("speaker",r.get("spk")))
            vals.append((time_value(r["start"]),time_value(r["end"]),None if who is None else str(who),text,r.get("words",[])))
    else:
        raw=path.read_bytes()
        enc="utf-32" if raw[:4] in (b'\xff\xfe\x00\x00',b'\x00\x00\xfe\xff') else "utf-16" if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else "utf-8-sig"
        txt=raw.decode(enc)
        marks=[]
        for m in MARK_INLINE.finditer(txt): marks.append((m.start(),m.end(),m[1],m[2],m[3]))
        for pat in (MARK_BLOCK,MARK_SPEAKER_FIRST):
            for m in pat.finditer(txt): marks.append((m.start(),m.end(),m[2],m[3],m[1]))
        for m in MARK_BRACKET.finditer(txt): marks.append((m.start(),m.end(),m[1],m[2],None))
        # Prefer specific speaker-labelled marker over overlapping time-only one.
        labeled=[r for r in marks if r[4] is not None]
        marks=[r for r in marks if r[4] is not None or not any(r[0]<q[1] and q[0]<r[1] for q in labeled)]
        marks.sort(key=lambda r:(r[0],-r[1]))
        keep=[]
        for r in marks:
            if keep and r[0]<keep[-1][1]: continue
            keep.append(r)
        if not keep: raise ValueError("No timestamp range found in source ASR. Supported: inline [Speaker A], speaker then range, bracketed ASR range, or JSON segments")
        lead=txt[:keep[0][0]]
        if lead.strip(): flags.append("source_header_or_unattached_text_review")
        vals=[]
        for i,(l,r,t,u,w) in enumerate(keep):
            text=txt[r:keep[i+1][0] if i+1<len(keep) else len(txt)].strip()
            # Preserve wording and punctuation, including Unicode.
            if text: vals.append((time_value(t),time_value(u),w,text,[]))
            else: flags.append("empty_source_segment")
    out=[]
    for i,(t,u,w,text,words) in enumerate(vals,1):
        if not text.strip(): continue
        if not(math.isfinite(t) and math.isfinite(u)) or t<0 or u<t or t>=duration or u>duration+.10:
            raise ValueError(f"Source transcript timing outside audio at segment {i}; verify file match")
        f=[]
        if u>duration: u=duration;f.append("source_end_clamped_to_audio")
        if u==t:
            u=min(duration,t+.001);f.append("zero_duration_source_review")
        if round(u,3)<=round(t,3): raise ValueError("Source segment cannot be represented at millisecond precision")
        if u-t>28: f.append("long_source_segment_review")
        w=re.sub(r'\s+',' ',w.strip()).casefold() if w else None
        if w: w=re.sub(r'^(?:speaker|spk)[ _:\-]+','speaker ',w)
        out.append(dict(start=t,end=u,source_speaker=w,text=text,words=words,flags=f))
    if not out: raise ValueError("No timestamped transcript speech")
    return sorted(out,key=lambda z:(z["start"],z["end"])),flags

def source_rows(records,diar):
    onset={}
    # Never silently change existing source speaker. For unlabeled intervals
    # use audio diarization when one speaker clearly dominates.
    mapped={}
    for r in records:
        t,u,w=r["start"],r["end"],r["source_speaker"]
        if w:
            votes=Counter()
            for a,b,s in diar:
                if max(t,a)<min(u,b): votes[s]+=min(u,b)-max(t,a)
            if votes: mapped.setdefault(votes.most_common(1)[0][0],set()).add(w)
    for r in records:
        t,u,w=r["start"],r["end"],r["source_speaker"]
        if not w:
            votes=Counter()
            for a,b,s in diar:
                if max(t,a)<min(u,b): votes[s]+=min(u,b)-max(t,a)
            top=votes.most_common()
            if top and top[0][1]>=.6*(u-t) and (len(top)==1 or top[0][1]-top[1][1]>=.2*(u-t)):
                known=mapped.get(top[0][0],set())
                w=next(iter(known)) if len(known)==1 else "audio:"+top[0][0]
                r["flags"].append("speaker_assigned_by_audio")
            else:
                # Unknown source turn must not be grouped into a false identity.
                w="unassigned:"+str(len(onset)+1)
                r["flags"].append("speaker_assignment_review")
        r["chosen_speaker"]=w
        onset.setdefault(w,t)
    ids={w:f"speaker_{i}" for i,w in enumerate(sorted(onset,key=lambda k:(onset[k],k)))}
    return [(r["start"],r["end"],ids[r["chosen_speaker"]]) for r in records],ids

def token_key(w):
    return "".join(c for c in unicodedata.normalize("NFKC",w).casefold() if unicodedata.category(c)[0] in "LMN")

def align_source_words(record,estimated):
    """Exact monotonic token matches only; preserve every source token."""
    tokens=record["text"].split()
    words=[{"w":v,"start":None,"end":None,"lang":None,"conf":None} for v in tokens]
    src=record.get("words") or []
    if src:
        supplied=[]
        for w in src:
            word=w.get("w",w.get("word",w.get("text","")))
            if not isinstance(word,str) or not word.strip(): continue
            try:
                t,u=time_value(w["start"]),time_value(w["end"])
                if not(record["start"]<=t<u<=record["end"]): continue
                supplied.append({"w":word.strip(),"timestamp":(t,u),"lang":w.get("lang"),"conf":w.get("conf")})
            except (KeyError,ValueError,TypeError): continue
    else: supplied=[]
    def apply(candidates):
        unique=[w for w in candidates if token_key(w["w"])]
        ix=[i for i,z in enumerate(words) if token_key(z["w"])]
        keys=[token_key(words[i]["w"]) for i in ix]
        match=SequenceMatcher(a=keys,b=[token_key(w["w"]) for w in unique],autojunk=False)
        n=0
        for a,b,num in match.get_matching_blocks():
            for k in range(num):
                dest=words[ix[a+k]]; item=unique[b+k]
                t,u=item["timestamp"]
                # Do not replace validated source timings with estimated ones.
                if dest["start"] is not None: continue
                if t is None or u is None or not(record["start"]<=t<u<=record["end"]): continue
                rt,ru=round(t,3),round(u,3)
                if rt>=ru: continue
                before=[z["start"] for z in words[:ix[a+k]] if z["start"] is not None]
                after=[z["start"] for z in words[ix[a+k]+1:] if z["start"] is not None]
                if (before and rt<max(before)) or (after and rt>min(after)): continue
                dest.update(start=rt,end=ru,lang=item.get("lang"),conf=item.get("conf"))
                n+=1
        return n
    direct=apply(supplied)
    audio=apply(estimated)
    return words,direct,audio

def matched_audio_words(model,x,t,u):
    # Long source intervals are kept whole. ASR alignment views are bounded.
    results=[]
    for a,b,_ in split_rows([(t,u,"placeholder")]):
        v=x[round(a*SR):round(b*SR)]
        if len(v)<SR*.15: continue
        r=model({"raw":v,"sampling_rate":SR},return_timestamps="word",generate_kwargs={"task":"transcribe","do_sample":False})
        for c in r.get("chunks",[]):
            w=str(c.get("text","")).strip()
            st,en=c.get("timestamp",(None,None))
            if not w or st is None or en is None: continue
            st,en=max(a,a+float(st)),min(b,a+float(en))
            if st<en: results.append({"w":w,"timestamp":(st,en)})
    return results


def build_record(meta,rows,speaker_models,turn_models,asr,quality_value,target=None,source=None):
    ids={s["speaker_id"]:f"S{i+1}" for i,s in enumerate(speaker_models)}
    speakers=[]
    for s in speaker_models:
        sid=ids[s["speaker_id"]]
        speakers.append({"speaker_id":sid,"channel":0 if meta["channels"]==1 else None,
                         "role":None,"gender":label(s["voice_gender"]),"accent":label(s["accent_region"])})
    segs=[]
    if len(rows)!=len(turn_models) or len(rows)!=len(asr): raise ValueError("Model and source turn counts differ")
    for i,(row,tr,pred) in enumerate(zip(rows,turn_models,asr),1):
        t,u,w=row; langs=tr["language"]
        cands={code(x) for x in langs.get("language_seconds",{})}
        if label(langs): cands.add(code(label(langs)))
        lang="-".join(code(k) for k in langs.get("language_seconds",{})) if langs.get("status")=="mixed_languages" else code(label(langs))
        if source is not None:
            rec=source[i-1]
            display=rec["text"]
            words=pred["aligned_words"]
            flags=list(rec["flags"])
            for wd in words:
                if wd["lang"] is None: wd["lang"]=word_lang(wd["w"],cands)
            if any(z["start"] is None for z in words): flags.extend(["word_alignment_missing","pii_timestamp_review"])
            if pred["aligned_audio"]: flags.append("word_timing_estimated_from_audio")
        else:
            display,words,flags=words_from_prediction(pred,t,u,cands)
        # If a distinct native script is seen, retain it as lexical evidence,
        # not a replacement for acoustic language classification.
        spoken_text,normal_flags=spoken(display,lang)
        flags.extend(normal_flags)
        events=overlaps(t,u,w,rows)
        if events: flags.append("overlap_review")
        if not display: flags.append("asr_empty")
        if not lang: flags.append("language_review")
        flags.append("pii_review_required")
        flags.append("asr_and_timing_review")
        if meta["channels"]>1: flags.append("channel_assignment_review")
        segments_id=f"seg_{i:04d}"
        end=round(u,3); start=round(t,3)
        if start>=end: raise ValueError("Segment too short after timestamp rounding")
        segs.append({"segment_id":segments_id,"start":start,"end":end,"timing_source":"source_transcript" if source is not None else "automatic",
                     "speaker_id":ids[w],"language":lang,"text_display":display,"text_spoken":spoken_text,
                     "words":words,"labels":{"turn":"complete" if re.search(r"[.!?。！？।॥؟]$",display) else None,
                     "intent":None,"role":("target_speech" if ids[w]==target else "no_target_speech") if target else None,
                     "emotion":label(tr["emotion"]),"sentiment":None},
                     "events":events,"pii":entities(words),"flags":sorted(set(flags)),"confidence":None,"note":""})
    return {"schema_version":"1.0","guideline_version":"2.1","file":meta,
            "language":language_record(turn_models,segs),"speakers":speakers,
            "audio_quality":quality_value,"segments":segs,"qa":{"annotator_id":None,"reviewer_id":None,
            "status":"pending_review","score":None,"error_tags":[]}}

def validate(d):
    errors=[]
    dur=d["file"]["duration_sec"]; ids={s["speaker_id"] for s in d["speakers"]}
    if len(ids)!=len(d["speakers"]): errors.append("duplicate_speaker")
    if len({s["segment_id"] for s in d["segments"]})!=len(d["segments"]): errors.append("duplicate_segment")
    previous=-1
    for s in d["segments"]:
        t,u=s["start"],s["end"]
        if not (0<=t<u<=dur+.002) or t<previous or (u-t>28.002 and s["timing_source"]!="source_transcript") or s["speaker_id"] not in ids: errors.append("invalid_segment")
        previous=t
        for key in ("words","events","pii"):
            for w in s[key]:
                if key=="words" and w["start"] is None and w["end"] is None: continue
                if not(t-.001<=w["start"]<w["end"]<=u+.001): errors.append("invalid_"+key+"_timestamp")
    if d["qa"]["status"]=="approved" or d["qa"]["score"] is not None: errors.append("unverified_qa")
    return sorted(set(errors))

def record_run(path,a,out,transcript=None):
    import numpy as np
    meta=probe(path)
    meta.update(domain=a.domain,recording_date=a.recording_date)
    x,trunc=decode(path,a.max_seconds)
    if trunc: raise ValueError("Full recording exceeds --max-seconds. Increase it; no partial output written.")
    duration=len(x)/SR
    # Decoded PCM timeline is used for bounds.
    container_duration=meta["duration_sec"]
    meta["duration_sec"]=round(duration,3)
    source=None; source_flags=[]; source_ids={}; audio_check=None
    if transcript:
        say("  Reading matched source transcript...")
        source,source_flags=parse_source(transcript,duration)
        diar=[];ties=[]
        if getattr(a,"verify_diarization",False) or any(r["source_speaker"] is None for r in source):
            say("  Audio diarization for unlabeled turns or verification...")
            diar,ties=parse(diarize(x,a),duration)
        rows,source_ids=source_rows(source,diar)
        if diar:
            evidence=defaultdict(Counter)
            duration_by=Counter()
            for t,u,w in rows:
                duration_by[w]+=u-t
                for a0,b0,s0 in diar:
                    inter=max(0.,min(u,b0)-max(t,a0))
                    if inter: evidence[w][s0]+=inter
            dominant={w:(ev.most_common(1)[0][0] if ev else None) for w,ev in evidence.items()}
            checks=[]
            for i,(t,u,w) in enumerate(rows):
                matches=[]
                for a0,b0,s0 in diar:
                    if s0==dominant.get(w) and max(t,a0)<min(u,b0): matches.append((max(t,a0),min(u,b0)))
                merged=[]
                for a0,b0 in sorted(matches):
                    if merged and a0<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b0)
                    else: merged.append([a0,b0])
                agreement=sum(b0-a0 for a0,b0 in merged)/(u-t)
                checks.append({"source_segment":i+1,"dominant_audio_speaker":dominant.get(w),"time_overlap_fraction":round(agreement,4)})
                if agreement<.60: source[i]["flags"].append("source_audio_speaker_disagreement_review")
            audio_check={"audio_turn_count":len(diar),"source_turn_count":len(rows),"evidence":checks,
                "review_note":"Time overlap is diagnostic, not verified speaker identity. Source labels unchanged."}
    else:
        say("  Diarization...")
        rows,ties=parse(diarize(x,a),duration)
        rows=split_rows([r for r in rows if r[1]-r[0]>=.002])
    if not rows: raise ValueError("No speech turns detected")
    say("  Acoustic speaker and segment labels...")
    sm,tm,errs,compare,pilot=annotations(x,rows,a)
    say("  Matching original transcript words to audio timestamps..." if source is not None else "  Whisper speaker-turn ASR with word timestamps...")
    model=None
    preds=[]
    try:
        for i,(t,u,w) in enumerate(rows,1):
            if source is not None:
                rec=source[i-1]
                wd,direct,_=align_source_words(rec,[])
                audio=0
                if direct < len(wd):
                    if model is None: model=get_asr(a)
                    matched=matched_audio_words(model,x,t,u)
                    wd,direct,audio=align_source_words(rec,matched)
                preds.append({"aligned_words":wd,"aligned_source":direct,"aligned_audio":audio})
                if i%25==0: say(f"    {i}/{len(rows)} source turns aligned")
                continue
            if model is None: model=get_asr(a)
            v=x[round(t*SR):round(u*SR)]
            if len(v)<SR*.15: preds.append({"text":"","chunks":[]}); continue
            preds.append(model({"raw":v,"sampling_rate":SR},return_timestamps="word",
                               generate_kwargs={"task":"transcribe","do_sample":False}))
            if i%25==0: say(f"    {i}/{len(rows)} turns transcribed")
    finally:
        del model; clear(a)
    q,qdetail=quality(x)
    d=build_record(meta,rows,sm,tm,preds,q,a.target_speaker,source)
    if source is not None:
        for key,val in source_ids.items():
            role="agent" if re.fullmatch(r"agent(?:[ _-]*[a-z0-9]+)?",key) else "customer" if re.fullmatch(r"(?:customer|caller|client)(?:[ _-]*[a-z0-9]+)?",key) else None
            if role:
                sid=f"S{int(val.split('_')[-1])+1}"
                for sp in d["speakers"]:
                    if sp["speaker_id"]==sid: sp["role"]=role
    if a.target_speaker and a.target_speaker not in {s["speaker_id"] for s in d["speakers"]}:
        raise ValueError("Target speaker not present")
    say("  Text classification (role, domain, sentiment, intent)...")
    nli=None
    try:
        nli=get_nli(a)
        # Use excerpts from the actual speaker, not first-speaker assumptions.
        texts={s["speaker_id"]:" ".join(z["text_display"] for z in d["segments"] if z["speaker_id"]==s["speaker_id"])[:3000] for s in d["speakers"]}
        for s in d["speakers"]:
            if s["role"] is not None: continue
            s["role"]=classify(nli,texts[s["speaker_id"]],
                  {"a professional service representative speaking to a customer":"agent","a customer speaking to a service representative":"customer","another speaker":"other"},
                  "The person speaking is {}.")
        if getattr(a,"target_role",None):
            role_by_speaker={s["speaker_id"]:s["role"] for s in d["speakers"]}
            for z in d["segments"]:
                role=role_by_speaker[z["speaker_id"]]
                if role: z["labels"]["role"]="target_speech" if role==a.target_role else "no_target_speech"
        if not a.domain:
            d["file"]["domain"]=classify(nli," ".join(texts.values())[:3000],
                {"banking sales call":"banking_sales_call","customer support call":"customer_support_call","sales call":"sales_call","other conversation":"other"},
                "This is a {}.")
        for s in d["segments"]:
            t=s["text_display"]
            s["labels"]["sentiment"]=classify(nli,t,{"positive":"positive","neutral":"neutral","negative":"negative"},"The sentiment of this speech is {}.")
            s["labels"]["intent"]=classify(nli,t,{"normal conversational speech":"norm","a brief listener acknowledgment":"backchannel","an interruption":"interruption"},"This utterance is {}.")
    except Exception as e:
        errs["text_classification"]=f"{type(e).__name__}: {e}"
    finally:
        del nli; clear(a)
    say("  PII candidates and timestamp mapping...")
    ner=None
    try:
        ner=get_ner(a)
        for s in d["segments"]:
            s["pii"]=entities(s["words"],ner)
    except Exception as e:
        errs["named_entities"]=f"{type(e).__name__}: {e}"
    finally:
        del ner; clear(a)
    for s in d["segments"]:
        for k,v in s["labels"].items():
            if v is None: s["flags"].append(k+"_review")
        s["flags"]=sorted(set(s["flags"]))
    errors=validate(d)
    d["qa"]["error_tags"]=errors+["manual_qa_required","pii_review_required"]+["model_unavailable:"+k for k in errs]
    if errors: raise ValueError("Structural validation failed: "+", ".join(errors))
    # Exact requested output layout; detailed model provenance separate.
    details={"source_container_duration":container_duration,"speaker_models":sm,"turn_models":tm,
             "indic_comparison":compare,"pilot_comparison":pilot,"model_errors":errs,
             "quality_metrics":qdetail,"speaker_order_near_ties":ties,
             "speaker_cap_review":len(sm)>=4,"multichannel_review":meta["channels"]>1,
             "notes":["No exact geography inferred. Dialect and accent-region models only for configured languages.",
                      "ASR word timestamps estimated, confidence unavailable. Text spoken normalization is provisional.",
                      "NER coverage limited; regex detects candidate patterns; spoken PII can be missed. Do not externally share without review.",
                      "Voice-gender, emotion, text classification, quality rating and all semantic labels require validation.",
                      "No metadata means recording date unknown. QA approval and score require a reviewer.",
                      "Speaker role estimated by transcript; target selection only with explicit --target-speaker.",
                      "Turn punctuation heuristic; no music/noise/laughter event model. Only overlap is inferred.",
                      "Language ID does not establish regional dialect; scripts identify writing systems only."]}
    if source is not None:
        details["transcript_source"]={"file":transcript.name,"flags":source_flags,
            "speaker_mapping":{k:f"S{int(v.split('_')[-1])+1}" for k,v in source_ids.items()},
            "source_segments":len(source),"audio_diarization_check":audio_check,
            "source_timed_words":sum(z["aligned_source"] for z in preds),
            "audio_aligned_words":sum(z["aligned_audio"] for z in preds),
            "unmatched_words":sum(w["start"] is None for z in d["segments"] for w in z["words"])}
    out.mkdir(parents=True,exist_ok=False)
    (out/"annotation.json").write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (out/"annotation.txt").write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"words.json").write_text(json.dumps([{"speaker_id":s["speaker_id"],"segment_id":s["segment_id"],**w} for s in d["segments"] for w in s["words"]],ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"timestamps.json").write_text(json.dumps([{k:s[k] for k in ("segment_id","speaker_id","start","end","timing_source","events")} for s in d["segments"]],indent=2),encoding="utf-8")
    (out/"internal_review.json").write_text(json.dumps(details,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return {"speakers":len(d["speakers"]),"segments":len(d["segments"]),"words":sum(len(s["words"]) for s in d["segments"]),
            "accent_labels":sum(bool(s["accent"]) for s in d["speakers"]),"gender_labels":sum(bool(s["gender"]) for s in d["speakers"]),
            "emotion_labels":sum(bool(s["labels"]["emotion"]) for s in d["segments"]),
            "gender_status":dict(Counter(s["voice_gender"]["status"] for s in sm)),
            "emotion_status":dict(Counter(s["emotion"]["status"] for s in tm)),
            "pii_candidates":sum(len(s["pii"]) for s in d["segments"]),"model_errors":list(errs)}

def self_test():
    meta={"id":"sample","path":"sample.wav","duration_sec":25.0,"sample_rate":8000,"channels":1,"format":"wav","domain":None,"recording_date":None}
    rows=[(0.,12.,"speaker_0"),(10.,25.,"speaker_1")]
    def se(w):
        return {"speaker_id":w,"voice_gender":{"label":None},"accent_region":{"label":None}}
    def turn():
        return {"language":{"label":"en","language_seconds":{"en":4}},"emotion":{"label":"neutral"}}
    pred={"text":"Call 1234567890 on 2025-01-10.","chunks":[{"text":"Call","timestamp":(0.,1.)},{"text":"1234567890","timestamp":(1.,3.)},{"text":"on","timestamp":(3.,4.)},{"text":"2025-01-10.","timestamp":(4.,6.)}]}
    d=build_record(meta,rows,[se("speaker_0"),se("speaker_1")],[turn(),turn()],[pred,pred],{"rating":3,"noise_types":[],"issues":[]})
    assert list(d)==["schema_version","guideline_version","file","language","speakers","audio_quality","segments","qa"]
    assert not validate(d); assert d["segments"][1]["words"][0]["start"]==10.
    assert d["segments"][0]["events"]==[{"type":"overlap","start":10.,"end":12.}]
    assert {x["type"] for x in d["segments"][0]["pii"]}=={"PHONE_OR_ID","DATE"}
    assert d["segments"][1]["pii"][0]["start"]==11.
    assert d["qa"]["score"] is None and d["qa"]["status"]=="pending_review"
    assert word_lang("தமிழ்",{"ta","en"})=="ta"
    assert word_lang("fuel",{"hi","en"}) is None
    assert len(split_rows([(0,57,"speaker_0")]))==3
    assert language_evidence([((0,4,None),{"ta":.99}),((4,8,None),{"ta":.99})],2,2,12)["label"] is None
    d["segments"][0]["pii"][0]["end"]=420
    assert "invalid_pii_timestamp" in validate(d)
    print("SELF-TEST PASSED: schema, speaker IDs, offset words, overlap, PII bounds, language dispute, QA")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio",type=Path,help="One WAV/MP3 or a directory (recursive)")
    p.add_argument("--asr",type=Path,help="Timestamped transcript file or recursive directory; exact recording matching")
    p.add_argument("--verify-diarization",action="store_true",help="Compare source labels to audio diarization without overwriting source")
    p.add_argument("--out-dir",type=Path,default=Path("universal_output"))
    p.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    p.add_argument("--max-seconds",type=int,default=7200)
    p.add_argument("--download-models",action="store_true")
    p.add_argument("--single-voice-model",action="store_true",help="Disable second opinion for lower runtime; not recommended for client QA")
    p.add_argument("--diar-model",type=Path);p.add_argument("--gender-model",type=Path);p.add_argument("--emotion-model",type=Path)
    p.add_argument("--dialect-model",action="append",default=[]);p.add_argument("--region-map",type=Path)
    p.add_argument("--pilot-language-model",type=Path)
    p.add_argument("--text-model",default=NLI);p.add_argument("--ner-model",default=NER)
    p.add_argument("--domain");p.add_argument("--recording-date")
    p.add_argument("--target-speaker",help="Explicit reviewed S1, S2...; single file only")
    p.add_argument("--target-role",choices=["agent","customer"],help="Choose which estimated conversation role is target speech; review estimates")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test: self_test();return
    if not a.audio or not a.audio.exists(): p.error("--audio must be an existing WAV/MP3 or directory")
    if a.asr and not a.asr.exists(): p.error("--asr path not found")
    if a.asr and a.asr.is_file() and a.audio.is_dir(): p.error("An ASR file requires one audio file")
    if not 2<=a.max_seconds<=14400: p.error("--max-seconds must be 2–14400")
    if a.recording_date: datetime.date.fromisoformat(a.recording_date)
    if a.target_role and a.target_speaker: p.error("Choose either --target-role or --target-speaker")
    if a.target_speaker and (a.audio.is_dir() or not re.fullmatch(r"S[1-9][0-9]*",a.target_speaker)): p.error("--target-speaker only for a single file; specify S1 etc.")
    if not a.download_models: os.environ["HF_HUB_OFFLINE"]="1"
    if a.device=="cuda":
        import torch
        if not torch.cuda.is_available(): p.error("CUDA unavailable")
    files=[a.audio] if a.audio.is_file() else sorted(z for z in a.audio.rglob("*") if z.is_file() and z.suffix.lower() in {".wav",".mp3"})
    if not files: p.error("No WAV or MP3 found")
    a.out_dir.mkdir(parents=True,exist_ok=True)
    success=[]; failed=[]
    for i,f in enumerate(files,1):
        rel=Path(f.name) if a.audio.is_file() else f.relative_to(a.audio)
        dest=a.out_dir/rel.parent/(f.name+".annotation")
        if dest.exists():
            # Do not overwrite or assume a previous run matches changed source.
            failed.append({"file":str(rel),"error":"output exists; choose a fresh --out-dir"});continue
        say(f"[{i}/{len(files)}] {rel}")
        try:
            transcript=find_transcript(f,a.asr) if a.asr else None
            result=record_run(f,a,dest,transcript)
            success.append({"file":str(rel),**result});say(json.dumps(result))
        except Exception as e:
            failed.append({"file":str(rel),"error":f"{type(e).__name__}: {e}"})
            say("  Failed: "+str(e))
            clear(a)
    report={"processed":len(success),"failed":failed,"results":success}
    (a.out_dir/"batch_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    say(json.dumps(report,ensure_ascii=False))
    if failed: sys.exit(2)

if __name__=="__main__":
    main()
