"""実験33のフレーム特徴量を記録された選択区間と曲内の最大4秒基準窓で計算。"""
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
out=Path('outputs/exp037/run_20261129')
d=pd.read_csv(out/'trials.csv')
paths=list(Path('music_wav').rglob('*.wav'))
lookup={p.stem:p for p in paths}
assert len(lookup)==len(paths) and set(d.song)<=set(lookup)
names=['rms','spectral_centroids','spectral_bandwidth','spectral_rolloff','zcr']+[f'mfcc_{i}' for i in range(1,21)]+['chroma_mean_'+n for n in ['C','C_sharp','D','D_sharp','E','F','F_sharp','G','G_sharp','A','A_sharp','B']]
cols=[f'{n}__mean' for n in names]+[f'{n}__var' for n in names]
res=[]
for song in sorted(d.song.unique()):
 y,sr=librosa.load(lookup[song],sr=22050,duration=32,mono=True); nfft,hop=2048,512
 spec=np.abs(librosa.stft(y,n_fft=nfft,hop_length=hop,center=True));power=spec**2
 a=np.vstack([librosa.feature.rms(S=spec,frame_length=nfft),librosa.feature.spectral_centroid(S=spec,sr=sr),librosa.feature.spectral_bandwidth(S=spec,sr=sr),librosa.feature.spectral_rolloff(S=spec,sr=sr),librosa.feature.zero_crossing_rate(y,frame_length=nfft,hop_length=hop,center=True),librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=power,sr=sr,n_fft=nfft,n_mels=128),top_db=None),n_mfcc=20),librosa.feature.chroma_stft(S=power,sr=sr,n_fft=nfft,tuning=0)])
 times=librosa.frames_to_time(np.arange(a.shape[1]),sr=sr,hop_length=hop);half=nfft/(2*sr)
 def stats(start,end):
  mask=(times-half>=start-1e-10)&(times+half<=end+1e-10)
  if mask.sum()<2:
   return None
  return np.r_[a[:,mask].mean(axis=1),a[:,mask].var(axis=1)]
 base_values=[stats(max(0,t/10-4),t/10) for t in range(1,321)]
 base=np.array([v for v in base_values if v is not None])
 assert len(base)==319 and base_values[0] is None and all(v is not None for v in base_values[1:])
 mu=base.mean(axis=0);sd=base.std(axis=0,ddof=1);assert np.isfinite(sd).all() and (sd>0).all()
 sub=d[d.song==song]
 for row in sub.itertuples(index=False):
  selected=stats(row.selected_segment_start_sec,row.selected_segment_end_sec)
  assert selected is not None
  z=(selected-mu)/sd
  res.append([row.participant_id,row.song,row.song_type,*z])
 print('処理曲数',len(set(r[1] for r in res)),flush=True)
f=pd.DataFrame(res,columns=['participant_id','song','song_type']+cols);assert len(f)==len(d) and np.isfinite(f[cols].to_numpy()).all()
f.to_csv(out/'features.csv',index=False);(out/'features.csv').chmod(0o600)
