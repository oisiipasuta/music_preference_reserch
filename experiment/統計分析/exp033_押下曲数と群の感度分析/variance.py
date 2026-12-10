"""押下前最大4秒と各固定4秒窓のフレーム特徴量の平均・母分散。"""
from pathlib import Path
import numpy as np
import pandas as pd
import librosa

out = Path('outputs/exp033/run_20261129')
out.mkdir(parents=True, exist_ok=True)
press_times = pd.read_csv(out/'press_times.csv')
windows, selected = [], []
chroma_names = ['C','C_sharp','D','D_sharp','E','F','F_sharp','G','G_sharp','A','A_sharp','B']
names = ['rms','spectral_centroids','spectral_bandwidth','spectral_rolloff','zcr']+[f'mfcc_{i}' for i in range(1,21)]+['chroma_mean_'+n for n in chroma_names]
columns = [f'{x}__mean' for x in names]+[f'{x}__var' for x in names]
for path in sorted(Path('music_wav/common').glob('*.wav')):
    y,sr=librosa.load(path,sr=22050,duration=32,mono=True)
    nfft,hop=2048,512
    spec=np.abs(librosa.stft(y,n_fft=nfft,hop_length=hop,center=True))
    power=spec**2
    rms=librosa.feature.rms(S=spec,frame_length=nfft)[0]
    cent=librosa.feature.spectral_centroid(S=spec,sr=sr)[0]
    band=librosa.feature.spectral_bandwidth(S=spec,sr=sr)[0]
    roll=librosa.feature.spectral_rolloff(S=spec,sr=sr)[0]
    zcr=librosa.feature.zero_crossing_rate(y,frame_length=nfft,hop_length=hop,center=True)[0]
    mel=librosa.feature.melspectrogram(S=power,sr=sr,n_fft=nfft,n_mels=128)
    mfcc=librosa.feature.mfcc(S=librosa.power_to_db(mel,top_db=None),n_mfcc=20)
    chroma=librosa.feature.chroma_stft(S=power,sr=sr,n_fft=nfft,tuning=0)
    a=np.vstack([rms,cent,band,roll,zcr,mfcc,chroma])
    times=librosa.frames_to_time(np.arange(a.shape[1]),sr=sr,hop_length=hop)
    half=nfft/(2*sr)
    def stats(start,end):
        # 中心付きフレーム全体が区間に入ることを要求する。
        mask=(times-half>=start-1e-10)&(times+half<=end+1e-10)
        if mask.sum()<2:
            return None
        return [*np.mean(a[:,mask],axis=1),*np.var(a[:,mask],axis=1)]
    for t in np.arange(281)/10:
        vals=stats(t,t+4)
        assert vals is not None
        windows.append([path.stem,t,*vals])
    for end in press_times.loc[press_times.filename==path.stem,'end_sec']:
        vals=stats(max(0,end-4),end)
        if vals is not None:
            selected.append([path.stem,end,*vals])
    print('processed',path.stem,flush=True)
pd.DataFrame(windows,columns=['filename','window_start_sec']+columns).to_csv(out/'window_statistics.csv',index=False)
pd.DataFrame(selected,columns=['filename','end_sec']+columns).to_csv(out/'selected_statistics.csv',index=False)
