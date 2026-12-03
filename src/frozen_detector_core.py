"""Deterministic offline anomaly-selection experiment core."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.metrics import average_precision_score
from scipy.stats import skew, kurtosis

OPERATOR_CARDS = {
 'robust_global':'Maximum absolute global robust standardized channel deviation.',
 'rolling_z':'Maximum absolute centered rolling z-score, window 31, local mean and standard deviation.',
 'rolling_mad':'Maximum absolute centered rolling median deviation divided by 1.4826 MAD, window 31.',
 'knn_distance':'Mean Euclidean distance to the 20 nearest other observations in standardized channel space.',
 'lof':'Local Outlier Factor, 20 neighbors, Euclidean distance; negative training outlier factor.',
 'isolation_forest':'Isolation Forest, 100 trees, max_samples=min(256,n), seed 20261103; negative score_samples.',
 'pca_reconstruction':'Mean squared reconstruction residual from PCA with min(10,d-1,n-1) components; one channel uses rank zero.'
}
LABEL_NAMES={'is_anomaly','anomaly','label','labels','anomaly_label','is_anomalous','attack','class','target'}
TIME_NAMES={'timestamp','time','date','datetime','date_time','time_stamp','unix_time','unix_timestamp'}

def parse_choice(text):
    if not isinstance(text,str) or text.strip() not in OPERATOR_CARDS:
        raise ValueError('Expected exactly one legal operator ID with optional surrounding whitespace')
    return text.strip()

def _binary(a):
    a=np.asarray(a)
    if a.ndim!=1 or not np.isin(a,[0,1]).all(): raise ValueError('Labels/predictions must be finite binary vectors')
    return a.astype(bool)

def _ranges(a):
    e=np.diff(np.r_[False,a,False].astype(int))
    return list(zip(np.flatnonzero(e==1),np.flatnonzero(e==-1)))

def range_metrics(pred,y):
    """Tatbul-style flat positional bias, alpha=0, gamma(k)=1/k; equal range weights.

    Each target range receives overlap fraction divided by the number of overlapping
    opposite ranges. Precision reverses predicted and true ranges. Empty side=0.
    """
    pred,y=_binary(pred),_binary(y)
    if pred.shape!=y.shape: raise ValueError('Shape mismatch')
    pr,tr=_ranges(pred),_ranges(y)
    def directed(aa,bb):
        if not aa:return 0.
        terms=[]
        for lo,hi in aa:
            overlap=[max(0,min(hi,b)-max(lo,a)) for a,b in bb]
            k=sum(v>0 for v in overlap)
            terms.append(sum(overlap)/(hi-lo)/k if k else 0.)
        return float(np.mean(terms))
    p,r=directed(pr,tr),directed(tr,pr)
    return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.}

def average_precision(y,s):
    y=_binary(y);s=np.asarray(s,float)
    if s.shape!=y.shape or not np.isfinite(s).all():raise ValueError('Invalid scores')
    return float(average_precision_score(y,s)) if y.any() else None

def top_fraction_prediction(scores,fraction=.05):
    scores=np.asarray(scores,float)
    if scores.ndim!=1 or not np.isfinite(scores).all() or not 0<fraction<=1: raise ValueError('Invalid scores/fraction')
    pred=np.zeros(len(scores),dtype=np.uint8)
    if len(scores):pred[np.argsort(-scores,kind='stable')[:int(np.ceil(fraction*len(scores)))]]=1
    return pred

def standardize(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<3 or x.shape[1]<1 or not np.isfinite(x).all():raise ValueError('Expected >=3 finite rows and >=1 channel')
    med=np.median(x,axis=0);scale=1.4826*np.median(np.abs(x-med),axis=0)
    # Zero MAD falls back to IQR, standard deviation, then one for constant channels.
    iqr=(np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0))/1.349
    scale=np.where(scale>1e-12,scale,iqr)
    scale=np.where(scale>1e-12,scale,np.std(x,axis=0))
    scale=np.where(scale>1e-12,scale,1.)
    z=(x-med)/scale
    if not np.isfinite(z).all():raise ValueError('Standardization overflow')
    return z

def score_operators(x):
    z=standardize(x);n,d=z.shape;window=min(31,n if n%2 else n-1);half=window//2
    frame=pd.DataFrame(z);rolling=frame.rolling(window,center=True,min_periods=2)
    local_std=rolling.std(ddof=0).to_numpy()
    local_std=np.where(local_std>1e-8,local_std,1e-8)
    scores={'robust_global':np.max(np.abs(z),axis=1),
            'rolling_z':np.max(np.abs(z-rolling.mean().to_numpy())/local_std,axis=1)}
    mad_scores=np.empty_like(z)
    for j in range(d):
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(z[:,j],half,mode='reflect'),window)
        med=np.median(windows,axis=1);mad=1.4826*np.median(np.abs(windows-med[:,None]),axis=1)
        mad_scores[:,j]=np.abs(z[:,j]-med)/np.maximum(mad,1e-8)
    scores['rolling_mad']=np.max(mad_scores,axis=1)
    k=min(20,n-1)
    nn=NearestNeighbors(n_neighbors=k+1,n_jobs=1).fit(z)
    scores['knn_distance']=nn.kneighbors(z,return_distance=True)[0][:,1:].mean(axis=1)
    lof=LocalOutlierFactor(n_neighbors=k,n_jobs=1).fit(z)
    scores['lof']=-lof.negative_outlier_factor_
    forest=IsolationForest(n_estimators=100,max_samples=min(256,n),random_state=20261103,n_jobs=1).fit(z)
    scores['isolation_forest']=-forest.score_samples(z)
    pca=PCA(n_components=min(10,d-1,n-1),svd_solver='full')
    reconstructed=pca.inverse_transform(pca.fit_transform(z))
    scores['pca_reconstruction']=np.mean((z-reconstructed)**2,axis=1)
    for name,s in scores.items():
        if s.shape!=(n,) or not np.isfinite(s).all():raise ValueError(f'Nonfinite/invalid detector output: {name}')
    return scores

def representations(x):
    z=standardize(x);n,d=z.shape
    active=np.std(z,axis=0)>1e-12
    a=z[:,active]
    l0={'n_rows':n,'n_channels':d,'constant_channel_fraction':float(1-active.mean()),
        'standardization':'per-channel median and 1.4826 MAD; zero-MAD fallback IQR/1.349, std, one; no clipping',
        'absolute_quantiles':np.quantile(np.abs(z),[.5,.9,.95,.99]).round(6).tolist(),
        'mean_channel_skewness':float(np.mean(skew(a,axis=0,bias=False))) if a.size else 0.,
        'mean_channel_excess_kurtosis':float(np.mean(kurtosis(a,axis=0,bias=False))) if a.size else 0.}
    def ac(lag):
        aa=a[:-lag];bb=a[lag:]
        if len(aa)<2 or not aa.size:return 0.
        aa=aa-aa.mean(0);bb=bb-bb.mean(0);den=np.sqrt((aa*aa).sum(0)*(bb*bb).sum(0))
        return float(np.mean(np.divide((aa*bb).sum(0),den,out=np.zeros_like(den),where=den>1e-12)))
    l1={**l0,'lag_autocorrelation':{str(k):ac(k) for k in [1,5,10] if k<n-1},
        'first_difference_absolute_quantiles':np.quantile(np.abs(np.diff(z,axis=0)),[.5,.9,.99]).round(6).tolist(),
        'first_last_quarter_mean_shift':float(np.mean(np.abs(z[-max(1,n//4):].mean(0)-z[:max(1,n//4)].mean(0)))),
        'max_channel_absolute_quantiles':np.quantile(np.max(np.abs(z),axis=1),[.5,.9,.99]).round(6).tolist()}
    idx=np.linspace(0,n-1,min(n,100),dtype=int)
    samples=z[idx]
    encoding='all_standardized_channels'
    if d>8:
        samples=np.column_stack([samples.mean(1),samples.max(1),np.linalg.norm(samples,axis=1)])
        encoding='channel_mean_max_l2'
    l2={**l1,'sample_encoding':encoding,'sample_channel_compression_threshold':8,
        'sample_row_indices':idx.tolist(),'sample_rows':samples.round(5).tolist()}
    return {'L0':l0,'L1':l1,'L2':l2}

def load_series(path,max_rows=5000):
    # Chunked tail avoids holding the entire source CSV in memory. Labels of the
    # entire source are validated, but never participate in window/channel selection.
    tail=None;total=0;label_col=None;timestamp_cols=[];previous={};monotonic=True
    for chunk in pd.read_csv(path,chunksize=50000):
        names={c:re.sub(r'[\s-]+','_',str(c).strip().lower()) for c in chunk.columns}
        labels=[c for c,n in names.items() if n in LABEL_NAMES]
        if len(labels)!=1:raise ValueError(f'Expected exactly one label column, found {labels}')
        label_col=labels[0];labels_numeric=pd.to_numeric(chunk[label_col],errors='raise').to_numpy()
        _binary(labels_numeric)
        timestamp_cols=[c for c,n in names.items() if n in TIME_NAMES]
        for c in timestamp_cols:
            raw=chunk[c]
            values=pd.to_numeric(raw,errors='coerce')
            if values.isna().any():values=pd.to_datetime(raw,errors='coerce')
            valid=not values.isna().any() and values.is_monotonic_increasing
            if len(values) and c in previous:valid=valid and values.iloc[0]>=previous[c]
            if len(values):previous[c]=values.iloc[-1]
            monotonic=bool(monotonic and valid)
        total+=len(chunk)
        tail=pd.concat([tail,chunk],ignore_index=True).tail(max_rows) if tail is not None else chunk.tail(max_rows)
    if tail is None:raise ValueError('Empty CSV')
    channels=[c for c in tail.columns if c not in timestamp_cols and c!=label_col]
    converted=tail[channels].apply(pd.to_numeric,errors='coerce')
    # Non-numeric channels fail rather than disappearing silently.
    nonnumeric=[c for c in channels if converted[c].isna().all() and tail[c].notna().any()]
    if nonnumeric:raise ValueError(f'Non-numeric sensor columns: {nonnumeric}')
    converted=converted.replace([np.inf,-np.inf],np.nan)
    missing=int(converted.isna().sum().sum())
    all_missing=converted.columns[converted.isna().all()].tolist()
    if all_missing:raise ValueError(f'All-missing sensor channels: {all_missing}')
    converted=converted.fillna(converted.median())
    x=converted.to_numpy(float);standardize(x)
    y=tail[label_col].to_numpy(dtype=np.uint8)
    meta={'source_rows':total,'window_start':max(0,total-max_rows),'window_rows':len(x),
          'sensor_columns':channels,'label_column':label_col,'excluded_timestamp_columns':timestamp_cols,
          'timestamp_monotonic':monotonic if timestamp_cols else None,
          'imputed_nonfinite_cells':missing,'imputation':'window channel median'}
    return x,y,meta
