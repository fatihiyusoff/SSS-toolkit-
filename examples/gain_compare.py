import sys, numpy as np
sys.path.insert(0,'/home/claude/sidescan_toolkit')
from sidescan import viewer as V, read_pings
P='/home/claude/data_b4l300/WERRIBEE-S2A1_05-OS-B4-L300.001.jsf'
pings=list(read_pings(P)); stream=V.choose_stream(pings,'high')
print('stream',stream)
variants={
 'none':dict(gain_method='none'),
 'tvg (Thorp, 20log)':dict(gain_method='tvg'),
 'agc 20 m':dict(gain_method='agc'),
 'egn 301':dict(gain_method='egn'),
 'egn 301 robust':dict(gain_method='egn',egn_robust=True),
 'egn whole line':dict(gain_method='egn',egn=0),
 'tvg+egn robust':dict(gain_method='tvg+egn',egn_robust=True),
}
print(f"{'method':22s} {'range-trend dB':>14s} {'contrast p99-p50':>17s} {'p99-p01 dB':>11s}")
for name,kw in variants.items():
    st=V.Settings(**kw)
    port,stbd=V._prepare_waterfalls(pings,stream,st)
    out=[]
    for wf in (port,stbd):
        d=wf.data; 
        with np.errstate(all='ignore'): L=20*np.log10(np.maximum(d,1e-9))
        L[~np.isfinite(d)]=np.nan
        g=wf.range_m; m=(g>15)&(g<np.nanmax(g)*0.9)
        prof=np.nanmean(L[:,m],axis=0)
        # slow trend across range: std of the profile after removing nothing
        trend=np.nanstd(prof)
        v=L[:,m][np.isfinite(L[:,m])]
        out.append((trend,np.percentile(v,99)-np.percentile(v,50),np.percentile(v,99)-np.percentile(v,1)))
    o=np.mean(out,axis=0)
    print(f"{name:22s} {o[0]:14.2f} {o[1]:17.2f} {o[2]:11.2f}")
