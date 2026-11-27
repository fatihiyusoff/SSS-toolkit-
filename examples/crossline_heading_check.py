"""Cross-line registration test for heading: same ground seen by L300 (port) and L150 (starboard)."""
import sys, time; sys.path.insert(0,'/home/claude/sidescan_toolkit')
import numpy as np, sidescan as ss
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
STREAM=sys.argv[1] if len(sys.argv)>1 else 'sub21'
PX=float(sys.argv[2]) if len(sys.argv)>2 else 0.5; MAXR=110.0
LINES={'L300':'/home/claude/data_b4l300/WERRIBEE-S2A1_05-OS-B4-L300.001.jsf','L150':'/home/claude/data_b4l150/WERRIBEE-S2A1_05-OS-B4-L150.001.jsf'}
prep={}
for tag,p in LINES.items():
    pings=list(ss.read_pings(p)); port,stbd=ss.build_waterfalls(pings,stream=STREAM)
    alt=ss.estimate_altitude(port,stbd); port,stbd=ss.slant_to_ground(port,alt),ss.slant_to_ground(stbd,alt)
    port,stbd=ss.equalize_ping_gain(port,31),ss.equalize_ping_gain(stbd,31)
    port,stbd=ss.destripe(port,61),ss.destripe(stbd,61)
    port,stbd=ss.gain_normalize(port,301),ss.gain_normalize(stbd,301)
    prep[tag]=(port,stbd); print(tag,'prepared',flush=True)
def mosaics(variant):
    out={}
    for tag,(port,stbd) in prep.items():
        kw=dict(offset_stbd_m=1.0,zone=10)
        if variant[0]=='comp': tr=ss.build_track(port,heading_source='header',heading_mode='raw',heading_offset_deg=variant[1],**kw)
        elif variant[0]=='fused': tr=ss.build_track(port,heading_source='header',heading_offset_deg=variant[1],**kw)
        elif variant[0]=='auto': tr=ss.build_track(port,heading_source='header',heading_offset_deg='auto',**kw)
        elif variant[0]=='track': tr=ss.build_track(port,heading_source='track',**kw)
        out[tag]=(ss.build_mosaic(port,stbd,tr,pixel_m=PX,max_range_m=MAXR),tr)
    return out
def to_common(m1,m2):
    W=min(m1.west,m2.west); Nn=max(m1.north_edge,m2.north_edge)
    E=max(m1.west+m1.shape[1]*PX,m2.west+m2.shape[1]*PX); S=min(m1.north_edge-m1.shape[0]*PX,m2.north_edge-m2.shape[0]*PX)
    H=int(round((Nn-S)/PX)); Wd=int(round((E-W)/PX))
    outs=[]
    for m in (m1,m2):
        a=np.full((H,Wd),np.nan,np.float32); r=int(round((Nn-m.north_edge)/PX)); c=int(round((m.west-W)/PX))
        a[r:r+m.shape[0],c:c+m.shape[1]]=m.data; outs.append(a)
    return outs
HP=float(sys.argv[3]) if len(sys.argv)>3 else 3.0; LP=float(sys.argv[4]) if len(sys.argv)>4 else 0.5
def register(a,b,tile=int(64/PX),step=int(48/PX),maxshift=int(30/PX),minfrac=0.7):
    # log amplitude, high-pass
    def prep_img(x):
        v=np.isfinite(x); y=np.where(v,np.log(np.maximum(x,1e-6)),0.0)
        w=gaussian_filter(v.astype(float),HP/PX); lp=gaussian_filter(y,HP/PX)/np.maximum(w,1e-3)
        sm=gaussian_filter(np.where(v,y-lp,0.0),LP/PX)
        return np.where(v,sm,0.0),v
    A,va=prep_img(a); B,vb=prep_img(b); res=[]
    H,W=a.shape
    for r in range(0,H-tile,step):
        for c in range(0,W-tile,step):
            m=va[r:r+tile,c:c+tile]&vb[r:r+tile,c:c+tile]
            if m.mean()<minfrac: continue
            ta=A[r:r+tile,c:c+tile]*m; tb=B[r:r+tile,c:c+tile]*m
            ta=ta-ta[m].mean()*m; tb=tb-tb[m].mean()*m
            x=fftconvolve(ta,tb[::-1,::-1],mode='full')
            n=np.sqrt((ta**2).sum()*(tb**2).sum())+1e-9
            cc=x/n; ctr=tile-1
            sub=cc[ctr-maxshift:ctr+maxshift+1,ctr-maxshift:ctr+maxshift+1]
            i,j=np.unravel_index(np.argmax(sub),sub.shape)
            res.append((r,c,(j-maxshift)*PX,(i-maxshift)*PX,sub[i,j]))   # dx east, dy down(south) in metres: shift of b relative to a
    return np.array(res)
if __name__=='__main__':
    variants=[('comp',d) for d in (-8,-4,0,4,8,10,12,14,16,20,24)]+[('auto',0),('track',0),('fused',0.0)]
    for v in variants:
        t0=time.time(); ms=mosaics(v)
        a,b=to_common(ms['L300'][0],ms['L150'][0])
        res=register(a,b)
        if len(res)==0: print(v,'no overlap tiles'); continue
        good=res[res[:,4]>0.15]
        # rotate shift into along/across of the line (course ~238.8)
        th=np.radians(238.8); f=np.array([np.sin(th),np.cos(th)]); s=np.array([np.cos(th),-np.sin(th)])
        dE,dN=good[:,2],-good[:,3]
        al=dE*f[0]+dN*f[1]; cr=dE*s[0]+dN*s[1]
        print(f"{v}: tiles {len(res)}, with ncc>0.15: {len(good)}, median ncc {np.median(res[:,4]):.2f} | along-track shift median {np.median(al):+.1f} m (MAD {1.48*np.median(abs(al-np.median(al))):.1f}), across {np.median(cr):+.1f} m (MAD {1.48*np.median(abs(cr-np.median(cr))):.1f}) | {time.time()-t0:.0f}s",flush=True)
