"""Paper123. Slow turns and upward activator crossings are different clocks.
Run from project root. Expects the accompanying variational code beside this file.
The extension is a check of a finite orbit, not a proof of irrational rotation."""
import numpy as np
from pathlib import Path
import runpy
from scipy.interpolate import CubicSpline
integrate=runpy.run_path(str(Path(__file__).with_name('paper123_variational_check.py')))['integrate']

def track(t,y):
    # d12(t) in the maximum norm, sampled on upward x125=0 crossings.
    d=np.max(abs(y[:,2:4]),axis=1)
    for level in (.001,.01,.1,1.):
        idx=np.where((d[1:]>=level)&(d[:-1]<level))[0]
        jj=[]
        tt=[]
        for k in idx:
            j=np.arange(k-3,k+5)
            if min(j)<0 or max(j)>=len(t): continue
            root=CubicSpline(j-k,np.log(d[j]/level)).roots(extrapolate=False)
            q=root[(root>=0)&(root<=1)]
            if q.size==1:
                jj.append(k+q[0])
                tt.append(CubicSpline(j-k,t[j])(q[0]))
        if len(jj)<2: continue
        print('level',level,'n',len(jj),'period in fast returns (min,median,max)',np.percentile(np.diff(jj),[0,50,100]),'time',np.percentile(np.diff(tt),[0,50,100]))
        if len(jj)>44:
            print(' 44 turns, excess returns over nearest integer', (jj[44]-jj[0])-round(jj[44]-jj[0]),'excess vs 827*44',jj[44]-jj[0]-827*44)
    for cycles in (1,2,3,44):
        lag=cycles*827-(1 if cycles==44 else 0)
        if len(t)<lag+5:continue
        vel=(y[2:-lag]-y[:-2-lag])/2
        delta=y[lag+1:-1]-y[1:-1-lag]
        shift=np.sum(vel*delta,axis=1)/np.sum(vel**2,axis=1)
        print('lag',lag,'n',len(shift),'signed shift quartiles',np.percentile(shift,[25,50,75]),'positive share',np.mean(shift>0),'median time',np.median(t[lag:]-t[:-lag]))
    print(flush=True)

if __name__=='__main__':
    rec=np.load('analysis/paper123_run88_po/offset_sections.npz')
    print('Stored DOP853, starting at index 1332')
    track(rec['t'][1332:],rec['y'][1332:])
    for step in (400,800):
        print('RK4 h',1./step,'starting from stored index 1332, T = 1,000,000',flush=True)
        logs,data,mind=integrate(rec['y'][1332],np.array([125,12,127,5,131])/400.,.2,-4.5,True,step,1000000)
        print('time-averaged internal rates followed by collective single vector',logs.mean(axis=0),'min distances at integration steps',mind)
        track(data[:,0],data[:,1:])
