# Order of source clusters for Fig. 9 (paper123, Sec. VI A, supplementary Sec. S5 A), 2026-12-19.
# Post hoc check written during the review of 2026-12-19 and rerun by the author with identical output.
"""Inspect the switch where the order differs with instantaneous labels. From the project or switching archive root."""
import numpy as np,sys,json
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
from switching_renoise import labels
import n50_web_analysis as web
from ejections_n50 import firing_matrix
z=np.load('analysis/itinerancy_n50/trace_0379.npz')['z']
lab=np.stack([labels(r,50,1e-4)[1] for r in z[9::10]])
sws=web.persistent(web.residences(lab))
def order(s):
 t=int(s['t_prev_end'])
 times={}
 for k,mem in s['members_before'].items():
    if len(mem)<5: continue
    x=z[max(t-60,1)-1:t, mem].mean(1)
    up=np.flatnonzero((x[:-1]<0)&(x[1:]>=0))
    if len(up):
        j=up[-1]
        times[k]=max(t-60,1)+j+x[j]/(x[j]-x[j+1])
 return sorted(times,key=times.get),{k:round(float(v),4) for k,v in times.items()}
old=None
print('switch, end and start, changes (element, from, to), preceding firing order, last upward crossings, previous donor, current donor, relative position')
for j,s in enumerate(sws):
 o,ts=order(s)
 don=[a for _,a,b in s['moves'] if a!='free']
 d=None
 if len(s['moves'])<10 and don and old is not None and don[0]!=old:
    d=(o.index(don[0])-o.index(old))%3
 print(j,s['t_prev_end'],s['t'],s['moves'] if len(s['moves'])<10 else 'excluded: '+str(len(s['moves']))+' moves',o,ts,old,don[:1],d)
 if len(s['moves'])<10 and don:old=don[0]
F,T=firing_matrix(z)
x=z[:,0]
kk=np.where((x[:-1]<0)&(x[1:]>=0))[0]
t=1+kk-x[kk]/(x[kk+1]-x[kk])
ev=json.load(open('analysis/heteroclinic_n50/ejections_0379.json'))['departures']
print('cycle number, element index, parent size, approx last firing time before departure, cycles to join')
for r in ev:print(r['cycle'],r['element'],r['parent_size'], round(t[r['cycle']]+F[r['cycle'],r['element']],2),r['cycles_to_join'])
