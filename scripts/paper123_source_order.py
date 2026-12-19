# Order of source clusters for Fig. 9 (paper123, Sec. VI A, supplementary Sec. S5 A), 2026-12-19.
# Post hoc check written during the review of 2026-12-19 and rerun by the author with identical output.
"""Post hoc order test for Fig. 9. Run from project or staged switching directory with
python3 -B /path/to/source_order.py. Uses only released traces and scripts for the
two new order tests. Optional reference comparisons use the archived event list
and rn_*.npz files when present. Writes only to a disposable temporary directory.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path('scripts').resolve()))
import ejections_n50 as ej
from switching_renoise import labels
import n50_web_analysis as web

def groups(row,T,event):
    assert np.isfinite(row).all()
    left=set(range(len(row)))
    big=[]
    while left:
        i=left.pop()
        c={j for j in left if abs((row[j]-row[i]+T/2)%T-T/2)<1e-3}
        left-=c
        if len(c)+1>=10: big.append(c|{i})
    assert len(big)==3
    pa=next(c for c in big if event['element'] in c)
    assert len(pa)==event['parent_size']
    phi=lambda g: np.median(row[list(g)])
    return sorted(big,key=lambda g:(phi(g)-phi(pa))%T)

def run():
    npairs=nall=nsame=nstate=0
    with TemporaryDirectory() as tmp:
        orig=ej.OUT
        ej.OUT=Path(tmp)
        olddir=web.D
        for i in [379,386,393,394,397]:
            tag=f'{i:04d}'
            sys.argv=['ejections_n50.py','--index',str(i)]
            ej.main()
            name=f'ejections_{tag}.json'
            ev=json.loads((ej.OUT/name).read_text())['departures']
            nall+=len(ev)
            if (orig/name).exists():
                print(' saved departure rows reproduced:',json.loads((orig/name).read_text())['departures']==ev)
            f=ej.IT/f'trace_{tag}.npz'
            z=np.load(f)['z']
            assert len(z)==20000 and z.shape[1]==100
            lab=np.stack([labels(r,50,1e-4)[1] for r in z[9::10]])
            saved=olddir/f'rn_{tag}.npz'
            web.D=olddir
            if saved.exists():
                a=np.load(saved)['labels']
                mismatch=np.any((a[:,:,None]==a[:,None,:])!=(lab[:,:,None]==lab[:,None,:]),axis=(1,2))
                print(' rn vs trace: changed partitions, first time:',mismatch.sum(),10*(np.argmax(mismatch)+1) if mismatch.any() else None)
                print(' historical mixed input:',web.firing_order(i)['next_donor'])
            web.D=Path(tmp)
            np.savez_compressed(web.D/saved.name,labels=lab)
            order=web.firing_order(i)['next_donor']
            print(' state-based test, both inputs from trace:',order)
            if i==397: continue  # eps K = -1.2 is outside the comparison in Fig. 9
            nstate+=sum(order.values())
            F,T=ej.firing_matrix(z)
            G=[groups(F[e['cycle']],T,e) for e in ev]
            assert all(b['cycle']>a['cycle'] for a,b in zip(ev,ev[1:]))
            overlaps=np.array([[len(g&b[0]) for g in a] for a,b in zip(G,G[1:])])
            k=overlaps.argmax(axis=1)
            margin=np.sort(overlaps,axis=1)
            assert (margin[:,-1]>margin[:,-2]).all()
            npairs+=len(k)
            nsame+=int((k==1).sum())
            print(' cycle-based test (+1 = next), minimum winning overlap and largest runner-up:',dict(Counter(k.tolist())),int(margin[:,-1].min()),int(margin[:,-2].max()))
        print('all five runs, number of departures',nall)
        print('first four runs, state-based source changes',nstate)
        print('first four runs, cycle-based successive pairs and +1:',npairs, nsame)
if __name__=='__main__': run()
