"""Quick mode. Verify exported estimators and saved test metrics without training or network."""
import argparse, csv, json, math, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def read(file):
    return json.loads((ROOT / file).read_text())
def csv_rows(file):
    with (ROOT / file).open(newline='') as f:
        return list(csv.DictReader(f))
def predict(x, m):
    """Reproduce the standardized LR, forest, sigmoid and isolation decision."""
    z = m['bias'] + sum((v-u)*w/s for v,u,w,s in zip(x,m['mean'],m['coef'],m['scale']))
    row = struct.unpack('29f', struct.pack('29f',*x))
    def walk(tree, depth):
        n, steps = tree[0], 0
        while len(n)>1:
            j,th,left,right = n
            n = tree[left if row[j]<=th else right]
            steps += 1
        return n[0]+(steps if depth else 0)
    rf = sum(walk(t,False) for t in m['rf'])/len(m['rf'])
    iso = -(2**(-sum(walk(t,True) for t in m['iso'])/(len(m['iso'])*m['norm'])))
    a,b=m['sigmoid']
    return 1/(1+math.exp(-z)), rf, 1/(1+math.exp(a*z+b)), iso<m['threshold'][2]
def check():
    m=read('models/estimators.json')
    records=read('results/audit.json')
    for x,*expected in records:
        assert all(abs(a-b)<1e-10 for a,b in zip(predict(x,m),expected))
    print(f'{len(records)} reference predictions reproduced')
    for row in csv_rows('results/baselines.csv'):
        tn,fp,fn,tp=(int(row[k]) for k in ('TN','FP','FN','TP'))
        assert tn+fp+fn+tp==56962 and tp+fn==75
        f=2*tp/(2*tp+fp+fn)
        assert abs(f-float(row['F1']))<1e-9
        print(f"{row['model']}  precision {tp/(tp+fp):.3f}  recall {tp/75:.3f}  F1 {f:.3f}")
    for r in csv_rows('results/review_scenarios.csv'):
        assert int(r['best_k'])==int(r['caught'])+int(r['false_alarms'])<=int(r['capacity'])
        assert abs(7729.26-float(r['missed_amount'])-int(r['best_k'])*float(r['cost'])-float(r['observed_net']))<0.005
    timeline=csv_rows('results/timeline.csv')
    assert sum(int(r['rows']) for r in timeline)==56962
    assert [sum(int(r[k]) for r in timeline) for k in ['static_tp','adaptive_tp','static_fp','adaptive_fp']]==[54,54,26,22]
    assert len(csv_rows('results/disagreements.csv'))==418
    r=next(row for row in csv_rows('results/robustness.csv') if row['scenario']=='Directed')
    assert int(float(r['lost']))==5 and int(float(r['still_lost']))==4
    print('Review economics, replay and stress summaries passed')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true',help='Run the offline checks (default).')
    parser.parse_args()
    check()
    diagnostics=read('results/diagnostics.json')
    assert len(diagnostics)==24
    for v in diagnostics:
        assert 0<=v['accuracy']<=1 and v['log_loss']>=0
        if v['split']=='Test' and v['trees'] in (0,50):
            row=csv_rows('results/baselines.csv')[int(v['trees']==50)]
            assert abs(v['f1']-float(row['F1']))<1e-10
            assert abs(v['accuracy']-(int(row['TN'])+int(row['TP']))/56962)<1e-10
    print("Model diagnostics agree with the held-out confusion matrices")
