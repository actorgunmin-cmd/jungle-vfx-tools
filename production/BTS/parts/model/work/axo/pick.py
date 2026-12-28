"""pick.py name : marks -> movie frame number of the last capture before each state ends"""
import json,sys,bisect
def marks(n):
    b=f'E:/GreenScreen_3D/BTS/parts/model/work/axo/rec/log/{n}';d=json.load(open(b+'.marks.json'));s=json.load(open(b+'.shots.json'));T=[x[1] for x in s];R={}
    for lab,i,a,e in d['marks']:
        k=bisect.bisect_right(T,e-.004)-1
        R.setdefault(lab,[]).append((k,T[k]>a))
    return R,d['info']
if __name__=='__main__':
    R,i=marks(sys.argv[1]);print({k:(v[0],v[-1],sum(not x[1] for x in v)) for k,v in R.items()},i)
