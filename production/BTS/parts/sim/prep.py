"""shot f147: the film's own solver (AE/early/life_third5.py) run again on finer times, checked against the film's cache, plus dust and wind from AE/life.  -> data.npz (read only outside this folder)"""
import sys,io,contextlib,math,numpy as np
sys.dont_write_bytecode=True;R='E:/GreenScreen_3D/';E_=R+'AE/early/';B=147
src=open(E_+'life_third5.py',encoding='utf8').read();src=src[src.index('import re'):src.index('O=dict(np.load')]
T5=np.load(E_+'life_T5.npz')
def run(drag=True,grav=True,times='np.arange(146.5,157.001,1/24.)'):
    s=src.replace('times=np.arange(-1,360.01,.5)','times='+times).replace('for b in sorted(ok+ex):','for b in [%d]:'%B);assert s.count('[%d]'%B)==1
    if not grav:n=s.count('-Q[180]@np.array([0,.0065*SC,0])*a*a');assert n==1;s=s.replace('-Q[180]@np.array([0,.0065*SC,0])*a*a','')
    if not drag:n=s.count('sp*(1-math.exp(-dg*max(a,0)))/dg');assert n==1;s=s.replace('sp*(1-math.exp(-dg*max(a,0)))/dg','sp*max(a,0)')
    g={'__name__':'x'}
    with contextlib.redirect_stdout(io.StringIO()):exec(s,g)
    return g['times'],g['H']+g['S_']+g['SHD'],len(g['H']),len(g['S_']),g
def pack(A):return np.array([h[1] for h in A]),np.array([h[2] for h in A])
# check: same solver at the film's half frames against the film's cache
t,A,nh,ns,g=run(times='np.arange(147,157.01,.5)');M,Z=pack(A);ks=np.where(T5['hb']==B)[0];j=((t+1)*2).round().astype(int);MM,ZZ=T5['hM'][ks][:,j],T5['hZ'][ks][:,j]
print('particles',len(A),'main',nh,'small',ns,'chips',len(A)-nh-ns,'cache',len(ks),'max position difference',float(np.abs(np.where(Z[...,None]>0,M[:,:,:3,3]-MM[:,:,:3,3],0)).max()),'size',float(np.abs(Z-ZZ).max()))
t,A,nh,ns,g=run();M,Z=pack(A);O=dict(t=t,M=M,Z=Z,nh=nh,ns=ns,col=np.array([h[3] for h in A]))
for k,(d,gr) in dict(v=(False,False),vd=(True,False)).items():_,a,*_=run(d,gr);O['M_'+k],O['Z_'+k]=pack(a)
# parameters of the chips, for the record
gg=np.random.default_rng(5000+B);O['cam'],O['F']=T5['cam'][130:200],T5['camF'][130:200]
b3=np.load(E_+'barrel3d.npz');O['mz']=np.array([g['ray'](i,*g['xy'][i],5.) for i in range(130,170)]);O['ax']=np.array([g['Q'][i]@g['D'][i] for i in range(130,170)]);O['mxy']=b3['xy'][130:170]
# dust and wind of the film
sys.path.insert(0,R+'AE/life');sys.argv=['x'];import world;w=world.World('T');q=np.load(R+'AE/life/cache/air_T.npz');K=q['kd'];sel=(q['seed']*3.77)%1;keep=np.select([K==0,K==1,K==2,K==3,K==4],[.37,.26,.13,.21,.45],0.);use=np.where((sel<keep)&(K<5))[0]      # the same choice the film's dust layer makes (air3.Dust)
ts=q['ts'];n=np.where((ts>=138)&(ts<=162))[0];O['dt']=ts[n];O['dp']=q['p'][n][:,use];O['df']=q['fade'][n][:,use];O['dk']=K[use];O['ds']=q['size'][use]
m=O['mz'][B-130];print('muzzle',m.round(3),'axis',O['ax'][B-130].round(3));gx=np.arange(-2.3,1.31,.2);gz=np.arange(-6.2,-2.79,.2);X,Zg=np.meshgrid(gx,gz);P=np.stack([X,np.full_like(X,m[1]),Zg],-1).reshape(-1,3);wt=np.arange(144,158.01,.25)
O['wp']=P;O['wt']=wt;O['wv']=np.array([w.wind(P,a) for a in wt]);O['wv0']=np.array([w.wind(P,a,shots=False) for a in wt])
s=np.linalg.norm(O['wv'],axis=-1);print('wind speed units/frame: breeze median',np.median(np.linalg.norm(O['wv0'],axis=-1)).round(4),'mean breeze',O['wv0'].mean((0,1)).round(4),'max by time',[(float(a),round(float(x.max()),3)) for a,x in zip(wt[12:28:2],s[12:28:2])])
i0,i1=[int(np.argmin(abs(O['dt']-a))) for a in(147,153)];near=np.linalg.norm(O['dp'][i0]-m,axis=1)<1.6;d=np.linalg.norm(O['dp'][i1]-O['dp'][i0],axis=1);print('dust used',len(use),'within 1.6 of the muzzle',near.sum(),'moved in 6 frames, median near',np.median(d[near]).round(3),'far',np.median(d[~near]).round(3),'front of actor',int((w.project(147,O['dp'][i0])[2]<5).sum()))
print('shots',[(int(x[0]),round(float(x[7]),2)) for x in w.shots if 138<=x[0]<=158])
np.savez('data.npz',**O);print({k:np.shape(v) for k,v in O.items()})
