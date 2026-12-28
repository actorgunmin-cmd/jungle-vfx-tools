"""assemble_T4.py 와 같고 깊이 다루는 법만 고친 판. 원문을 읽어 정해진 줄만 바꾼다 (움직임·색·선명하게 하기는 그대로).
예전: 섞는 표본들의 색을 먼저 합치고 '가장 가까운 깊이' 하나로 그늘·안개를 입혔다. 표본 프레임(4의 배수)은 3장, 중간 프레임은 2장을 섞으므로
      가까운 깊이가 번지는 넓이가 4장마다 달라져 야자 둘레가 깜빡였다. 두 표본 모두에서 가려져 있던 틈은 깊이가 900 m 로 남아 파란 점이 됐다.
지금: 표본마다 제 깊이로 그늘·안개·가림을 계산한 뒤 결과를 같은 무게로 섞는다. 틈은 색·덮임·깊이를 함께 메운다. 공기층과 z 출력에는 exp(-z/ZS) 로 섞은 깊이를 쓴다."""
import os,inspect,textwrap,torch
import assemble_T4 as B
from assemble_T4 import Splat4,TF
ZS=15.;HM=int(os.environ.get('HM','0'))          # 뒤쪽 고정 판에 가려지는지의 판정 깊이: 0 표본마다, 1 표본들 중 가까운 쪽, 2 섞은 깊이
def swap(s,a,b):assert s.count(a)==1,(s.count(a),a);return s.replace(a,b)
def patch(o,zc,ok):
    """틈 메우기: o 4xHxW, zc 1xHxW, ok 1x1xHxW. 가까운 화소부터"""
    x=torch.cat([o,torch.exp(-zc/ZS)])[None];y=x*ok;done=ok.clone();r=x.clone()
    for R in(1,2,4,7,12):w=TF.avg_pool2d(ok,2*R+1,1,R);q=TF.avg_pool2d(y,2*R+1,1,R)/w.clamp(min=1e-6);m=(done<.5)&(w>.12);r=torch.where(m,q,r);done=torch.where(m,torch.ones_like(done),done)
    return r[0,:4],torch.where(done[0]>.5,-ZS*torch.log(r[0,4:].clamp(1e-20,1.)),zc)
def finish(s,LS,num,h,w,g,x0,y0,x1,y1):
    n5=num[5].view(1,h,w);W=n5.clamp(min=1e-6);zf=s.zf[y0:y1,x0:x1];us=float(os.environ.get('USM','1.1'));dn_=lambda x:TF.avg_pool2d(x[None],2,ceil_mode=True);G=torch.stack([(g[...,0]-x0)/w*2-1,(g[...,1]-y0)/h*2-1],-1)[None]
    P=[];del num
    while LS:o,c,z,wt=LS.pop(0);q=c.view(1,h,w)/W;P.append((o.view(4,h,w)*q,z.view(1,h,w),q,wt,None));del o,c,z,q
    tot=sum(q[0] for q in P);ze=sum(torch.exp(-q[1]/ZS)*q[2] for q in P);zm=torch.where(n5>1e-6,-ZS*torch.log(ze.clamp(1e-20,1.)),torch.full_like(ze,900.));ok=(n5>=1e-6).float()[None]
    if bool((ok<.5).any()):
        o,zm=patch(tot,zm,ok);hl=1-ok[0];P.append((o*hl,zm,hl,1.,o[3:4]>.6 if os.environ.get('HZ')=='1' else None));del o,hl          # HZ=1 시험: 틈 깊이를 둘레까지 써서 매끄럽게. 차이가 작아 납품본(T_seq_v4b)에는 쓰지 않았다
    zn=zm if HM==2 else None
    if HM==1:
        zn=zm
        for _,z_,q_,_w,_v in P:zn=torch.where(q_>.02,torch.minimum(zn,z_),zn)
    out=[];S=0.;del ze,ok,n5,W
    while P:
        o,z,q,wt,vm=P.pop(0)
        a=o[3:4]
        if us>0:bl=TF.conv2d(TF.pad(o[:,None],(1,)*4,mode='replicate'),B.KB)[:,0];y_=o+(o-bl)*us;lo=-TF.max_pool2d(-o[None],3,1,1)[0];hi=TF.max_pool2d(o[None],3,1,1)[0];o=torch.minimum(torch.maximum(y_,lo),hi)
        hid=((zf<(zn if HM else z)[0]*.965)&(a[0]>0)).float()[None,None];o=o*(1-TF.avg_pool2d(hid,3,1,1)[0]*hid[0])
        wz=(dn_(((a>.6*q)&(q>.02) if vm is None else vm).float())>.6).float();zz=B.fill(dn_(z.clamp(max=300.)),wz,6)
        o=TF.grid_sample(o[None],G,mode='bicubic',align_corners=False,padding_mode='zeros')[0].clamp(min=0);out.append((B.Q.dn(o).half(),TF.grid_sample(zz,G,align_corners=False,padding_mode='border')[0,0][::2,::2].half(),wt));S=S+o;del o,z,q,hid,zz
    s.parts=out;wz=(dn_((tot[3:4]>.6).float())>.6).float();return S,TF.grid_sample(B.fill(dn_(zm),wz,6),G,align_corners=False,padding_mode='border')[0,0]
S=textwrap.dedent(inspect.getsource(Splat4.at))
S=swap(S,"W0=sum(q[2] for q in K);C={}","W0=sum(q[2] for q in K);LS=[]")
S=swap(S,"num+=ou*c*wt;","num+=ou*c*wt;LS.append((ou[:4].clone(),c*wt,zj,wt));")
S=S[:S.index("        o=num/num[5].clamp(min=1e-6)")]if "        o=num/num[5].clamp(min=1e-6)" in S else S[:S.index("    o=num/num[5].clamp(min=1e-6)")]
S+="    del X,Y,xi,yi,fx,fy,r,m,zb,xj,yj,q,id,zq,zi,fr,b_,S_,bk,bx,by,bw,Wf,Wb,cf,c,zj,zmn,d,v,a0,e,xx,yy,wt\n    return finish(s,LS,num,h,w,g,x0,y0,x1,y1)\n"   # 임시 변수를 먼저 놓아 메모리를 아낀다
G=dict(vars(B));G.update(finish=finish);exec(S,G);Splat4.at=G['at'];Q=B.Q;A=Q.A
def lit(s,i,k,fix):
    """표본마다 제 깊이로 안개·그늘을 입혀 더한다"""
    r=0.
    for p,z,wt in(s.mid if k else s.pl).parts:p=p.float();a=p[3:].clamp(0,1);z=A.med(z.float(),5);r=r+A.shade('T',i,A.fogmix('T',i,fix(p[:3]/a.clamp(min=.02*wt)),z),z)*a
    return r
R=textwrap.dedent(inspect.getsource(Q.Shot.bg));R=swap(R,"        if k==0:w,zf=","        if k>=len(C)-2:u=lit(s,i,k-len(C)+2,amberfix if k==len(C)-1 else barkfix)\n        if k==0:w,zf=")
g_=dict(vars(Q));g_.update(lit=lit);exec(R,g_)
class Shot4g(B.Shot4):bg=g_['bg']
if __name__=='__main__':
    src=open(Q.__file__,encoding='utf-8').read();m=src[src.index("if __name__=='__main__':"):];exec(compile(m,'assemble_T2_main','exec'),dict(vars(Q),__name__='__main__',Shot=Shot4g))
