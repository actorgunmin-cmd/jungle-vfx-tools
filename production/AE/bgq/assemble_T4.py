"""v4 3인칭 층 조립: assemble_T2.py 를 그대로 불러 쓰고(색·빛·안개·폭포·꽃등·카메라 흐림 동일) 흔들림 표본만 되풀이 없는 새 표본(plates_v4)으로 바꾼다.
assemble_T4.py <프레임 a:b:s> out=폴더 [prev=폴더]   환경: work/envT.sh + V4=plates_v4"""
import os,sys,math,numpy as np,torch
import assemble_T2 as Q
from box4 import real
from assemble_T2 import A,T,W,H,dev,TF,Splat,Loop,fill
V4=A.R3/'AE/bgq'/os.environ.get('V4','plates_v4');Q.push=lambda t,d:.9        # 총성에 시각을 미는 처리는 쓰지 않는다 (바람은 표본 안에 있다)
LASTBOX=[None]
def load(D,n,k):
    """잘라 렌더한 표본을 넓은 판 자리에 놓는다"""
    q=np.load(D/('%s_%03d.npz'%(n,k)));x0,y0,x1,y1=real([int(v) for v in q['box']],q['z'].shape)
    LASTBOX[0]=(x0,y0,x1,y1)
    def put(a,c,fillv=0.):o=torch.full((c,1512,4128),fillv,device=dev);o[:,y0:y1,x0:x1]=a;return o[None]
    p=put(torch.as_tensor(np.nan_to_num(q['rgba'].astype('f4')).clip(0,60),device=dev).permute(2,0,1),4);z=put(T(np.nan_to_num(q['z'].astype('f4'),nan=900.))[None],1,300.).clamp(max=300);v=put(T(np.nan_to_num(q['vec'].astype('f4'))).permute(2,0,1),4);return p,z,v
def front(V,z,a,thr=.35):
    """잎 경계 화소의 벡터는 앞뒤 잎이 섞인 평균이라 표본 사이에서 보풀이 된다. 3x3 안에서 가장 앞에 있는 잎의 벡터·깊이를 따르게 한다"""
    e=a<=.004;z0=torch.where(e,torch.full_like(z,900.),z);bz=z0.clone();bV=V.clone();P=TF.pad(z0,(1,)*4,value=900.);Q_=TF.pad(V,(1,)*4)
    for dy in(0,1,2):
        for dx in(0,1,2):
            if dx==dy==1:continue
            zz=P[...,dy:dy+z.shape[-2],dx:dx+z.shape[-1]];m=zz<bz*.985;bz=torch.where(m,zz,bz);bV=torch.where(m,Q_[...,dy:dy+z.shape[-2],dx:dx+z.shape[-1]],bV)
    m=((bV[:,:2]-V[:,:2]).norm(dim=1,keepdim=True)>thr)&~e;return torch.where(m,bV,V),torch.where(m,bz,z)
def edges(V,z,p,R=2):
    """경계 화소 정리. 렌더의 깊이·벡터는 경계에서 앞뒤가 섞이거나 임의로 갈린다. 둘레 5x5 의 안쪽 화소만으로 앞 잎과 뒤쪽의 색·벡터·깊이를 구하고, 제 색이 어느 쪽에 가까운지로 소속을 정한다. 전부 1xCxHxW"""
    a=p[:,3:];e=a<=.004;z0=torch.where(e,torch.full_like(z,900.),z);mx=TF.max_pool2d(z0,3,1,1);mn=-TF.max_pool2d(-z0,3,1,1);am=-TF.max_pool2d(-a,3,1,1);I=(mx-mn<.02*mn)&(am>.93);H_,W_=z.shape[-2:]
    pd=lambda x,v=0.:TF.pad(x,(R,)*4,value=v);ZI=pd(torch.where(I,z0,torch.full_like(z0,900.)),900.);IP=pd(I.float())>0;VP=pd(V[:,:4]);CP=pd(torch.log1p(p*8.));zf=-TF.max_pool2d(-ZI,2*R+1,1,0)
    nf=torch.zeros_like(z);nb=torch.zeros_like(z);Vf=torch.zeros_like(V[:,:4]);Vb=torch.zeros_like(Vf);Cf=torch.zeros_like(p);Cb=torch.zeros_like(p);Zf=torch.zeros_like(z);Zb=torch.zeros_like(z)
    for dy in range(2*R+1):
        for dx in range(2*R+1):
            s_=np.s_[...,dy:dy+H_,dx:dx+W_];w=math.exp(-((dy-R)**2+(dx-R)**2)/3.);i=IP[s_].float()*w;q=ZI[s_];f=i*(q<zf*1.03);b=i*(q>=zf*1.03)
            nf+=f;nb+=b;Vf+=VP[s_]*f;Vb+=VP[s_]*b;Cf+=CP[s_]*f;Cb+=CP[s_]*b;Zf+=torch.where(f>0,q,torch.zeros_like(q))*f;Zb+=torch.where(b>0,q,torch.zeros_like(q))*b
    hf=nf>0;hb=nb>0;nf=nf.clamp(min=1e-6);nb=nb.clamp(min=1e-6);Vf/=nf;Vb/=nb;Cf/=nf;Cb/=nb;Zf/=nf;Zb/=nb;c=torch.log1p(p*8.);d=Cf-Cb;t=((c-Cb)*d).sum(1,keepdim=True)/(d*d).sum(1,keepdim=True).clamp(min=1e-6);E=~I&~e&hf;fr=~hb|(t>=.5)
    return torch.where(E,torch.where(fr,Vf,Vb),V[:,:4]),torch.where(E,torch.where(fr,Zf,Zb),z)
class Splat4(Splat):
    def __init__(s,n,D,zf,step):s.n=n;s.D=D;s.c={};s.k=1.;s.m=None;s.N=96//step;s.w,s.h,s.r=4128,1512,1.;s.zf=TF.interpolate(zf,size=(1512,4128),mode='nearest')[0,0]
    def get(s,k):
        if k not in s.c:
            if len(s.c)>=4:s.c.pop(next(iter(s.c)))
            torch.cuda.empty_cache();p,z,v=load(s.D,s.n,k);s.bx=LASTBOX[0];ze=-TF.max_pool2d(-torch.where(p[:,3:]>.5,z,torch.full_like(z,900.)),3,1,1);z=torch.where((p[:,3:]>.004)&(p[:,3:]<.97),torch.minimum(z,ze),z);nx=torch.cat([-v[:,2:3],v[:,3:4]],1);pv=torch.cat([v[:,0:1],-v[:,1:2]],1);V=torch.cat([(nx-pv)/2,nx+pv,z],1);del v,nx,pv,ze;ok=(p[:,3:]>.93).float();F_=fill(V,ok,5);V=torch.where(ok>0,V,F_);del F_,ok;V=torch.where(p[:,3:]>.004,V,torch.zeros_like(V))
            W_,z=front(V[:,:4],z,p[:,3:])
            if os.environ.get('EDGE','0')=='1':
                x0,y0,x1,y1=s.bx;c_=np.s_[...,y0:y1,x0:x1];W2,z2=edges(W_[c_],z[c_],p[c_]);W_[c_]=W2;z[c_]=z2
            V=torch.cat([W_,V[:,4:]],1)
            s.c[k]=(p[0].half(),V[0,:4].half(),z[0,0].half())
        return s.c[k]
    def at(s,i,g,t):
        """맥동 없는 잇기. (1) 2차 B-스플라인으로 뿌려 화소 사이 어디로 가도 흐림이 같다 (2) 두 표본의 가속을 함께 쓴 3차 곡선이라 양쪽 예측 위치가 같다 (3) 표본 자리에서도 앞뒤 표본을 1/8씩 섞어 섞임 정도가 고르다"""
        t=t*s.N/96.;k0=math.floor(t+.5);x0,x1=int(g[...,0].min().clamp(0,s.w-100))-64,int(g[...,0].max().clamp(100,s.w))+64;y0,y1=int(g[...,1].min().clamp(0,s.h-100))-64,int(g[...,1].max().clamp(100,s.h))+64;x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,s.w),min(y1,s.h);h,w=y1-y0,x1-x0;num=torch.zeros(6,h*w,device=dev);zmn=torch.full((h*w,),900.,device=dev);yy,xx=torch.meshgrid(torch.arange(h,device=dev)*1.,torch.arange(w,device=dev)*1.,indexing='ij');cut=lambda k:[q[...,y0:y1,x0:x1].float() for q in s.get(k)];tw=lambda d:.75-d*d if d<=.5 else .5*(1.5-d)**2
        K=[(k,t-k,tw(abs(t-k))) for k in(k0-1,k0,k0+1) if abs(t-k)<=1.01];K=[q for q in K if (s.D/('%s_%03d.npz'%(s.n,q[0]))).exists()] if len(K)>2 else K;W0=sum(q[2] for q in K);C={}
        for k,ta,wt in K:
            wt/=W0;p,V,z=cut(k);e=p[3]<=.004;sg=1. if ta>=0 else -1.;u=abs(ta);v,a0=V[:2],V[2:4]
            if u<1e-4:d=torch.zeros_like(v)
            else:
                st=v*sg+a0*.5;a1=a0          # st: 이웃 표본까지의 변위
                if u<.999 and (s.D/('%s_%03d.npz'%(s.n,k+int(sg)))).exists():
                    p2,V2,z2=cut(k+int(sg));G=torch.stack([(xx+st[0]+.5)/w*2-1,(yy+st[1]+.5)/h*2-1],-1)[None];q=TF.grid_sample(torch.cat([V2[2:4],-V2[:2]*sg+V2[2:4]*.5,z2[None]])[None],G,mode='nearest',align_corners=False,padding_mode='border')[0];good=((q[2:4]+st).norm(dim=0)<1.5+.12*st.norm(dim=0))&((q[4]-z).abs()<.05*z);a1=torch.where(good[None],q[:2],a0);del p2,V2,z2,q
                d=u*st+a0*(((1-u)**3-(1-u))/6)+a1*((u**3-u)/6)
            X=(xx+d[0]).flatten();Y=(yy+d[1]).flatten();z=torch.where(e,torch.full_like(z,900.),z).flatten();p=p.flatten(1);xi,yi=X.round(),Y.round();fx,fy=X-xi,Y-yi;xi,yi=xi.long(),yi.long()
            zb=torch.full((h*w,),900.,device=dev);r=(xi.clamp(0,w-1)+yi.clamp(0,h-1)*w);m=p[3]>.3;zb.scatter_reduce_(0,r[m],z[m],'amin');zb=-TF.max_pool2d(-zb.view(1,1,h,w),3,1,1).view(-1);acf,acb=torch.zeros(6,h*w,device=dev),torch.zeros(6,h*w,device=dev);src=torch.cat([p,z[None],torch.ones_like(z)[None]]);B=lambda f:(.5*(.5-f)**2,.75-f*f,.5*(.5+f)**2);bx,by=B(fx),B(fy)
            for ox in(0,1,2):
                for oy in(0,1,2):
                    bw=bx[ox]*by[oy];xj,yj=xi+ox-1,yi+oy-1;q=(xj>=0)&(xj<w)&(yj>=0)&(yj<h)&(bw>.004);id=(xj+yj*w)[q];zq=z[q];zi=zb[id];fr=(zq<zi*1.04+.02);b_=bw[q];S_=src[:,q];acf.index_add_(1,id[fr],S_[:,fr]*b_[fr]);bk=~fr;acb.index_add_(1,id[bk],S_[:,bk]*(b_[bk]*torch.exp(-((zq[bk]-zi[bk])/(.08*zi[bk])).clamp(max=9.))))
            Wf,Wb=acf[5],acb[5];cf=(Wf*1.15).clamp(max=1.);c=torch.where(Wb>1e-6,torch.ones_like(cf),torch.where(Wf>1e-3,cf**4+1e-4,torch.zeros_like(cf)));cf=torch.where(Wb>1e-6,cf,(Wf>1e-3).float());ou=acf/Wf.clamp(min=1e-9)*cf+acb/Wb.clamp(min=1e-9)*(1-cf);zj=torch.where((Wf>1e-3)&(acf[3]>.02*Wf),acf[4]/Wf.clamp(min=1e-9),torch.where(Wb>1e-6,acb[4]/Wb.clamp(min=1e-9),torch.full_like(Wb,900.)));zmn=torch.minimum(zmn,zj);num+=ou*c*wt;num[5]+=(1-ou[5])*c*wt;del src,acf,acb,ou,p,V,z
        o=num/num[5].clamp(min=1e-6);o=o[:5].view(5,h,w);hole=(num[5].view(h,w)<1e-6)
        if hole.any():n_=(~hole).float()[None];f_=TF.avg_pool2d((o*n_)[None],5,1,2)[0]/TF.avg_pool2d(n_[None],5,1,2)[0].clamp(min=1e-4);o=torch.where(hole[None],f_,o)
        o=o.clone();o[4]=zmn.view(h,w);a=o[3:4].clone();zc=o[4:5].clone()
        us=float(os.environ.get('USM','1.1'))          # B-스플라인이 늘 같은 만큼 흐리므로 늘 같은 만큼 되살린다
        if us>0:q=o[:4];bl=TF.conv2d(TF.pad(q[:,None],(1,)*4,mode='replicate'),KB)[:,0];y_=q+(q-bl)*us;lo=-TF.max_pool2d(-q[None],3,1,1)[0];hi=TF.max_pool2d(q[None],3,1,1)[0];o[:4]=torch.minimum(torch.maximum(y_,lo),hi)
        hid=((s.zf[y0:y1,x0:x1]<zc[0]*.965)&(a[0]>0)).float()[None,None];o[:4]*=1-TF.avg_pool2d(hid,3,1,1)[0]*hid[0]
        dn_=lambda x:TF.avg_pool2d(x[None],2,ceil_mode=True);wz=(dn_((a>.6).float())>.6).float();zz=fill(dn_(zc),wz,6);G=torch.stack([(g[...,0]-x0)/w*2-1,(g[...,1]-y0)/h*2-1],-1)[None]
        return TF.grid_sample(o[:4][None],G,mode='bicubic',align_corners=False,padding_mode='zeros')[0].clamp(min=0),TF.grid_sample(zz,G,align_corners=False,padding_mode='border')[0,0]
KB=torch.tensor([[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]],device=dev)[None,None]/16
class Loop4(Loop):
    def __init__(s,n,D,step):s.n=n;s.D=D;s.c={};s.k=1.;s.m=None;s.N=96//step
    def get(s,k):
        if k not in s.c:
            if len(s.c)>=3:s.c.pop(next(iter(s.c)))
            p,z,v=load(s.D,s.n,k);dn_=lambda x:TF.interpolate(x,size=(756,2064),mode='nearest');w=(dn_(p[:,3:])>.6).float();nx=torch.cat([-v[:,2:3],v[:,3:4]],1);pv=torch.cat([v[:,0:1],-v[:,1:2]],1);V=fill(torch.cat([dn_((nx-pv)/2),dn_(nx+pv),dn_(z)],1),w,6);V[:,:4]=TF.avg_pool2d(TF.pad(V[:,:4],(1,)*4,mode='replicate'),3,1);s.c[k]=(p.half(),V.half())
        return s.c[k]
class Shot4(Q.Shot):
    def __init__(s):
        super().__init__();zq=s.far.z;st=int(os.environ.get('STEP','4'));sl=int(os.environ.get('STEPL','2'));s.pl=Splat4('plant',V4,zq,st);s.mid=Splat4('mid',V4,zq,st);s.lf=Loop4('leaf',V4.with_name(V4.name+'l'),sl);G=V4.with_name(V4.name+'e')
        if G.exists() and not os.environ.get('NOE'):s.E[1]=Splat4('plant',G,zq,st)
Q.Shot=Shot4
if __name__=='__main__':
    src=open(Q.__file__,encoding='utf-8').read();m=src[src.index("if __name__=='__main__':"):];exec(compile(m,'assemble_T2_main','exec'),dict(vars(Q),__name__='__main__',Shot=Shot4))
