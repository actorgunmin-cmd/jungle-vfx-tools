import sys,os; sys.dont_write_bytecode=True
D=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.dirname(D); sys.path.insert(0,D)
import bpy,math,numpy as np
from mathutils import Matrix,Vector,Quaternion
import sculpt_flight as SF
S=bpy.context.scene; F=np.float32; DIST=37.448519; FOC=3744.8519
SEGS=((200,259),(288,324)); REL=208
PIV=np.array([.62,0.,-.05])
def sst(x,a,b): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
def rot(ax,deg):
    ax=np.asarray(ax,float); ax=ax/np.linalg.norm(ax); return np.array(Matrix.Rotation(math.radians(deg),3,Vector(ax)))
def nrm(v): return v/max(np.linalg.norm(v),1e-9)
def minrot(a,b):
    a,b=nrm(a),nrm(b); c=np.cross(a,b); s=np.linalg.norm(c); 
    return np.eye(3) if s<1e-7 else rot(c,math.degrees(math.atan2(s,a@b)))
def spline(K):
    """C2 cubic through keys (t, values...)"""
    K=np.asarray(K,float); t,y=K[:,0],K[:,1:]; n=len(t); h=np.diff(t); A=np.zeros((n,n)); B=np.zeros_like(y); A[0,0]=A[-1,-1]=1
    for i in range(1,n-1): A[i,i-1]=h[i-1]; A[i,i]=2*(h[i-1]+h[i]); A[i,i+1]=h[i]; B[i]=6*((y[i+1]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1])
    M=np.linalg.solve(A,B)
    def f(x):
        x=np.clip(x,t[0],t[-1]); i=min(np.searchsorted(t,x,'right')-1,n-2); a,b=t[i+1]-x,x-t[i]; H=h[i]
        return M[i]*a**3/(6*H)+M[i+1]*b**3/(6*H)+(y[i]/H-M[i]*H/6)*a+(y[i+1]/H-M[i+1]*H/6)*b
    return f
def pch(K):
    """monotone-ish (no overshoot) keys"""
    K=np.asarray(K,float); t,y=K[:,0],K[:,1:]; h=np.diff(t)[:,None]; d=np.diff(y,axis=0)/h; m=np.zeros_like(y)
    for i in range(1,len(t)-1):
        p=d[i-1]*d[i]>0; m[i]=np.where(p,2*d[i-1]*d[i]/np.where(p,d[i-1]+d[i],1),0)
    def f(x):
        x=np.clip(x,t[0],t[-1]); i=min(np.searchsorted(t,x,'right')-1,len(t)-2); H=h[i,0]; u=(x-t[i])/H
        return (1+2*u)*(1-u)**2*y[i]+u*(1-u)**2*H*m[i]+u*u*(3-2*u)*y[i+1]+u*u*(u-1)*H*m[i+1]
    return f

PATH={0:[(207,0,0,1)]};SPIN={};LEAN={};STRETCH={};BEND={};JOY={};SEQ={}
SPINAX={0:np.array([-1.,0.,0.])}
# hand target relative to shoulder/hip (body frame, +x = mirrored outwards), finger dir, palm normal, spread, curl
POSE=dict(
 leap =dict(arm=((.46,-.32,.52),(.35,-.25,.9),(.1,-.9,-.2),1.35,-6),  leg=((.18,-.02,-.66),(.12,.1,-1.),(0,.8,-.3),.45,16)),
 star =dict(arm=((.66,-.36,.28),(.75,-.30,.60),(0,-.95,.1),1.45,-10),leg=((.47,-.40,-.20),(.80,-.35,-.35),(0,-.85,.35),1.45,-8)),
 tuck =dict(arm=((.02,-.56,.0),(-.55,-.55,.25),(-.3,.5,-.6),.55,42),leg=((.10,-.46,.12),(-.05,-.75,-.35),(0,.6,-.7),.55,34)),
 glide=dict(arm=((.70,-.14,.08),(.92,-.05,.10),(.05,-.35,-.9),1.15,4),leg=((.38,-.10,-.48),(.45,.10,-.90),(0,.7,-.4),.85,8)),
 trail=dict(arm=((.46,.0,-.58),(.35,.12,-.93),(-.6,.5,0),.55,14),   leg=((.16,.02,-.66),(.10,.12,-1.),(0,.8,-.2),.40,18)),
 wave =dict(arm=((.54,-.40,.46),(.30,-.35,.90),(0,-1.,0),1.45,-8),   leg=((.42,-.38,-.28),(.62,-.42,-.55),(0,-.85,.4),1.4,-6)))
SEQ={0:[(207,'grip'),(210,'leap'),(214,'tuck'),(223,'tuck'),(228,'star'),(234,'star'),(239,'glide'),(245,'star'),(250,'tuck'),(253,'leap'),(257,'trail'),(262,'trail')],
     1:[(284,'leap'),(291,'leap'),(295,'tuck'),(299.5,'tuck'),(303,'glide'),(306,'star'),(309,'wave'),(314,'wave'),(317,'tuck'),(319.5,'leap'),(323,'trail'),(328,'trail')]}
DELAY=dict(armN=0,armF=.7,legN=1.1,legF=1.7)


from pathlib import Path
grig=S.objects['Axolotl_Rig'];frig=S.objects['Flight_Rig']
ctrl=S.objects['CTRL_Flight'];follow=S.objects['CTRL_Lights'];fs=S.objects['Flight_Skin']
kb=fs.data.shape_keys.key_blocks['Smile'];HB=SF.HB
S.frame_set(210)
ctrl['_q']=list(ctrl.rotation_quaternion);follow['_q']=list(follow.rotation_quaternion)
original={int(row[0]):row for row in np.loadtxt(Path(OUT).parents[1]/'Flight/scripts/motion.csv',skiprows=1,delimiter=',')}
def ray(px,py): return np.array([(px-960)/FOC,1.,(540-py)/FOC])
def world(px,py,s): return np.array([0,-DIST,0])+ray(px,py)*DIST/s
def align(px,py): return minrot([0,1,0],ray(px,py))
VIEW=np.array([0,-1.,0])
G=np.loadtxt(D+'/grip.csv',delimiter=','); G={int(g[0]):g[1:] for g in G}
def mat(R,t,sc=(1,1,1)):
    M=np.eye(4); M[:3,:3]=R@np.diag(sc); M[:3,3]=t; return M
def gripM(i): x,y,th,s=G[i]; return mat(align(x,y)@rot(VIEW,math.degrees(th)),world(x,y,s))
COIL=pch([(202,0,0,0,0,0,1),(203,.03,-.01,-.05,-2,-2,.985),(205,.15,-.06,-.25,-11,-10,.915),(206,.15,-.08,-.25,-11,-10,.92),(207,.07,-.16,-.09,-3,-4,1.0),(208,-.03,-.26,.10,4,0,1.06)])
def coilD(t): c=COIL(t); return rot(VIEW,c[3])@rot([1,0,0],c[4]),c[:3],c[5]
HB0=np.array([.55,.1,-.6])
def pivG(i): R_,tr,sq=coilD(i); return (gripM(i)@np.r_[HB0+tr+R_@(PIV-HB0),1])[:3]
_w=pivG(207); _d=_w[1]+DIST; PATH[0][0]=(207,960+FOC*_w[0]/_d,540-FOC*_w[2]/_d,DIST/_d); print('FLIGHT pivot207',PATH[0][0])

# Preserve the existing flight rig, its shader graph and all keys through frame index 209.
# New lens-space path converted back to the perspective camera's actual world space, never scaled cards.
import act
from performance import choreograph,plant,brace,toe_orient,hand_blend,TORSO,ACTION
PATH[0],SPIN[0],LEAN[0],STRETCH[0],BEND[0],JOY[0],SEQ[0],BLINK=choreograph(original)
fn={k:{a:(spline if k in('PATH','LEAN','SPIN','STRETCH') else pch)(b) for a,b in globals()[k].items()} for k in('PATH','SPIN','LEAN','STRETCH','BEND','JOY')}
def _jig():
    y=v=0.; out=[]; dt=.1
    for n in range(0,560):
        t=207+n*dt; p=lambda q:fn['PATH'][0](min(max(q,207),260))[1]
        a=(p(t+.5)-2*p(t)+p(t-.5))/.25/fn['PATH'][0](t)[2] if 208<t<238.5 else 0.
        y+=dt*v; v+=dt*(-3.6*y-1.1*v+np.clip(a*.0016,-.10,.10)); out.append(float(np.clip(y,-.05,.05)))
    return out
def jiggle(t):
    global JIG
    if JIG is None: JIG=_jig()
    u=min(max((t-207)/.1,0),len(JIG)-2); i=int(u); return JIG[i]+(JIG[i+1]-JIG[i])*(u-i)
JIG=None
def flightM(seg,t):
    x,y,s=fn['PATH'][seg](t); b,yw,pt=fn['LEAN'][seg](t); sp=fn['SPIN'][seg](t)[0]; st=1+fn['STRETCH'][seg](t)[0]+jiggle(t); q_=1/math.sqrt(st)
    R=align(x,y)@rot(VIEW,b)@rot([0,0,1],yw)@rot([1,0,0],pt)@rot(SPINAX[seg],sp)
    if seg==0 and t<214: R=R@rot(VIEW,math.degrees(G[207][2])*(1-sst(t,207,213)))
    A=R@np.diag((q_,q_,st)); M=np.eye(4); M[:3,:3]=A; M[:3,3]=world(x,y,s)-A@(PIV+np.array([-.025,.033,-.166])*sst(t,216,219)*(1-sst(t,221,224))); return M,R,world(x,y,s),(x,y,s)
def setM(o,M,f):
    m=Matrix(M.tolist()); o.rotation_mode='QUATERNION'; l,q_,s=m.decompose()
    p=o.get('_q'); 
    if p is not None and Quaternion(p).dot(q_)<0: q_=-q_
    o['_q']=list(q_); o.location,o.rotation_quaternion,o.scale=l,q_,s
    for c in('location','rotation_quaternion','scale'): o.keyframe_insert(c,frame=f)

# snapshot performance (gill / tail / head idle) sampled first
base_act=grig.animation_data.action
def fc_of(act):
    out=[]
    for l in act.layers:
        for st in l.strips:
            for cb in st.channelbags: out+=list(cb.fcurves)
    return out
FC={}
for c in fc_of(base_act):
    if c.data_path.startswith('pose.bones') and c.data_path.endswith('rotation_euler'): FC[(c.data_path.split('"')[1],c.array_index)]=c
from mathutils import Euler
def idle(b,i):
    if (b,0) not in FC: return np.eye(3)
    return np.array(Euler([FC[(b,k)].evaluate(i+1) for k in range(3)],'XYZ').to_matrix())
rest={b.name:np.array(b.matrix_local.to_3x3()) for b in frig.data.bones}; headp={b.name:np.array(b.head_local) for b in frig.data.bones}; tailp={b.name:np.array(b.tail_local) for b in frig.data.bones}
par={b.name:(b.parent.name if b.parent else None) for b in frig.data.bones}

LN={k:(np.linalg.norm(h['E']-h['S']),np.linalg.norm(h['W']-h['E'])) for k,h in SF.HAND.items()}
GT=dict(armN=((-.60,-.22,.13),(-1,-.1,.25),(0,1,0),1.0,28),armF=((-.62,-.02,.36),(.2,-1,.1),(1,.2,0),1.0,28),legN=((-.66,-.25,-.02),(-1,-.1,.1),(0,1,0),1.,28),legF=((-.60,-.10,.30),(.2,-1,-.1),(1,.2,0),1.,28))
def posekey(k,n_):
    if n_=='grip': p=GT[k]; return np.r_[p[0],p[1],p[2],p[3],p[4]]
    p=POSE[n_][k[:3]]; m=1 if k[3]=='N' else -1; X=np.array([m,1,1]); off=np.array([.14,.08,-.20]) if k=='armN' and n_ in('star','wave','leap') else np.zeros(3)   # keep the near hand off the face
    return np.r_[np.array(p[0])*X+off,np.array(p[1])*X,np.array(p[2])*X,p[3],p[4]]
def WAG(t):return .58+.65*sst(t,209,214)+.54*sst(t,225,229)
def recoil(t):
    return sum(math.exp(-max(0,t-f)*.54)*math.sin(1.64*max(0,t-f)) for f in (214.,215.92,224.,225.97))
POSE['rush']=dict(arm=((.49,-.55,.225),(.37,-.74,.34),(0,-.4,-1),1.35,-5),leg=((.24,.25,-.54),(.18,.2,-.94),(0,.92,-.23),.71,12))
LK={s:{k:pch([(t+(DELAY[k] if n_!='grip' else 0),*posekey(k,n_)) for t,n_ in sq]) for k in SF.HAND} for s,sq in SEQ.items()}
gesture={k:spline(points) for k,points in ACTION.items()}
spine=spline(TORSO)
toes=pch([(209,45,17),(211,37,17),(212,23,14),(213,11,12),(214,3,9),(215,3,9),
           (216,2,10),(217,-7,13),(218,-21,15),(219,-11,8),(220,-4,9),(221,2,14),
           (222,15,21),(223,6,15),(224,1,10),(225,3,10),(226,3,10),
           (227,24,17),(229,47,20),(232,18,11),(234,32,15),(237,53,14),(240,66,9)])
spin_history={}

def _fidget(seed,amp):
    g=np.random.default_rng(seed); t=212.; K=[(t,*np.zeros(5))]
    while t<246: t+=g.choice([1.1,1.5,1.9,2.6,3.2]); a=g.choice([.25,.6,1.],p=[.4,.35,.25]); K.append((t,*(amp*a*g.normal(0,1,3).clip(-1.4,1.4)),a*g.normal(0,.16),a*g.normal(0,8)))
    return pch(K)
FIDGET={'armN':_fidget(3,.085),'armF':_fidget(11,.10),'legN':_fidget(23,.065),'legF':_fidget(37,.055)}
def local_pose(k,t):
    q=LK[0][k](t).copy()
    w=sst(t,209,211.4)
    pose=gesture[k](t)
    q[:3]=(1-w)*q[:3]+w*pose[:3]
    q[9:]=(1-w)*q[9:]+w*pose[3:]
    loose=.4*sst(t,216.4,217.4)*(1-sst(t,223,224))+.4*sst(t,226.4,227.4)*(1-.9*(sst(t,235.4,236.6)*(1-sst(t,238.8,240)) if k=='armN' else 0))
    fd_=FIDGET[k](t); q[:3]+=loose*fd_[:3]; q[9]+=loose*fd_[3]; q[10]+=loose*fd_[4]
    # Shape the palm during the flip. The ventral surfaces turn toward the viewer.
    return q
def limb_vel(k,t,d=.3): return (gesture[k](t+d)[:3]-gesture[k](t-d)[:3])/(2*d)
def reach(t): return sst(t,235.0,236.8)*(1-sst(t,238.7,240.0))
STR={'armN':(.42,.62)}                                       # arm stretch, palm growth at full reach
for b_ in frig.data.bones:
    if b_.name in('armN_fore','armN_hand'): b_.inherit_scale='NONE'
FACE=HB[:,2]
CH=[[f'tail_{j}' for j in range(1,9)]]+[[f'gill_{k}_{j}' for j in(1,2,3)] for k in SF.GILLS]
blink=pch(BLINK); rows=[]
def local_rot(angles):
    return rot([0,0,1],angles[2])@rot([0,1,0],angles[1])@rot([1,0,0],angles[0])
def body_pose(seg,t):
    v=np.r_[spine(t-.55)[:3],spine(t)[3:6]]
    return {'root':np.eye(3),'chest':local_rot(v[:3]),'pelvis':local_rot(v[3:6])}
TOEDRAG=-38.; GAIN=dict(arm=1.05,leg=.60); OM=dict(armN=1.25,armF=1.05,legN=1.5,legF=1.4); LX={k:np.zeros(3) for k in SF.HAND}; LV={k:np.zeros(3) for k in SF.HAND}; cushion={}; TAILFLEX=float(os.environ.get('TFLEX','-13')); TAILSWING=84.
for seg,(a0,a1) in enumerate(((207,261),)):
    SUB=10; dt=1/SUB; dirs={}; vel={}; wpos=lambda t: flightM(seg,t)[2]
    hd_vec=np.zeros(3); hv=np.zeros(3); prevq={z.name:z.rotation_quaternion.copy() for z in frig.pose.bones}
    for step in range(-SUB*2,(a1-a0)*SUB+1):
        t=max(a0+step*dt,a0); M,R,P,_=flightM(seg,t); i=t
        Dl=body_pose(seg,t); V=(wpos(min(t+.25,a1))-wpos(max(t-.25,a0)))/.5; wind=-R.T@V                   # relative air in body frame (BU/frame)
        # head: leads and looks for the lens, limited neck
        want=R.T@nrm(np.array([0,-DIST,0])-P); face=Dl['chest']@FACE; rv=np.cross(face,want); an=math.degrees(math.atan2(np.linalg.norm(rv),face@want)); lim=24*sst(an,0,40)*(1-.75*sst(an,95,165))
        tgt=nrm(rv)*math.radians(lim)*sst(t,a0,a0+3)*(1-sst(t,215.3,217.5)*(1-sst(t,222.4,225.3))); hv+=dt*(.55*(tgt-hd_vec)-1.0*hv) if step>-SUB*2 else 0; hd_vec=(hd_vec+dt*hv) if step>-SUB*2 else tgt*0
        an=np.linalg.norm(hd_vec); Dl['head']=(rot(hd_vec,math.degrees(an)) if an>1e-6 else np.eye(3))@Dl['chest']@(rest['head']@idle('head',i)@rest['head'].T)
        # Small anticipatory nod into a planted hind leg, then recover directly into the lens.
        Dl['head']=local_rot(spine(t-1.1)[6:])@Dl['head']@(HB@act.headrot_leap(t)@HB.T)*1.
        sm,jw=fn['JOY'][seg](t); Dl['jaw']=Dl['head']@rot(HB[:,0],jw)
        # simulated appendages: second-order springs on each segment direction, wind drag and tip lag
        for c in CH:
            tail=c[0][:4]=='tail'
            for j,b in enumerate(c):
                p=par[b]; rel=rest[b]@idle(b,i)@rest[b].T; car=Dl[p]@rel
                if tail: car=rot(R.T@VIEW,WAG(t)*math.sin(.95*t-.55*j)*(1.6+.75*j))@rot(R.T@np.array([0,0,1.]),WAG(t)*math.cos(.95*t-.55*j)*(1.2+.6*j))@car
                if tail:
                    a_=6.*sst(t,216.5,218)*(1-sst(t,223,224.5))+7.*sst(t,224,224.6)*(1-sst(t,226,227))+15.*sst(t,226.4,228.6)
                    ph_=(1.75*(t-216) if t<226 else 17.5+1.12*(t-226))-.62*j; car=rot([0,0,1],a_*math.sin(ph_))@rot([1,0,0],.55*a_*math.cos(ph_*.83))@car
                    car=rot([0,0,1],17*math.sin(2.1*(t-239.6)-.55*j)*sst(t,239.2,240.4))@car
                if tail and j<4:
                    # The resting tail lies out to the side: swing it behind the hips in flight, root first.
                    tl=t-.35*j; car=rot([0,0,1],-TAILSWING/4*(sst(tl,213.4,215.9)*(1-sst(tl,221.6,224.8))+.80*sst(tl,226.4,228.4)*(1-.92*sst(tl,228.8,232.4))))@car
                if tail:
                    # A counter-rotating tail is carried over the hips then snaps through on landing.
                    lag=t-.15*j
                    flex=sst(lag,214.6,216.6)*(1-sst(lag,221.4,224.2))
                    car=rot([1,0,0],TAILFLEX*flex+.7*(1+j*.5)*recoil(lag))@car
                else:
                    # Damp each filament fan independently with a delayed recoil.
                    phase=(.12*j+(.09 if 'R' in b else 0))
                    car=rot([1,0,0],(2.8+1.75*j)*recoil(t-phase))@car
                d0=nrm(tailp[b]-headp[b]); aim=car@d0
                k_=(.030+.020*j) if tail else (.075+.045*j); wl=wind/(1+.45*np.linalg.norm(wind)); aim=nrm(aim+k_*2.2*(wl-(wl@aim)*aim))
                A=R@aim
                if b not in dirs: dirs[b]=A.copy(); vel[b]=np.zeros(3)
                om=(1.53-.091*j) if tail else (1.92-.21*j); ze=.57 if tail else .45
                vel[b]+=dt*(om*om*(A-dirs[b])-2*ze*om*vel[b]); x=nrm(dirs[b]+dt*vel[b]); 
                # flexibility limit relative to carried direction
                car_w=R@(car@d0); ang=math.degrees(math.acos(np.clip(x@car_w,-1,1))); mx=((12.5+1.15*j)*(1-.5*sst(t,215.6,217.2)*(1-sst(t,222,224.5))) if tail else 17+2*j)
                if ang>mx: x=minrot(car_w,x); ax=Matrix(x.tolist()).to_quaternion().axis; x=rot(ax,mx)@car_w; vel[b]*=.7
                dirs[b]=x; Dl[b]=minrot(car@d0,R.T@x)@car
        for k,h in SF.HAND.items():
            sh=lambda q:(lambda m:m[0][:3,:3]@h['S']+m[0][:3,3])(flightM(seg,min(max(q,a0),a1)))
            sc=DIST/(P[1]+DIST); acc=(sh(t+.4)-2*sh(t)+sh(t-.4))/.16*sst(t,211,213)*(1-sst(t,235,237))
            aim_=-R.T@acc*GAIN[k[:3]]; nn=np.linalg.norm(aim_); aim_=aim_*(math.tanh(nn/.30)*.30/nn if nn>1e-6 else 0.)
            LX[k]=LX[k]+dt*LV[k]; LV[k]=LV[k]+dt*(OM[k]**2*(aim_-LX[k])-2*.48*OM[k]*LV[k])
        if step<0 or step%SUB or t<210: continue
        f=int(round(t))+1
        # limbs
        for k,h in SF.HAND.items():
            up_='chest' if k[:3]=='arm' else 'pelvis'; Dp=Dl[up_]; q_=local_pose(k,t); v_=q_[:3].copy(); ph=dict(armN=0,armF=1.9,legN=3.1,legF=4.4)[k]; m=1 if k[3]=='N' else -1
            v_+=.035*np.array([m*math.sin(.62*t+ph),math.sin(.47*t+ph*1.7),math.sin(.71*t+ph*.6)])
            if seg==1 and k=='armF' : v_+=sst(t,306,309)*(1-sst(t,314,316))*np.array([.16*math.sin(1.45*t),0,.05*math.cos(2.9*t)])
            v_=v_+Dp.T@LX[k]*(1-float(reach(t)) if k=='armN' else 1.)
            v_=v_-.05*Dp.T@(wind/(1+np.linalg.norm(wind)))*-1
            pin=0.

            anchor=None
            if k=='legF' and (211<=t<=218 or 222<=t<=229):
                pin=float(max(sst(t,211,214)*(1-sst(t,216,218)),sst(t,222,224)*(1-sst(t,226,229))))
                S_=headp[up_]+Dp@(h['S']-headp[up_])
                anchor=toe_orient(int(t),M,S_,Dp,h,world,align,plant,rot,VIEW)
                if anchor is not None:
                    v_=v_*(1-pin)+anchor[0]*pin
                    if pin>.999:print('IK REACH',t, v_.round(3), round(float(np.linalg.norm(v_)),4), 'of',round(sum(LN[k]),4))
            if k=='legN' and (214<=t<=216 or 224<=t<=226):
                pin=float(max(sst(t,213.7,215)*(1-sst(t,215,216.4)),sst(t,222.8,224)*(1-sst(t,225,226.4))))
                S_=headp[up_]+Dp@(h['S']-headp[up_])
                anchor=toe_orient(int(t),M,S_,Dp,h,world,align,brace,rot,VIEW)
                v_=v_*(1-pin)+anchor[0]*pin
                if pin>.999:print('IK BRACE',t, v_.round(3), round(float(np.linalg.norm(v_)),4), 'of',round(sum(LN[k]),4))
            rc=float(reach(t)) if k in STR else 0.; gs=1+STR.get(k,(0,0))[0]*rc; L1,L2=(q*gs for q in LN[k])
            if rc>0:
                to=nrm(np.array([0,-DIST,0])-P); v_=v_*(1-rc)+rc*.735*(Dp.T@R.T@nrm(to+np.array([.42,0,.16])))
            v_=v_*(1+(gs-1)*rc); r=np.clip(np.linalg.norm(v_),.154,(L1+L2)*(.965+.03*pin)); u=nrm(v_)
            ca=(L1*L1+r*r-L2*L2)/(2*L1*r); pole=np.array([m*.75,.25,-.75]) if k[:3]=='arm' else np.array([m*.85,-.55,.25]); pole=pole*(1-pin)+pin*np.array([.35*m,-1.,-.2]); pole=nrm(pole-(pole@u)*u); d1=ca*u+math.sqrt(max(1-ca*ca,0))*pole; d2=nrm(u*r-L1*d1)
            d1,d2=Dp@d1,Dp@d2; Du=minrot(Dp@(h['E']-h['S']),d1)@Dp; Df=minrot(Du@(h['W']-h['E']),d2)@Du
            act_=sst(t,212.8,214.2); vl=limb_vel(k,t-.25); vl=Dp@(vl*min(1.,.9/max(np.linalg.norm(vl),1e-6)))
            fd=nrm(Dp@q_[3:6]); fd=nrm(fd+.55*d2); fd=nrm(fd*(1-act_)+act_*(nrm(d2+.22*nrm(Dp@q_[3:6]))-.85*vl)); n=Dp@q_[6:9]
            if k[:3]=='arm': n=n*(1-.7*act_)+.7*act_*nrm(vl+.25*(Dp@np.array([0,-.3,-1.])))
            if rc>0: fd=nrm(fd*(1-rc)+rc*(R.T@nrm(np.array([.30,-.25,.92])))); n=n*(1-rc)+rc*(R.T@np.array([0,-1.,0.]))
            n=nrm(n-(n@fd)*fd); T=np.stack([fd,n,np.cross(n,fd)],1); R0=np.stack([h['fd'],h['n'],h['lat']],1); Dh=T@R0.T
            # Align foot to a rolling ankle frame; rotate the toe line *before* contact.
            if k[:3]=='leg':
                pitch,splay=toes(t-(.24 if m>0 else 0)); pitch=pitch*(1-.8*sst(t,226,227.5))+np.clip(limb_vel(k,t-.35)[1]*np.array(TOEDRAG),-34,34)*sst(t,216,217.2)*(1-pin)
                shoe=Dp@rot([0,0,1],m*splay)@rot([1,0,0],pitch)
                nominal=shoe@np.array([[0,0,-1],[-1,0,0],[0,-1,0]])@R0.T
                Dh=hand_blend(Dh,nominal,sst(t,209,211.6))
                if anchor is not None:Dh=hand_blend(Dh,anchor[1],pin)
            q0=Matrix((Dh@Df.T).tolist()).to_quaternion()
            # Share axial rotation continuously. Avoid switching 180 degrees between equivalent quaternions.
            tw=2*math.degrees(math.atan2(np.array(q0[1:])@d2,q0.w))
            tw=(tw+180)%360-180
            prev=spin_history.get(k,tw*.47)
            target=78*math.tanh(.58*tw/78)
            twist=prev+np.clip((target-prev)*.79,-24,24);spin_history[k]=twist
            Df=rot(d2,twist)@Df
            rel=Matrix((Dh@Df.T).tolist()).to_quaternion(); rel=rel if rel.w>=0 else -rel
            if k[:3]=='arm' and rel.angle>math.radians(80): Dh=rot(rel.axis,80)@Df
            Dl[k+'_upper'],Dl[k+'_fore'],Dl[k+'_hand']=Du,Df,Dh; N=len(h['J'])
            for j in range(N):
                c_=j-(N-1)/2; dl=.35*abs(c_)+.2*j; qq=local_pose(k,t-dl); fr=(qq[9]-1)*(80 if N==4 else 104)/(N-1)*c_+4.5*math.sin(.9*t+ph+j*1.6); cu=qq[10]+7*math.sin(.75*t+ph*1.3+j*1.1)
                if anchor is not None:
                    fr=fr*(1-pin)+pin*(-c_*3.0);cu=cu*(1-pin)+pin*5.8
                A=Dh@rot(h['n'],-fr)@rot(h['lat'],-cu*.55); Dl[f'{k}_f{j+1}a']=A; Dl[f'{k}_f{j+1}b']=A@rot(h['lat'],-cu*.8)
        for b,Db in Dl.items():
            p=par[b]; Dp=Dl[p] if p else np.eye(3); qn=Matrix((rest[b].T@Dp.T@Db@rest[b]).tolist()).to_quaternion()
            if b in prevq and prevq[b].dot(qn)<0: qn=-qn
            if b.endswith(('_hand','_upper','_fore')):
                cushion.setdefault(b,{})[f]=qn.copy()
            prevq[b]=qn; B=frig.pose.bones[b]; w_=float(reach(t)); B.scale=(1,1+STR['armN'][0]*w_,1) if b in('armN_upper','armN_fore') else (1+STR['armN'][1]*w_,)*3 if b=='armN_hand' else (1,1,1); (B.keyframe_insert('scale',frame=f) if b in('armN_upper','armN_fore','armN_hand') else None); B.rotation_quaternion=qn; B.keyframe_insert('rotation_quaternion',frame=f)
        bl=float(blink(t)[0]) if (seg==0 or t>290) else 0.
        for k in('L','R'):
            B=frig.pose.bones['lid_'+k]; g_=[c for c in grig.animation_data.drivers if 'lid_'+k in c.data_path][0].modifiers[0].coefficients[1]
            B.rotation_mode='XYZ'; B.rotation_euler=(0,bl*g_,0); B.keyframe_insert('rotation_euler',frame=f)
        kb.value=sm; kb.keyframe_insert('value',frame=f)
        setM(ctrl,M,f)
        rows.append((int(round(t)),*_ ,float(fn['SPIN'][seg](t)[0])))

# Inertia of wrists: soften abrupt local IK roll reversals, retain every planted sole key.
for bone,poses in cushion.items():
    is_leg=bone.startswith('leg');is_hand=bone.endswith('hand')
    weight=.10 if is_hand else .06
    for f,q in poses.items():
        if f-1 not in poses or f+1 not in poses:continue
        if is_leg and f-1 in (213,214,215,216,217,218,223,224,225,226,227):continue
        # Stay in q's hemisphere at high joint speeds.
        prev=poses[f-1];nxt=poses[f+1]
        if prev.dot(q)<0:prev=-prev
        if nxt.dot(q)<0:nxt=-nxt
        mid=Quaternion((np.array(prev)+np.array(nxt)).tolist()).normalized()
        filt=q.slerp(mid,weight)
        b=frig.pose.bones[bone]
        b.rotation_quaternion=filt;b.keyframe_insert('rotation_quaternion',frame=f)
for i in range(210,262):
    _,_,p,xyz=flightM(0,i)
    R_=align(*xyz[:2]);setM(follow,mat(R_,p-R_@PIV),i+1)
for o in (ctrl,follow,frig):
    for curve in fc_of(o.animation_data.action):
        for key in curve.keyframe_points:
            if key.co.x>=210 and key.co.x<=262:key.interpolation='LINEAR'
r=S.render
for i,amount in ((208,.36),(211,.29),(214,.235),(216,.215),(217,.17),(219,.15),(222,.13),(224,.14),(226,.13),(228,.14),(230,.14),(232,.19),(236,.22),(239,.20),(241,.24),(243,.24)):
    r.motion_blur_shutter=amount;r.keyframe_insert('motion_blur_shutter',frame=i+1)
if 'expression' in sys.argv:
    import act
    assert act.VERSION=='A6' and Path(act.__file__).resolve().parent==Path(D).resolve()
    assert act.apply('leap')
    print('FACE VERSION',act.VERSION)
    print('EXPRESSION ATTACHED')
else:print('BODY ONLY ? no expression pass')
r.threads_mode='FIXED';r.threads=3;S.cycles.device='CPU';S.frame_start=201;S.frame_end=260
S.frame_set(220);bpy.context.preferences.filepaths.save_version=0
np.savetxt(D+'/motion.csv',[original[j] for j in range(207,210)]+rows,delimiter=',',fmt='%.5f',header='i,x,y,scale,spin_deg',comments='')
for label,frame in [('Scope ? pad contact',214),('Wind up',215),('Take off',216),('Soles',218),('Back ? tuck',220),('Unfurl',222),('Barrel',224),('Drive',226),('Face to lens',235),('Pass camera',240)]:
    S.timeline_markers.new(label,frame=frame+1)
bpy.ops.wm.save_as_mainfile(filepath=OUT+'/Axolotl_Leap.blend',compress=True)
print('LEAP baked',len(rows))
