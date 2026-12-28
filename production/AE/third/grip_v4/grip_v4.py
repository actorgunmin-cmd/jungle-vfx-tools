"""grip_v4 : the raised hand and forearm on the rope, their sleeve, and where they meet the rope.  Stand-alone (torch, numpy, cv2), reads only grip_v4/mask/####.png (make_mask.py, SAM 3.1).
Every function gives its input back untouched when the frame has no mask, and changes nothing outside the arm.

    skin = skin_in(i, skin, a)            after `skin` is final in actor()          HxW or 1xHxW, 0..1
    kp_  = keep(i, kp_, a)                before kp_ multiplies the skin in relight4()   HxW or 1xHxW, or None
    c    = unkey(i, c, a, env)            right before relight4()                    3xHxW plate colour, linear. env: 3 numbers or 3xHxW, colour of the forest beside him (only its hue is used)
    mr_  = rope_mask(i, mr_, a)           right after `mr_` is computed in frame()   HxW or 1xHxW
    act  = edge(i, act, bg)               before z=over(z,act)                       4xHxW premultiplied scene linear, bg 3xHxW scene linear
"""
import os,math,numpy as np,cv2,torch,torch.nn.functional as F
D=os.path.dirname(os.path.abspath(__file__))
Q=dict(S0=.38,S1=.70,C0=.10,C1=.70,COOL=.85,CS=.85,CLOTH=.85,WARM=.08,WARMC=.22,TEX=.85,SINK=.45,HUE=.55,WIDE=11.,EDGE=.6,BLUE=.42,TOUCH=.85,TAIL=1.)
for k in list(Q):
    if 'GR'+k in os.environ:Q[k]=float(os.environ['GR'+k])
W3=(.2126,.7152,.0722);_c={}
sm=lambda x:(lambda t:t*t*(3-2*t))(x.clamp(0,1))
def gs(x,s):
    """gaussian, reflect-free (zero outside), x: CxHxW"""
    r=max(1,int(math.ceil(3*s)));k=torch.exp(-torch.arange(-r,r+1,device=x.device,dtype=torch.float32)**2/(2*s*s));k=k/k.sum();x=x[:,None];x=F.conv2d(x,k[None,None,None],padding=(0,r));return F.conv2d(x,k[None,None,:,None],padding=(r,0))[:,0]
def gsr(x,s):
    """the same with the picture continued past its border (the arm runs out of the top of the frame)"""
    h,w=x.shape[-2:]
    if s>=12:                                                                     # wide ones at a quarter size: same picture, a tenth of the work
        y=F.interpolate(x[None],size=((h+3)//4,(w+3)//4),mode='area');return F.interpolate(gsr(y[0],s/4)[None],size=(h,w),mode='bilinear',align_corners=False)[0]
    r=max(1,int(math.ceil(3*s)));return gs(F.pad(x[None],(r,r,r,r),mode='replicate')[0],s)[:,r:-r,r:-r]
grow=lambda x,r:F.max_pool2d(x[None],2*r+1,1,r)[0]
flank=lambda x:F.max_pool2d(x[None],(7,33),1,(3,16))[0]                        # sideways only: under the end of a rope hidden by the rifle there is no flank
def masks(i,dev):
    """window (y0,y1,x0,x1), S skin of hand and forearm, O skin seen through the hole of the sleeve, G sleeve, R rope; 1xhxw, 0/1"""
    if i in _c and _c[i][0]==dev:return _c[i][1]
    p=f'{D}/mask/{i:04d}.png';r=None;v=cv2.imread(p) if os.path.exists(p) else None
    if v is not None and v[...,1:].any():
        xs=np.where(v.any((0,2)))[0];x0,x1=max(0,int(xs[0])-60),min(v.shape[1],int(xs[-1])+60);y0,y1=0,min(v.shape[0],700);v=v[y0:y1,x0:x1];s=(v[...,2]>127).astype('u1')
        n,lb,st,_=cv2.connectedComponentsWithStats(s,connectivity=8);hand=np.zeros_like(s);hole=np.zeros_like(s)
        for k in range(1,n):
            if st[k,4]<40:continue
            (hand if st[k,1]<=40 else hole)[lb==k]=1                      # the hand leaves by the top of the frame, or is the piece nearest to it
        if not hand.any() and n>1:k=1+int(np.argmin(st[1:,1]));hand[lb==k]=1;hole[lb==k]=0
        T=lambda q:torch.from_numpy(q.astype('f4')).to(dev)[None];r=((y0,y1,x0,x1),T(hand),T(hole),T((v[...,1]>127)&(s==0)),T((v[...,0]>127)&(s==0)))
    if len(_c)>6:_c.clear()
    _c[i]=(dev,r);return r
def _win(t,w):return t[...,w[0]:w[1],w[2]:w[3]]
def _put(t,w,v):t=t.clone();t[...,w[0]:w[1],w[2]:w[3]]=v;return t
def parts(i,a):
    """soft, exclusive weights inside the window: skin of the hand (out to the outline), hole, sleeve, rope"""
    m=masks(i,a.device)
    if m is None:return None
    w,S,O,G,R=m;A=_win(a.reshape(a.shape[-2:]),w)[None]
    free=(1-torch.maximum(torch.maximum(S,O),torch.maximum(G,R)))                 # pixels nobody claimed: the last pixels of an outline, and the lit flank of the rope
    nr=1-grow(R,5);ol=grow((A<.9).float(),8)                     # ol: the see-through outline; when the arm moves fast its lit blur is up to 14 px wide
    s=torch.maximum(S,torch.maximum(grow(S,5),grow(S,14)*ol)*free*nr);g=torch.maximum(G,torch.maximum(grow(G,5),grow(G,14)*ol)*free*(1-s)*nr)
    # the lit flank of the rope lies between rope and arm: only that way it widens
    s,o,g=(gsr(q,1.1).clamp(0,1) for q in(s,O,g));r=gsr(torch.maximum(R,torch.maximum(grow(R,2),flank(R)*flank(torch.maximum(S,G)))*free*(1-s)*(1-g)),1.1).clamp(0,1);return w,A,s,o,g,r
def skin_in(i,skin,a):
    """inside the arm the skin is what the segmentation says: fingers, shaded side and lit rim are in, orange-lit sleeve is out. Elsewhere the caller's mask stays"""
    p=parts(i,a)
    if p is None:return skin
    w,A,s,o,g,r=p;k=_win(skin,w).reshape(s.shape);n=(k*(1-torch.maximum(g,r)))*(1-torch.maximum(s,o))+torch.maximum(s,o);return _put(skin,w,n.reshape(_win(skin,w).shape))
def keep(i,kp,a):
    """kp: factor by which the caller drops patches of skin (1 keeps, 0 drops). The hand on the rope and the bare skin in the hole of the sleeve are never dropped"""
    p=parts(i,a)
    if p is None or kp is None:return kp
    w,A,s,o,g,r=p;k=_win(kp,w).reshape(s.shape);return _put(kp,w,torch.maximum(k,torch.maximum(s,o)).reshape(_win(kp,w).shape))
def rope_mask(i,mr,a):
    """the dark rope grade keeps to the rope: it no longer cuts a black wedge out of the heel of the hand, nor paints the edge of the sleeve and the gap beside it.
    It overlaps skin and cloth by two pixels (TOUCH): contact shadow, and no line of bright fibres between them"""
    p=parts(i,a)
    if p is None:return mr
    w,A,s,o,g,r=p;k=_win(mr,w).reshape(s.shape);h=A.shape[-2];fade=1-sm((torch.arange(h,device=a.device,dtype=torch.float32)[None,:,None]-520.)/80.)          # the masks end at y 620
    n=torch.maximum(k*(1-torch.maximum(torch.maximum(s,o),g))*gsr(grow(r,3),1.),r)*(1-torch.maximum(s,g)*(1-r));n=torch.maximum(n,Q['TOUCH']*gsr(grow((r>.5).float(),2),1.3).clamp(0,1)*A);near=gsr(grow(torch.maximum(torch.maximum(s,g),r),24),6.).clamp(0,1)*fade
    ye=torch.where((r[0]>.5).sum(1)>8)[0]                                         # the rope that goes behind the blurred rifle ends softly, not in a dark cap
    if i==139 and len(ye):n=n*(1-Q['TAIL']*sm((torch.arange(h,device=a.device,dtype=torch.float32)[None,:,None]-float(ye[-1])+26.)/30.))
    n=k*(1-near)+n*near;return _put(mr,w,n.reshape(_win(mr,w).shape))
def unkey(i,c,a,env=(.30,.62,1.0)):
    """the studio key on the left of hand and sleeve is clipped to flat yellow, so any grade of it ends in a flat band with an outline. Colour and level under it are continued from the arm beside it, the relief is taken from green (not clipped),
    and the light comes back as a soft cool wash that is strongest at the outline and runs out over the back of the hand; a little of the lantern stays"""
    p=parts(i,a)
    if p is None:return c
    w,A,s,o,g,r=p;x=_win(c,w).clamp(min=0);e=.004;L=torch.tensor(W3,device=c.device)[:,None,None];lum=lambda t:(t*L).sum(0,keepdim=True)
    gb=torch.log((x[1:2]+e)/(x[2:3]+e));out=x
    env=_win(env,w) if torch.is_tensor(env) and env.dim()==3 else torch.as_tensor(env,device=c.device,dtype=torch.float32).reshape(3,1,1);env=env/lum(env).clamp(min=1e-6)
    for m,t0,t1,wm,am,sf in((s,Q['S0'],Q['S1'],Q['WARM'],1.,1.),(g,Q['C0'],Q['C1'],Q['WARMC'],Q['CLOTH'],0.)):          # sf: smooth surface (skin)
        if float(m.sum())<200:continue
        K0=sm((gb-t0)/t1)*(sm((x[:1]-.20)/.22) if sf else sm((x[:1]-.03)/.06));K=K0*m;wd=lambda t,sg:(gsr(t*m,sg)/gsr(m,sg).clamp(min=.05)).clamp(0,1);kw=wd(K,Q['WIDE'])
        ok=m*A*(1-sm(torch.maximum(K,kw*.9)*3.));num=0;den=0                          # arm that the key does not reach
        for sg,wt in((8.,1.),(22.,.05),(60.,.002)):num=num+gsr(x*ok,sg)*wt;den=den+gsr(ok,sg)*wt
        base=num/den.clamp(min=1e-6);yb=lum(base);alb=(base/yb.clamp(min=1e-5))
        lg=torch.log(x[1:2]+.006);wA=m*A+1e-4;Kc=K0*wA;Kn=(1-K0)*wA+1e-5;Kb=K0 if sf else gsr(K0,1.6);tex=lg-Kb*gsr(lg*Kc,5.)/gsr(Kc,5.).clamp(min=1e-5)-(1-Kb)*gsr(lg*Kn,5.)/gsr(Kn,5.);tr=gsr(grow(K0,2)+grow(-K0,2),1.2)*sf;tex=(tex*(1-sm(tr*1.6))).clamp(-1.2+.9*sf,1.2-.5*sf)
        # where the key is clipped there is no relief left: grain and creases of the clean arm 20-80 px to the right go there, taken well clear of the edge of the key
        far=(gsr(grow(torch.maximum(K0,sm((gb-t0*.6)/.3)*sm((x[:1]-.12)/.1)*sf),7),1.5)<.05).float()*ok;q=3. if sf else 2.2;hf=(lg-gsr(lg*wA,q)/gsr(wA,q))*far;tx=torch.zeros_like(lg);tw=torch.zeros_like(lg);src=(gsr(grow(-far,2),1.)<-.8).float()
        for d in(20,30,42,56,72,90):v=F.pad(src,(0,d))[...,d:]*(1-tw);tx=tx+F.pad(hf,(0,d))[...,d:]*v;tw=tw+v
        if sf:kk=sm(gsr(grow(K0,4),2.)*2.2)
        else:dv=lg-gsr(lg*wA,2.)/gsr(wA,2.);flat=K0*(1-sm((gsr(dv*dv,3.).clamp(min=0).sqrt()-.05)/.08));fm=(flat>.5).float()*(gsr((flat>.5).float(),3.)>.6);kk=sm(gsr(grow(fm,6),2.)*1.8);nf=sm(gsr(grow(fm,9),2.5)*1.6)
        if not sf:
            nk=gsr(grow(K0,1),1.);tex=tex*(1-nk*(.25+.75*nf))+gsr(tex,.9)*nk*(.25+.75*nf)          # the plate has half its colour resolution: steps of two pixels in the yellow
            tex=torch.maximum(tex,-1.2+1.05*nf*sm(gsr(grow(K0,3),1.)*1.5))          # beside clipped cloth the half-lit pixels would come out black, as a dotted line
        tex=tex*(1-kk)+tx.clamp(-.13 if sf else -.35,.13 if sf else .35)*kk
        body=base*(1-Q['SINK']*kw)*torch.exp(tex*Q['TEX'])                               # the arm without the key, own relief, turning a little darker towards the outline
        amt=(.30*wd(K,Q['WIDE']*.6)+.95*wd(K,Q['WIDE']*1.9)).clamp(0,1);rel=torch.exp(tex*1.3).clamp(.25,2.6)          # the wash runs past the edge of the key, round the back of the hand
        cool=env*(Q['CS']+(1-Q['CS'])*alb);cool=cool/lum(cool).clamp(min=1e-5);hot=torch.tensor([1.75,.86,.34],device=c.device)[:,None,None];hot=hot/lum(hot)
        add=(cool*(1-wm)+hot*alb.clamp(.5,1.6)*wm)*yb*rel*amt**1.4*Q['COOL']*am
        if sf:                                                                    # fingers and shaded side: level and shadow of every pixel stay, the hue moves towards the back of the same hand
            w2=ok*sm((lum(x)-.02)/.03);mc=(x*w2).sum((1,2),keepdim=True)/w2.sum().clamp(min=1.);mc=mc/lum(mc).clamp(min=1e-5);lo=lum(out);out=out*(1-m*Q['HUE'])+lo*mc*m*Q['HUE']
        k=sm(torch.maximum(gsr(grow(K,3),1.8)*2.4,kw*1.6))*m;out=out*(1-Q['SINK']*kw*m)*(1-k)+body*k+add*m
    return _put(c,w,out)          # also under the empty pixels right outside the outline: later blurs must not find yellow there
def edge(i,act,bg):
    """the last pixels of the raised arm: no lighter line than what is on either side of it, and the colour of the forest right behind it over 5 px"""
    p=parts(i,act[3])
    if p is None:return act
    w,A,s,o,g,r=p;q=_win(act,w);al=q[3:].clamp(min=1e-3);x=q[:3]/al;L=torch.tensor(W3,device=act.device)[:,None,None];m=torch.maximum(s,g);inn=sm((gsr(A,2.2)-.86)/.12)*m
    ref=gsr(x*inn,4.)/gsr(inn,4.).clamp(min=.02);yr=(ref*L).sum(0,keepdim=True);yx=(x*L).sum(0,keepdim=True);ed=(1-sm((gsr(A,2.2)-.80)/.18))*m*sm(gsr(inn,4.)/.06);b=gsr(_win(bg,w),6.)
    lim=torch.minimum(yx,yr*1.10);y=x*(lim/yx.clamp(min=1e-6));y=y*(1-.18*ed)+b*.18*ed;n=x*(1-ed*Q['EDGE'])+y*ed*Q['EDGE']
    # light of the forest wraps from the left outline over the back of the hand: a wide falloff (no line), the relief of the skin stays in it
    B=gsr(torch.maximum(torch.maximum(s,g),r)*A,14.);gx=(F.pad(B,(0,8),mode='replicate')[...,8:]-F.pad(B,(8,0),mode='replicate')[...,:-8]);am=(gx/.45).clamp(0,1)*s;e=gsr(_win(bg,w),40.)+1e-5;e=e/(e*L).sum(0,keepdim=True);e=.5*e+.5*torch.tensor([.30,.62,1.],device=act.device)[:,None,None]/.579
    hs=s*A;yb=(gsr((n*L).sum(0,keepdim=True)*hs,7.)/gsr(hs,7.).clamp(min=.03));rl=((n*L).sum(0,keepdim=True)/yb.clamp(min=1e-5)).clamp(.5,1.6);n=n*(1-.5*am*Q['BLUE'])+e*yb*rl*am*Q['BLUE']*1.3;return _put(act,w,torch.cat([n*al,q[3:]]))
