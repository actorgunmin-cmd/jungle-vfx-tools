P=dict(EA=.36,ES=.36,WBC=(.50,.80,1.06),WBS=(.93,.80,.69),AMBADD=.70,SOFT=0.,RIM=.10,WRAP=.05,MOON=1.8,SIDE=2.0,FILL=.46,TINT=.78,TINTS=.10,KEYC=.86,FLAT=.62,SSAT=.80,ROLL=7.,NEUT=.64,KEEP=1.,KG=.64,KGS=1.5,KSAT=1.0,KSATC=.78,KSATG=.32,HLS=.35,BEAMK=4.,RIM2=.03,GSH=1.0,KGG=.62,CON=1.7,FLR=.07,FLG=1.2,WRAPS=1.0,KSZ=.5,WBSK=(1.0,.82,.70),AMBS=.75,HLM=.2,AIRS=.5,HF=1.0,CLIPS=1.,LIFT=1.1,GSHL=2.6,HAIRK=.6,HAMB=.35,HRIM=.6,HY3=.24,HFLAT=.8,HLIFT=.62,GIR=.9,GCRV=.6,GFLR=.75,GHB=1.6,CLSAT=.72,CLV=.82,GST=1.,CST=.85,CSTE=.75,GSTW=1.,CDW=10.,STN=1.,KGC=.36,CDS=.85,HBAND=.12,GDS=.75,LAN=.45,AIRA=.5,BLK=1.1,REDS=.55,GMID=.55,CDK=.08,EAR=.5,MEDGE=1.,HAIR2=1.,HY=.09,SKNEE=.4,GKNEE=3.0,EZY=60.,GTOP=0.,GBG=.4,FOS=.28,FOV=0.,FOT=.42,FOY=.5,SCAP=1.,SCM=.03,SCR=18.,SPK=.15,GCC=.35,GGAM=.9,GNT=1.15,GCON=.6,GDET=0.,CLR=(.93,1.,1.),FLD=.4,SKB=0.,GWA=.9,GWB=1.2,GWK=1.,GWC=(1.16,.97,.80),FOB=6.,SCN=.01,SCU=2.2,SCR2=40.,SKR=1.5,SKS=1.,SKL=4.,SKX=1.6,SKG=1.05,CKL=.8,CKT=.5,FOSH=.8,FOH=1.,FOHS=.55,FOHV=.12,XOW=((244,257),(295,298)),XOT=.45,XOK=.85,XOV=.4,HMG=.35,HMT=.6,HMS=.7,HMV=.55,FHK=1.12,FHS=.22,FOVH=.3)
for k_ in list(P):
    if k_ in os.environ:P[k_]=eval(os.environ[k_])
V4P=dict(V4=1.,V4HK=1.12,V4OR=.45,V4SAT=.9,V4R=300.,V4HS=1.5,V4HG=1.0,V4HA=.35,V4AS=1.3,V4TM=.30,V4TS=.80,V4T=.055,V4N=.7,V4YP=.12,V4C=.85,V4AA=.5,V4DE=.5)      # v4: skin lit again by the forest (see the block before the detail step)
for k_ in list(V4P):
    if k_ in os.environ:V4P[k_]=eval(os.environ[k_])
V3=lambda *x:T(x)[:,None,None]
LWc=T([.2126,.7152,.0722])[:,None,None]
def matte(a0_,key=False):
    """old roto: keyer veil off, half a pixel in, edge as wide as the lens blur of the plate. CorridorKey matte: used as it is (hair fuzz, fibres, motion blur)"""
    if key:return ((a0_-.006)/.985).clamp(0,1)
    a=((a0_-.10)/.88).clamp(0,1);return sm((gauss(a[None,None],1.0)[0,0]-.28)/.64)
_PC={}
def plate(i):
    """the actor: CorridorKey 2 cutout of the green plate when it exists (AE/third/ck, 16 bit straight, despilled), the old roto otherwise"""
    if i in _PC:return _PC[i]
    f=Path(os.environ.get('KEY_DIR',str(TH/'ck')))/f'{i:04d}.png'
    if f.exists() and not os.environ.get('OLDKEY'):
        v=T(cv.imread(str(f),-1).astype('f4')/65535).permute(2,0,1)[[2,1,0,3]];x=v[:3];x=torch.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4);pf=TH/'platef'/f'{i:04d}.png'
        if pf.exists() and not os.environ.get('CKEDGE'):
            # the key's own colour is bright and dithered in the last 6 px (a checkered light band on every outline): there the camera pixel is used, and the mixed pixels take the colour of the solid ones beside them
            a_=v[3];p_=T(cv.imread(str(pf)).astype('f4')/255).permute(2,0,1)[[2,1,0]];p_=torch.where(p_<.04045,p_/12.92,((p_+.055)/1.055)**2.4);p_=torch.stack([p_[0],torch.minimum(p_[1],torch.maximum(p_[0],p_[2])),p_[2]])
            cw=sm((gauss(a_[None,None],3.)[0]-.975)/.02);s_=sm(((-TF.max_pool2d(-a_[None,None],5,1,2))[0]-.90)/.09);e1=gauss((p_*s_)[None],2.)[0];w1=gauss(s_[None],2.)[0];e2=gauss((p_*s_)[None],7.)[0];w2=gauss(s_[None],7.)[0].clamp(min=1e-4);k1=sm(w1/.08)
            ext=(e1/w1.clamp(min=1e-4))*k1+(e2/w2)*(1-k1);xe=p_*s_+ext*(1-s_);x=x*cw+xe*(1-cw)
        r=(v[3],x,True)
    else:q=img('AE/stable/roto',i);r=(q[3].float()/255,lin(q[:3]),False)
    _PC.clear();_PC[i]=r;return r
YREF=float(os.environ.get('YREF','0.0236'))          # ring level of the plates this grade was set on; another background scales the actor by its own level
PT={}
def probe(i,bg,a):
    """what the background says around the actor: light from each side (blurred plate, looked up beside every pixel), ring level Ym, ring colour Cm, ring black Cb, fine contrast"""
    b=TF.avg_pool2d(bg[None],8);b=gauss(b,9.);hh,ww=b.shape[-2:]
    def sh(dx,dy):
        dx,dy=int(round(dx/8)),int(round(dy/8));q=TF.pad(b,(abs(dx),abs(dx),abs(dy),abs(dy)),mode='replicate');q=q[:,:,abs(dy)+dy:abs(dy)+dy+hh,abs(dx)+dx:abs(dx)+dx+ww];return TF.interpolate(q,size=(H,W),mode='bilinear',align_corners=False)[0]
    E=(sh(-260,0),sh(260,0),sh(0,-230),sh(0,230),sh(0,0))
    al=TF.avg_pool2d(a[None,None],8);ring=(gauss(al,22.)*(1-sm(gauss(al,3.)*3)))[0,0];ring=ring/ring.sum().clamp(min=1e-6)
    bl=TF.avg_pool2d(bg[None],8)[0];yl=(bl*LWc).sum(0);m=ring>ring.max()*.15;v=yl[m]
    if v.numel()<50:m=torch.ones_like(m);v=yl[m]
    q15=torch.quantile(v,.15);dk=m&(yl<=q15);Cb=bl[:,dk].mean(1);Cm=(bl*ring).sum((1,2));Ym=float((Cm*LWc[:,0,0]).sum());yf=(bg*LWc).sum(0,keepdim=True);hf=float(((yf-gauss(yf[None],1.6)[0]).abs()[0][::4,::4]*TF.interpolate(ring[None,None],size=(H//4,W//4),mode='bilinear')[0,0]).sum()/TF.interpolate(ring[None,None],size=(H//4,W//4),mode='bilinear').sum()/max(Ym,1e-5))
    S=dict(Ym=Ym,Cm=Cm.cpu().numpy().tolist(),Cb=Cb.cpu().numpy().tolist(),hf=hf);PT[i]=dict(S)
    t=PROBE.get(str(i),S) if PROBE else S                                    # smoothed over time when the table exists: no step from frame to frame
    return dict(E=E,Ym=t['Ym'],Cm=T(t['Cm'])[:,None,None],Cb=T(t['Cb'])[:,None,None],gain=(t['Ym']/YREF)**GAINP,hf=t['hf'])
import json
PROBE=json.load(open(TH/'probe.json')) if (TH/'probe.json').exists() and not os.environ.get('NOPROBE') else {}
GAINP=float(os.environ.get('GAINP','.8'))
_GP={}
def gunprox(j):
    """the neighbourhood of the rifle in frame j (the same colour test as in actor, before its component filter), cached; None outside the third-person cuts"""
    if j in _GP:return _GP[j]
    f=Path(os.environ.get('KEY_DIR',str(TH/'ck')))/f'{j:04d}.png'
    if not (0<=j<360) or not f.exists() or j>=int(os.environ.get('GUNEND','260')):return None
    v=T(cv.imread(str(f),-1).astype('f4')/65535).permute(2,0,1)[[2,1,0,3]];c=v[:3];c=torch.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4);a=v[3]
    R,G,B=c[0],c[1],c[2];lim=(R.clamp(min=1e-5)**.42*B.clamp(min=1e-5)**.58)*1.28;c=torch.stack([R,torch.minimum(G,torch.maximum(lim,R*.62)),B])
    ex,ey=trk[j,3:5];head=torch.exp(-(((xx-ex)/135)**2+((yy-ey-10)/165)**2)**1.6)
    lg0=torch.log(c+.004);rg0,gb0=lg0[0]-lg0[1],lg0[1]-lg0[2];y0_=(c*LWc).sum(0);ly0=torch.log(y0_+.004);tex0=gauss((ly0-gauss(ly0[None,None],2.)[0,0]).abs()[None,None],6.)[0,0]
    sk2=sm((rg0-gb0-.26)/.2)*sm((rg0-.12)/.18)*sm((y0_-.012)/.02)*sm((.10-tex0)/.035)*a;sk2=sm((gauss(sk2[None,None],5.)[0,0]-.30)/.3)
    org=sm((gb0-.30)/.3)*sm((rg0+gb0-.9)/.5)*a*(1-sk2);gry=sm((.16-(rg0-.09).abs())/.08)*sm((.16-(gb0-.09).abs())/.08)*sm((y0_-.006)/.01)*a*(1-sk2)
    gun=(torch.maximum(sm((gauss(org[None,None],22.)[0,0]-.16)/.22),sm((gauss(gry[None,None],10.)[0,0]-.45)/.25))*(1-sk2)*(1-sm(head*2.5)))[None]
    g=gauss(TF.max_pool2d(gun[None],161,1,80),12.)[0]
    for k in [k for k in _GP if abs(k-j)>6]:del _GP[k]
    _GP[j]=g;return g
def actor(i,axc,axl,bg,glowmap,u,v):
    a0_,c,ISK=plate(i);a=matte(a0_,ISK)
    # edge colour from the inside, so no screen residue is mixed into blurred borders
    s=sm((a0_-(.30 if ISK else .90))/(.45 if ISK else .09))[None];g3=gauss(s[None],3.)[0];g9=gauss(s[None],9.)[0];e3=gauss((c*s)[None],3.)[0]/g3.clamp(min=1e-3);e9=gauss((c*s)[None],9.)[0]/g9.clamp(min=1e-3);e=torch.where(g3>.08,e3,e9);w=(1-s)*sm(g9/.02);c=c*(1-w)+e*w
    R,G,B=c[0],c[1],c[2];lim=(R.clamp(min=1e-5)**.42*B.clamp(min=1e-5)**.58)*1.28;c=torch.stack([R,torch.minimum(G,torch.maximum(lim,R*.62)),B])
    ex,ey=trk[i,3:5];head=torch.exp(-(((xx-ex)/135)**2+((yy-ey-10)/165)**2)**1.6)
    hs=gauss(head[None,None],25)[0,0].clamp(0,1)*(0 if ISK else 1);a=a*(1-hs)+gauss(a[None,None],1.3)[0,0]*hs
    # cloth and gun through the same lens as the forest; face and eyes keep the plate detail
    y00=(c*LWc).sum(0,keepdim=True)                                                # the plate as shot: its detail under 2.5 px goes back on at the end, untouched
    lg0=torch.log(c+.004);rg0,gb0=lg0[0]-lg0[1],lg0[1]-lg0[2];y0_=(c*LWc).sum(0)
    ly0=torch.log(y0_+.004);tex0=gauss((ly0-gauss(ly0[None,None],2.)[0,0]).abs()[None,None],6.)[0,0]                           # skin is smooth; brown fur and embroidery have the same hue but twice the texture
    hb_=(sm((xx-850)/20.)*sm((1090-xx)/20.)*sm((yy-630)/20.)*sm((830-yy)/20.)) if i in (114,115) else 0.      # f114-115: the smeared hand on the grip is lit more orange than in the frames around it and fell just under the skin test (red-green minus green-blue .27 against .26), so it was taken for rifle metal and went black for one frame. The test is eased inside the box of the hand in these two frames only
    sk2=sm((rg0-gb0-.26+.16*hb_)/.2)*sm((rg0-.12)/.18)*sm((y0_-.012)/.02)*sm((.10-tex0)/.035)*a;sk2=sm((gauss(sk2[None,None],5.)[0,0]-.30)/.3)                  # skin: red over green much more than green over blue (orange-lit metal has both)
    org=sm((gb0-.30)/.3)*sm((rg0+gb0-.9)/.5)*a*(1-sk2);gry=sm((.16-(rg0-.09).abs())/.08)*sm((.16-(gb0-.09).abs())/.08)*sm((y0_-.006)/.01)*a*(1-sk2);gun=(torch.maximum(sm((gauss(org[None,None],22.)[0,0]-.16)/.22),sm((gauss(gry[None,None],10.)[0,0]-.45)/.25))*(1-sk2)*(1-sm(head*2.5)))[None]*(1. if i<int(os.environ.get('GUNEND','260')) else 0.)                # gun: the neighbourhood of orange-lit metal, dark faces included
    soft=(1-gauss(head[None,None],18)[0]*1.15).clamp(0,1)*(1-gun)*(1-.6*sk2[None]);c=(c*(1-soft)+gauss(c[None],P['SOFT'])[0]*soft) if P['SOFT']>0 else c
    y=(c*LWc).sum(0,keepdim=True);lg=torch.log(c+.004);rg,gb,rb=lg[0]-lg[1],lg[1]-lg[2],lg[0]-lg[2]
    # skin by its own hue, continuous (no islands, no thresholds that flip between frames)
    sp_=sm((rb-.30)/.30)*sm((y[0]-.012)/.03)*a;dens=gauss(sp_[None,None],11.)[0,0];bm=gauss((sm((-rb-.02)/.12)*sm((dens-.34)/.2)*sm(gauss(head[None,None],45.)[0,0]*6))[None,None],1.6)[0,0];bm=sm(bm*2.2)[None]
    wf=(sp_[None]*(1-bm));cf=gauss((c*wf)[None],11.)[0]/gauss(wf[None],11.)[0].clamp(min=.02);c=c*(1-bm)+cf*bm;y=(c*LWc).sum(0,keepdim=True);lg=torch.log(c+.004);rg,gb,rb=lg[0]-lg[1],lg[1]-lg[2],lg[0]-lg[2]
    # skin = the face only, as one closed smooth region (sheen, eyes, teeth, hairline inside it). Hands cannot be told from key-lit cloth by colour:
    # both go through the cloth path and keep a part of their own hue, so nothing flips between frames
    face=sm((gauss((sm((rb-.30)/.30)*sm((y[0]-.012)/.03)*a)[None,None],16.)[0,0]-.20)/.22)*sm(head*1.6)
    skin=torch.maximum(gauss(face[None,None],3.)[0,0],gauss(sk2[None,None],1.5)[0,0]).clamp(0,1)
    if not os.environ.get('SKALL'):                # skin is the head and the hands; orange-lit cloth has the same hue and was relit as skin (brown patches with hard edges)
        gpx_=gauss(TF.max_pool2d(gun[None],161,1,80),12.)[0]                  # where the rifle is: this frame and two frames either side (in a frame smeared by motion the rifle test finds nothing, and the hand on the grip was then shaded as cloth for that one frame)
        for j_ in (i-2,i-1,i+1,i+2):
            g_=gunprox(j_)
            if g_ is not None:gpx_=torch.maximum(gpx_,g_)
        if 219<=i<=241:gpx_=gpx_*sm((xx-580)/30.)                   # f219-241: the jacket left of the grip (x 470-575, y 800-890) is lit orange and sat inside the neighbourhood of the rifle, so it was kept as hand skin (orange patches). The hand is right of x 640 in all these frames (measured on v3_3p)
        hp0=torch.exp(-(((xx-ex)/150)**2+((yy-ey+20)/170)**2)**2.);pr0=torch.maximum(torch.maximum(sm(hp0*2.2),(gauss(TF.max_pool2d(sm((gauss(skin[None,None],11.)-.6)/.2),41,1,20),6.)[0,0]*gpx_[0]*(1. if i<260 else 0.)).clamp(0,1)),(sm((85-yy)/30) if 335<=i<=359 else sm((200-yy)/60)));skin=skin*gauss(pr0[None,None],4.)[0,0].clamp(0,1)     # f336-359: the raised hand is above y 50, and the orange-lit sleeve edge at y 100-160 was kept as skin by the top zone
        if i>=288 and P['SKB']>-900:skin=skin*sm((ey+float(np.interp(i,[288,295,297,300,321,326,334,345,359],[112,108,104,95,90,68,62,50,50]))+P['SKB']-yy)/18.)*sm((ex+float(np.interp(i,[288,298,304],[135,135,500]))-xx)/20.)   # head bowed: the collar fur under the chin is not skin
    hair2=gauss((sm(torch.exp(-(((xx-ex)/270)**2+((yy-ey-10)/250)**2)**1.6)*2.2)[None]*sm((P['HY']-gauss(y00[None],2.5)[0])/.06)*sm((ey+60-yy)/40)[None]*a[None])[None],6.)[0]*P['HAIR2']
    hair3=sm(torch.exp(-(((xx-ex)/270)**2+((yy-ey-10)/250)**2)**1.6)*2.2)[None]*sm((P['HY3']-gauss(y00[None],2.5)[0])/.08)*sm((ey+60-yy)/40)[None]*a[None]*(1-skin[None])*P['HAIR2'];hairU=(gauss(torch.maximum(torch.maximum((sm(head*2.2)*(1-skin)*sm((ey+70-yy)/40)*a)[None],hair2),hair3)[None],5.)[0]*a[None]).clamp(0,1)          # all of the hair, back of the head included (the tracked point sits on the face)
    if float(gun.max())>.5 and not os.environ.get('NOGCC'):
        import cv2 as _cv,numpy as _np;lb_=_cv.connectedComponentsWithStats((gun[0]>.3).cpu().numpy().astype('uint8'),connectivity=8);ar_=lb_[2][1:,4]
        if len(ar_)>1:kp_=torch.from_numpy(_np.isin(lb_[1],_np.where(ar_>=P['GCC']*ar_.max())[0]+1).astype('float32')).to(gun.device);gun=gun*(gauss(kp_[None,None],5.)[0,0]*2.).clamp(0,1)[None]      # an orange-lit sleeve far from the rifle is not gun metal: keep the rifle's own pieces only
    gun=gun*(1-hairU)                              # dark neutral hair outside the face ellipse was taken for gun metal: that was the black patch on the crown
    # the studio key is orange. In the forest the key is the moon: on cloth and metal it turns to white light, on skin it sinks to the fill level
    # true orange (key on grey metal, rope) goes fully to white light; red-brown (hands, key on navy) keeps a part of its hue
    wk=sm((rb-.12)/.75)*(P['NEUT']+(1-P['NEUT'])*sm((gb-.18)/.30));KP=P['KEEP'];wk=wk*(1-KP);cn=c*(1-wk)+y*wk;kw=gauss(sm((rb-.4)/.8)[None,None],5.)[0];cn=cn*(1-P['KEYC']*(1-KP)*kw);cn=y+(cn-y)*(1-(1-P['KSATC'])*KP*kw);go=gauss((sm((gb-.10)/.22)*sm((rb-.5)/.5))[None,None],3.)[0]*KP;yg=(cn*LWc).sum(0,keepdim=True);cn=yg+(cn-yg)*(1-(1-P['KSATG'])*go);go=torch.maximum(go,gun*sm((rb-.3)/.5)[None]);yk=(cn*LWc).sum(0,keepdim=True);cn=cn/(1+P['ROLL']*(1-.75*KP)*(1-.8*gun)*(yk-.04).clamp(min=0))
    # the warm key on cloth is a light, not a pixel colour: the orange is divided out of every warm cloth pixel (brown fibre stays brown, not orange paint)
    # and comes back through a low-frequency light map KL. Real red (embroidery) keeps its own colour
    cl_=((1-skin)*(1-gun[0])*a)[None];red_=(sm((rg-.90)/.25)*sm((.25-gb)/.2))[None];wS=P['STN']*cl_*(1-red_);kwp=sm((rb[None]-.25)/.6);ycn=(cn*LWc).sum(0,keepdim=True)
    alb=cn/(1+kwp*(V3(1.45,1.,.60)-1));alb=alb*ycn/(alb*LWc).sum(0,keepdim=True).clamp(min=1e-5);alb=ycn+(alb-ycn)*(1-.45*kwp);cn=cn*(1-wS)+alb*wS
    KL=(gauss((kw*cl_)[None],26.)[0]/gauss(cl_[None],26.)[0].clamp(min=.02)).clamp(0,1)
    # face: the key is a smooth light map, not a per-pixel mask. Its colour is divided out (skin stays brown, eyes and teeth stay white),
    # then the large light-and-shade of the studio is pressed to one fill level, wrinkles and eyes keep their contrast
    w_=sm((rb-.30)/.30)*a;kx=sm((rb-.92)/.62);kxs=(gauss((kx*w_)[None,None],14.)[0]/gauss(w_[None,None],14.)[0].clamp(min=.02)).clamp(0,1)
    cs=c/(1+kxs*(1-KP)*(V3(1.42,1.,.55)-1));ys=(cs*LWc).sum(0,keepdim=True);fm=(skin*a)[None]
    Ls=gauss((ys*fm)[None],16.)[0]/gauss(fm[None],16.)[0].clamp(min=.02);cs=cs*(.105/Ls.clamp(min=.03))**(P['FLAT']*(1-KP));ys=(cs*LWc).sum(0,keepdim=True);cs=cs/(1+2.4*(1-.6*KP)*(ys-.13).clamp(min=0))
    l2=torch.log(cs+.004);m2=l2.mean(0,keepdim=True);x2=(l2[0:1]-l2[2:3]-.80).clamp(min=0)*(1-KP);cs=(torch.exp(m2+(l2-m2)*((P['SSAT']*(1-KP)+P['KSAT']*KP)/(1+1.3*x2)))-.004).clamp(min=0)     # what is left of the orange in the hottest sweat: continuous, no edge
    cs=torch.cat([cs[:2],torch.minimum(cs[2:],cs[:1]*.95)]) if KP<.5 else cs
    if KP>.5:
        ys=(cs*LWc).sum(0,keepdim=True);yb_=gauss((ys*fm)[None],14.)[0]/gauss(fm[None],14.)[0].clamp(min=.02);ex_=(ys-yb_*1.2).clamp(min=0);cs=cs*(1-P['HLS']*ex_/ys.clamp(min=1e-4));hk=sm(ex_/.05)
        ys=(cs*LWc).sum(0,keepdim=True);cs=ys*V3(1.12,.98,.86)*hk*P['HLM']+cs*(1-P['HLM']*hk);ys=(cs*LWc).sum(0,keepdim=True);cs=cs/(1+1.3*(ys-.11).clamp(min=0))                                                                                  # studio kicker sheen is not bluer than the skin under it
    if os.environ.get('DBG'):
        d=TH/'dbg';d.mkdir(exist_ok=True);x0=int(min(max(ex-200,0),1520));y0=int(min(max(ey-190,0),700));cr=lambda t:(t[...,y0:y0+380,x0:x0+400].clamp(0,1)**.4545*255).byte().cpu().numpy()
        cv.imwrite(str(d/f'{i:04d}_kx.png'),np.hstack([cr(kx),cr(skin),cr(wk),cr(ys[0]*4),cr(y[0]*2)]));cv.imwrite(str(d/f'{i:04d}_cs.png'),np.hstack([cr(c*2).transpose(1,2,0)[:,:,::-1],cr(cs*4).transpose(1,2,0)[:,:,::-1],cr(cn*4).transpose(1,2,0)[:,:,::-1]]))
    # ---- surface normals of the plate (MoGe-2, AE/third/normals). x right, y down, z toward the lens. Without a file: soft volume from the matte
    nf=TH/'normals'/f'{i:04d}.npz'
    dz=torch.full_like(xx,ACT_D)
    if nf.exists():
        Z_=np.load(nf);dd=TF.interpolate(T(np.nan_to_num(Z_['d'].astype('f4'),nan=0,posinf=0))[None,None],size=(H,W),mode='bilinear',align_corners=False)[0,0];mk_=(a>.6)&(dd>0)
        if int(mk_.sum())>500:md=dd[mk_].median();dz=torch.where(dd>0,ACT_D*dd/md,torch.full_like(dd,ACT_D)).clamp(ACT_D-.45,ACT_D+.45);dz=gauss(dz[None,None],2.5)[0,0]      # relief of the body in metres around the card
        nn=T(Z_['n'].astype('f4')/127).permute(2,0,1)[None];nn=gauss(nn,1.2);N=TF.interpolate(nn,size=(H,W),mode='bilinear',align_corners=False)[0]*V3(1,1,-1);N=N/N.norm(dim=0,keepdim=True).clamp(min=1e-3)
    else:N=shape(a)
    # ---- the light is read from the forest that is behind him in this frame: what lies to his right lights his right side, and so on.
    # Nothing here is tied to one background: black, level, colour and direction all come from the plate that was put in
    S=probe(i,bg,a);El,Er,Eu,Ed,Ec=S['E'];Ym=S['Ym'];Cm=S['Cm'];Cb=S['Cb']
    wd=lambda L,w=.35:((N[0]*L[0]+N[1]*L[1]+N[2]*L[2]+w)/(1+w)).clamp(min=0)
    RY=rays(i);Pa=CAMO[:,None,None]+RY[0]*dz;Rw=RY[1]
    def ncv(d):c_=Rw.T@d;return (float(c_[0]),float(-c_[1]),float(c_[2]))             # world direction -> the axes of the normals (x right, y down, z to the lens)
    AO=shS=shM=ka=torch.zeros_like(xx);SD=scened(i) if not BGW else None;hm_=gauss(head[None,None],12.)[0].clamp(0,1);y1_=(c*LWc).sum(0,keepdim=True);rimk=torch.ones_like(y1_)
    if SHON:
        AO=sm((dz-gauss(dz[None,None],9.)[0,0]-.006)/.03)*a                                                                  # d. creases and contact lines: where the surface lies deeper than what is around it
        shS=gauss(sss(RY,dz,a,Ldir=SOFTD,reach=.45)[None,None],2.5)[0,0];shM=gauss(sss(RY,dz,a,Ldir=MOOND,reach=.6)[None,None],1.5)[0,0]     # c. his own body between a surface and the sky light / the moon
        if SD is not None:
            lfm=sm((ACT_D-.12-SD)/.1)                                                                                         # a. leaves nearer to the lens than he is, on the lamp side: their shadow falls on him and moves when they move
            if float(lfm.mean())>.002:ka=cast(RY,pyr(lfm),dz,Lpos=KEYP,size=P['KSZ'],card=float(SD[lfm>.5].median()))*a
    LMOON=ncv(-MOOND);LKEY=ncv((KEYP-T([0.,.05,0.]))/(KEYP-T([0.,.05,0.])).norm())
    g1,g2=lspace(Pa,MOOND);leaf=gobo(g1,g2,i,1,3360.,1.6);beam=gauss(shafts(u,v,i)[None],7)[0,0]                                       # leaf shadows fall along the moonlight and bend over the body
    ga1,ga2=lspace(Pa,T(LAMP['AmberKey']['d']));gk_=gobo(ga1,ga2,22*np.sin(i*2*np.pi/52)+10*np.sin(i*2*np.pi/23+1.3),2,2400.,1.1);shim=(.70+.60*sm((gk_-.30)/.4)) if RLON else 1.;shim=shim*(1-.7*ka)                              # the amber key comes through leaves: it wavers a little
    move=(.22+1.15*leaf)*(1-.30*sm((yy-760)/300.))+.9*beam
    if not RLON:move=torch.ones_like(move);beam=beam*0
    moon=(V3(.34,.68,1.0)/.565*Ym*P['MOON']*wd(LMOON,.15)[None]*move+V3(.34,.68,1.0)/.565*Ym*P['BEAMK']*beam*wd(LMOON,.5)[None])*(1-.8*shM)
    ew_=(1-P['MEDGE'])+P['MEDGE']*sm((gauss(a[None,None],5.)[0]-.58)/.40)       # the normals of the last pixels before the outline tilt to the sky and catch the whole moon: a light band (+8 L* on the crown); the moon fades in over 6 px
    side_=Er*wd((.83,0,-.55))[None]+El*wd((-.83,0,-.55))[None];ys_=(side_*LWc).sum(0,keepdim=True);yk2=P['SKNEE']*Ym;side_=side_*(torch.where(ys_>yk2,yk2+(ys_-yk2)/(1+(ys_-yk2)/yk2),ys_)/ys_.clamp(min=1e-6));irr=(side_*P['SIDE']+Eu*wd((0,-.85,-.5))[None]*(.55+.6*move)*(1-.7*shS)+Ed*wd((0,.92,-.38))[None]*.8+moon*ew_+(Cm*.55+Ec*.45)*wd((0,0,1.),.7)[None]*P['FILL'])/Ym
    kkc=(KP*gauss(kw[None],6.)[0]).clamp(0,1);kks=(KP*gauss(kxs[None],16.)[0]).clamp(0,1);fr=(1-N[2].clamp(0,1))**2*(1-.5*head)*(1-hairU[0]*(1-((1-gauss(a[None,None],4.)[0,0])*2.2).clamp(0,1)*P['HRIM']))*(1+.8*KP*N[0].clamp(min=0))*(1. if RLON else 0.)*(1-.85*(kkc*(1-skin)+kks*skin)[0])*rimk[0];sy_=(side_*LWc).sum(0,keepdim=True)/Ym
    if not RLON:irr=((irr*a).sum((1,2),keepdim=True)/a.sum().clamp(min=1)).expand_as(irr)                                                # relight off: one flat grade, no direction
    irr=irr+(side_*(.35+1.1*sy_.clamp(max=2.5))+(moon+Eu*wd((0,-.85,-.5))[None])*.5)/Ym*fr[None]*P['RIM']                                 # rim: strong where the forest beside that edge is bright, none where it is dark                                  # grazing surfaces take more of the back light: the rim follows the real folds
    hairm=hairU;band_=((1-gauss(a[None,None],4.)[0])*2.2).clamp(0,1);irr=irr*(1-.55*AO)          # hair: dark brown / black as shot; the moon only in the 6-10 px inside the outline
    if RLON:im_=(irr*a).sum((1,2),keepdim=True)/a.sum().clamp(min=1);irr=im_+(irr-im_)*P['CON'];fl_=.20*im_;irr=.5*((irr+fl_)+torch.sqrt((irr-fl_)**2+(.18*im_)**2))+im_*.12                                   # same amount of forest light as the flat grade, spread by direction: lit sides brighter, turned-away sides darker
    irr=irr*(1-(1-P['HAIRK'])*hairm*(1-P['HBAND']*band_))          # hair after the contrast step: it is dark, not cut to black
    iy=(irr*LWc).sum(0,keepdim=True);ic=iy+(irr-iy)*P['TINT']*(1-.6*hairm)*(1-.55*kwp*wS);isk=iy+(irr-iy)*P['TINTS'];isk=gauss((isk*a[None])[None],6.)[0]/gauss(a[None,None],6.)[0].clamp(min=.05)
    hd_=sm((rb-.45)/.4)*(1-sm((gb-.18)/.30))*.8                                                                                           # hands and other red-brown take less of the tint, a little lower
    hd_=hd_*(1-KP);g_=P['EA']*S['gain'];tc_=(irr/iy.clamp(min=1e-4)).clamp(0,3.);gl_=P['KGG']*shim*(kkc+(1-kkc)*(.40+.60*tc_)*.78*P['GSH']*(.7+.3*(iy/iy.mean().clamp(min=1e-3)).clamp(.5,1.6)));kkc2=torch.maximum(kkc*(1-wS)+KL*KP*wS,red_*cl_);cloth=cn*g_*(((ic*(1-hd_)+(iy+(irr-iy)*.38)*.8*hd_)*(1-kkc2)+(P['KG']*(1-wS)+P['KGC']*wS)*shim*kkc2*(1+(V3(1.07,1.,.92)-1)*wS))*(1-gun)+gl_*gun);wbs=V3(*P['WBS'])*(1-KP)+V3(*P['WBSK'])*KP
    ygc=(cn*LWc).sum(0,keepdim=True);ygm=(ygc*gun).sum()/gun.sum().clamp(min=1.);cloth=cloth*((ygc/ygm.clamp(min=1e-4)).clamp(.12,5.)**P['GCON']*gun+(1-gun))        # gun: dark metal with bright edges, not one apricot level
    yg_=(cloth*LWc).sum(0,keepdim=True);gt_=P['GSHL']*(yg_*gun).sum()/gun.sum().clamp(min=1.);ex_g=(yg_-gt_).clamp(min=0);cloth=cloth*(1-gun+gun*(gt_+ex_g/(1+ex_g/gt_.clamp(min=1e-4)))/yg_.clamp(min=gt_).clamp(min=1e-6))       # gun highlights roll off above 1.5x its own mean: no chalky patches
    yg_=(cloth*LWc).sum(0,keepdim=True);cloth=cloth*((yg_/gauss(yg_[None],3.)[0].clamp(min=1e-5)).clamp(.3,3.)**P['GDET']*gun+(1-gun))*(1-(1-V3(*P['CLR']))*(1-kkc)*(1-gun))
    sk=cs*P['ES']*S['gain']*(wbs*(.45+.55*isk/isk.mean().clamp(min=1e-3)*.9)*(1-kks)+P['KGS']*shim*kks)
    # neck and ear in the studio kicker lie outside the face region and would turn to blue paint: next to the face, lit skin keeps a skin hue
    nz=(sm((gauss(face[None,None],14.)[0,0]-.08)/.2)*sm((y[0]-.022)/.03)*(1-skin))[None];cy=(cloth*LWc).sum(0,keepdim=True);cloth=cloth*(1-.8*nz)+cy*V3(1.12,.96,.84)*.8*nz
    out=cloth*(1-skin)+sk*skin
    # ambient of the forest in the shadows: his blacks sit on the blacks measured around him
    occ=sm(gauss(y[None],6)[0]/.03)*.6+.4
    kk_=(kkc*(1-skin)+kks*skin);out=out+Cb*P['AMBADD']*occ*(1-P['HAMB']*hairm)*(1-P['AMBS']*skin)*(1-.7*kk_)+V3(.0016,.0011,.0010)*skin*S['gain']
    yk=(cn*LWc).sum(0,keepdim=True);fab=yk/(1+3.2*yk);albc=(V3(.9,1.,1.05)*(1-skin)+V3(1.5,.86,.68)*skin)*(.018+.42*fab)
    # forest behind him wraps into the last pixels of the contour
    inner=((1-gauss(a[None,None],P['WRAPS'])[0,0])*1.5).clamp(0,1)*a;out=out+gauss(bg[None],10)[0]*inner[None]*rimk*P['WRAP']*(0. if os.environ.get('NOLW') else 1.);L={'m_wrap':inner}
    if os.environ.get('NOLW'):P['RIM2']=0.             # light wrap: the brightness right behind the contour bleeds 2-3 px inward; nothing in front of dark forest
    # rim of the forest: the few pixels inside the contour take the light of what is right behind that edge. Bright forest (falls, shafts, glowing plants): clear cyan rim; dark forest: none
    if RLON:
        bgb=gauss(bg[None],14.)[0];by_=(bgb*LWc).sum(0,keepdim=True)/Ym;ed_=((1-gauss(a[None,None],1.6)[0])*1.6).clamp(0,1)*a[None]
        out=out+bgb*ed_*rimk*P['RIM2']*(by_.clamp(max=4.)**1.3)*(.35+.65*fab/fab.mean().clamp(min=1e-4)).clamp(max=2.)*(1-.6*(kkc*(1-skin)+kks*skin))
    out=out+albc*glowmap*2.6
    if BGW and P['LAN']>0:          # the orange flower lanterns of the new plate (plate px 2020,480, about 7 m): a soft warm back light from wherever they are in this frame; colour on skin, brightness only on cloth
        u_=np.linalg.solve(HW[i],np.array([2020.,480.,1.]));sx_,sy_=float(u_[0]/u_[2]),float(u_[1]/u_[2]);r_=RY[0][:,H//2,W//2]+(RY[0][:,H//2,W//2+1]-RY[0][:,H//2,W//2])*(sx_-W//2)+(RY[0][:,H//2+1,W//2]-RY[0][:,H//2,W//2])*(sy_-H//2)
        Pl2=CAMO+r_*7.;gl=plamp(Pa,N,Rw,Pl2,2.2,.5)*sm((gauss(a[None,None],6.)[0,0]-.78)/.2)*(1-.9*sm(head*2.2))*(1-gun[0]);out=out+albc*gl*(V3(1.,.50,.18)*skin+V3(.62,.55,.50)*(1-skin))*P['LAN'];L['lan']=gl
    if RLON and axc is not None and axl>0:
        g=point(N,axc[0],axc[1],55.+.2*axc[2],.75*axc[2]+30,.05)*axl;Pl_=CAMO+RY[0][:,int(min(max(axc[1],0),H-1)),int(min(max(axc[0],0),W-1))]*(ACT_D-.14);sA=gauss(sss(RY,dz,a,Lpos=Pl_,reach=1.2)[None,None],2.)[0,0] if SHON else 0;L['m_e_axolight']=sA*a;g=g*(1-.35*skin)*(1-.85*sA);out=out+albc*g*V3(.14,1.05,.62)*2.2;L['axo']=g
    k=flick2(i,True) if RLON else 0
    if k>0:
        D=DIR[i];m=XY[i]+np.array([D[0],-D[1]])*30;mx_,my_=int(min(max(m[0],0),W-1)),int(min(max(m[1],0),H-1));bx_,by_2=int(min(max(XY[i][0]-D[0]*25,0),W-1)),int(min(max(XY[i][1]+D[1]*25,0),H-1));wn_=(slice(max(by_2-45,0),by_2+45),slice(max(bx_-45,0),bx_+45));mk2=a[wn_]>.5;dm_=float(dz[wn_][mk2].median()) if int(mk2.sum())>40 else ACT_D-.3;out_=max(0.,-m[0],m[0]-(W-1),-m[1],m[1]-(H-1));Pm_=CAMO+ray1(RY,m[0],m[1])*(dm_-.06*max(0,D[2])-out_*dm_/RY[2]*D[2]/max((D[0]**2+D[1]**2)**.5,.2));sF=gauss(sss(RY,dz,a,Lpos=Pm_,reach=1.6,steps=20,bias=.05)[None,None],2.)[0,0] if SHON else 0;L['m_f_flash']=sF*a;L['Pm']=Pm_;g=plamp(Pa,N,Rw,Pm_,P['FLR'],-.25)*sm((P['FLD']-(Pa-Pm_[:,None,None]).norm(dim=0))/(.6*P['FLD']))*k*(1-.9*sF)*P['FLG'];L['m_f_light']=g*a;inner=torch.exp(-((xx-XY[i][0])**2+(yy-XY[i][1])**2)/30.**2)*k;out=out+albc*(g*2.6+inner*.9)*V3(1.3,.075,.42);L['flash']=g
    # the air between lens and body: same haze as the depth he hangs in
    amb=gauss(bg[None],110)[0];k=AIRK*P['AIRA']*(1-.7*gun[0])*(.75+.5*leaf)*(1-.20*head)*(1+1.5*(dz-ACT_D)).clamp(.5,1.7)*(1-P['AIRS']*skin)*(1-.5*hairm[0]);out=out*(1-k)+(amb*.6+Cm*.4)*k
    ya_=float(((out*LWc).sum(0)*a).sum()/a.sum().clamp(min=1));lf_=min(1.3,max(1.,P['LIFT']*Ym/max(ya_,1e-5)))**.8;out=out*lf_;L['lift']=lf_
    yq0=(out*LWc).sum(0);sel=yq0[a>.9]
    if sel.numel()>500:
        sel=sel[::max(1,sel.numel()//200000)];p3=float(torch.quantile(sel,.04));tb=float((Cb.reshape(3)*LWc.reshape(3)).sum())*P['BLK']
        if p3>tb:tb=max(tb,.55*p3);d_=p3-tb;ya2=float(sel.mean());y_=yq0[None].clamp(min=1e-6);yn_=torch.where(y_>=p3,y_-d_,tb*(y_/p3)**(p3/tb));out=out*torch.maximum(yn_/y_,torch.full_like(y_,.4))*min(1.1,ya2/max(ya2-d_,1e-5))       # his darkest 4 % sat above the forest's black beside him: a veil. It comes off, the mean stays
        L['blk']=(p3,tb)
    _cb=[int(v) for v in os.environ['DBGC'].split(',')] if os.environ.get('DBGC') else None;_c=(lambda n,t:print('DBGC',n,[round(float(v),4) for v in t[:,_cb[1]:_cb[3],_cb[0]:_cb[2]].mean((1,2))])) if _cb else (lambda n,t:None);_c('relit',out)
    yh_=(out*LWc).sum(0,keepdim=True);wh_=hairU*sm((gauss(a[None,None],3.)[0]-.6)/.3);lh_=gauss((yh_*wh_)[None],9.)[0]/gauss(wh_[None],9.)[0].clamp(min=.02);th_=(yh_*wh_).sum()/wh_.sum().clamp(min=1.);out=out*(1-hairU)+out*((th_/lh_.clamp(min=1e-6)).clamp(.3,5.)**P['HFLAT'])*P['HLIFT']*hairU
    yq=(out*LWc).sum(0,keepdim=True);hp_=torch.exp(-(((xx-ex)/150)**2+((yy-ey+20)/170)**2)**2.);prior=torch.maximum(torch.maximum(sm(hp_*2.2)[None],(gauss(TF.max_pool2d(sm((gauss(skin[None,None],11.)-.6)/.2),41,1,20),6.)[0]*gpx_*(1. if i<260 else 0.)).clamp(0,1)),(sm((200-yy)/60))[None]);clq=(a[None]*(1-gun)*(1-skin*prior)).clamp(0,1);rp_=red_*sm((.5-gauss(red_[None],8.)[0])/.2);ez_=sm((ey+P['EZY']-yy)/40.);wq=(clq*(1-rp_)*(1-sm(hp_*2.2)[None]*sm((.09-tex0)/.03)[None]*(1-skin)*ez_[None])*sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)+.05)/.3)*P['CDS']).clamp(0,1);out0_=out
    if os.environ.get('DBGQ'):
        _w=lambda n,t:cv.imwrite(f'E:/GreenScreen_3D/AE/third/dbgq/{i:04d}_{n}.png',(t.reshape(H,W).clamp(0,1)*255).byte().cpu().numpy())
        _w('hairU',hairU);_w('yh',yh_*8);_w('lh',lh_*8);_w('yq',yq*8);_w('kkc',kkc);print('th',float(th_),flush=True);_w('hairm',hairm);_w('hair2',hair2);_w('head',sm(head*2.2));_w('y00',y00*4);_w('tex0',tex0*6);_w('wq',wq);_w('prior',prior);_w('skin',skin);_w('gun',gun);_w('clq',clq);_w('rp',rp_);_w('rb',sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)+.05)/.3))
    _c('prepost',out);_c('wq',wq.expand(3,-1,-1));_c('plate',c0 if 'c0' in dir() else out)
    we_=(sm(hp_*2.2)*(1-skin)*sm((.09-tex0)/.03)*sm((rb-.25)/.2)*a*ez_)[None]*P['EAR'];wn_=(clq*(1-wq)*(1-rp_)).clamp(0,1);cr_=gauss((out*wn_)[None],30.)[0]/gauss((yq*wn_)[None],30.)[0].clamp(min=1e-6);cg_=(out*wn_).sum((1,2),keepdim=True)/(yq*wn_).sum().clamp(min=1e-6);kc_=sm(gauss(wn_[None],30.)[0]/.05);cr_=cr_*kc_+cg_*(1-kc_);wqs=((gauss(wq[None],P['CDW'])[0]*1.7).clamp(0,1)*clq*(1-rp_)).clamp(0,1);out=out*(1-wqs)+yq*cr_*(1-P['CDK'])*wqs;yq=(out*LWc).sum(0,keepdim=True);cv_=(clq*(1-rp_)*(1-hairU)).clamp(0,1);out=out*(1-cv_)+(yq+(out-yq)*P['CLSAT'])*P['CLV']*cv_;yq=(out*LWc).sum(0,keepdim=True);cp_=gauss(y00[None],1.)[0];b0_=(torch.exp(lg0[2])-.004).clamp(min=0).reshape(1,H,W);rb0_=(lg0[0]-lg0[2]).reshape(1,H,W);nw_=cv_*sm((.3-rb0_)/.3);kb_=(cp_*nw_).sum()/(b0_*nw_).sum().clamp(min=1e-6);kw_=sm((rb0_-P['CKT'])/.6)*P['CKL']*(1. if float(nw_.sum())>500 else 0.);cp_=cp_*(1-kw_)+torch.minimum(cp_,gauss(b0_[None],1.)[0]*kb_)*kw_;cs_=cv_.sum().clamp(min=1.);cl2_=(cp_/((cp_*cv_).sum()/cs_).clamp(min=1e-5)).clamp(.08,8.)**P['CSTE'];cl2_=cl2_/((cl2_*cv_).sum()/cs_).clamp(min=1e-5);cy_=(yq*cv_).sum()/cs_;out=out*(1-cv_)+out*((cy_*cl2_/yq.clamp(min=1e-6)).clamp(.12,8.)**P['CST'])*cv_;yq=(out*LWc).sum(0,keepdim=True);out=out*(1-we_)+yq*V3(1.30,.90,.74)*we_;rr_=(rp_*cl_).clamp(0,1);out=out*(1-rr_)+(yq+(out-yq)*P['REDS'])*.9*rr_;mg_=sm(((torch.minimum(out[0:1],out[2:3])-out[1:2])/(out.sum(0,keepdim=True)+1e-6)-.015)/.08);wq2=((clq*(1-red_)+gun).clamp(0,1)*mg_*.85);out=out*(1-wq2)+yq*V3(.90,1.,1.12)*wq2;wg=(gun*P['GDS']).clamp(0,1);ygm2=(yq*gun).sum()/gun.sum().clamp(min=1.);out=out*(1-gun)+out*(P['GMID']+(1-P['GMID'])*sm((yq/ygm2.clamp(min=1e-5)-1.6)/2.4))*gun;yq=(out*LWc).sum(0,keepdim=True);gp_=gauss(y00[None],1.)[0];gs_=gun.sum().clamp(min=1.);rl_=(gp_/((gp_*gun).sum()/gs_).clamp(min=1e-5)).clamp(.12,7.)**P['GST'];rl_=rl_*(gauss(iy[None],1.5)[0]/((iy*gun).sum()/gs_).clamp(min=1e-6)).clamp(.3,3.2)**P['GIR'];rl_=rl_/((rl_*gun).sum()/gs_).clamp(min=1e-5);gy_=(yq*gun).sum()/gs_;gw_=(gun*P['GSTW']).clamp(0,1);gq_=rl_[gun>.6];gq_=float(torch.quantile(gq_[::max(1,gq_.numel()//100000)],.88)) if gq_.numel()>200 else 1e9;nh_=sm((gp_/gauss(gp_[None],6.)[0].clamp(min=1e-5)-P['GNT'])/.35)*sm((rl_/gq_-.5)/.5);out=out*(1-gw_)+out*(gy_*rl_/yq.clamp(min=1e-6)).clamp(.15,6.)*(1+P['GHB']*nh_)*gw_;yq=(out*LWc).sum(0,keepdim=True);gm_=yq[gun>.6];gm_=float(torch.quantile(gm_[::max(1,gm_.numel()//100000)],.5)) if gm_.numel()>200 else 1.;out=out*(1-gun)+out*((yq/max(gm_,1e-6)).clamp(min=1.)**((P['GGAM']-1.)*(1-nh_)))*gun;yq=(out*LWc).sum(0,keepdim=True);g7_=yq[gun>.6];g7_=float(torch.quantile(g7_[::max(1,g7_.numel()//100000)],.70)) if g7_.numel()>200 else 1e9;out=out*(1-gun)+out*(1-P['GTOP']*sm((yq/max(g7_,1e-6)-1.)/.5)*(1-nh_))*gun;yq=(out*LWc).sum(0,keepdim=True);g9_=yq[gun>.6];g9_=float(torch.quantile(g9_[::max(1,g9_.numel()//100000)],.92)) if g9_.numel()>200 else 1.;out=out*(1-gun)+out*((yq/g9_).clamp(max=1.)**P['GCRV']).clamp(min=P['GFLR'])*gun;yq=(out*LWc).sum(0,keepdim=True);yk_=P['GKNEE']*Ym;ygk=torch.where(yq>yk_,yk_+(yq-yk_)/(1+(yq-yk_)/yk_),yq);out=out*(1-gun)+out*(ygk/yq.clamp(min=1e-6))*gun;yq=(out*LWc).sum(0,keepdim=True);gh_=torch.maximum(sm((yq/gy_.clamp(min=1e-5)-1.8)/2.5)*.55,sm((yq/gy_.clamp(min=1e-5)-P['GWA'])/P['GWB'])*sm((rb0_-.5)/.6)*P['GWK']);gt3_=V3(.84,1.,1.10)*(1-P['GBG'])+(Cm/(Cm*LWc).sum().clamp(min=1e-6))*P['GBG'];out=out*(1-wg)+yq*(gt3_*(1-gh_)+V3(*P['GWC'])*gh_)*wg;yq=(out*LWc).sum(0,keepdim=True);fo_=(torch.maximum(skin.reshape(1,H,W),hairU.reshape(1,H,W))*a.reshape(1,H,W)*sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)-P['FOT'])/.25)*torch.maximum(sm((yq/Ym-P['FOY'])/.6),((1-sm(hp_*2.2))*sm((yy-240)/40.)).reshape(1,H,W)*P['FOH'])).clamp(0,1);fo_=(gauss(fo_[None],P['FOB'])[0]*torch.maximum(skin.reshape(1,H,W),hairU.reshape(1,H,W))*a.reshape(1,H,W)).clamp(0,1);tz_=(sm((260-yy)/60)*(1-sm(hp_*2.2))).reshape(1,H,W)*(1. if i>=300 else 0.);hz_=((1-sm(hp_*2.2))*sm((yy-240)/40.)).reshape(1,H,W)*(1-tz_);fs_=P['FOS']+(P['FOSH']-P['FOS'])*tz_+(P['FOHS']-P['FOS'])*hz_;fv_=P['FOV']+(P['FOVH']-P['FOV'])*tz_+(P['FOHV']-P['FOV'])*hz_;xw_=max([max(0.,min(1.,(i-a_+2)/2.,(b_-i+2)/2.)) for a_,b_ in P['XOW']]);xo_=sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)-P['XOT'])/.15)*xw_;out=out*(1-fo_)+(yq+(out-yq)*(1-fs_))*(1-fv_)*fo_
    if xw_>0:                                          # f244-257 hairline band, f295-298 forehead: the stage lamp left a strong orange band. Not desaturated (that turns grey): its colour is replaced by the colour of his own skin outside the band and it is dimmed
        y2_=(out*LWc).sum(0,keepdim=True);wk_=(skin.reshape(1,H,W)*a.reshape(1,H,W)*(1-fo_)).clamp(0,1);cs_=(out*wk_).sum((1,2),keepdim=True)/(y2_*wk_).sum().clamp(min=1e-6);x2_=(gauss((xo_*fo_)[None],3.)[0]*P['XOK']).clamp(0,1);out=out*(1-x2_)+y2_*cs_*(1-P['XOV'])*x2_
    if 17<=i<=71 or 286<=i<=306:                       # f20-47: the hand under the rifle stood out bright apricot beside a brown face. f288-299: a pale patch in the middle of the forehead. Both are measured against the median of his face in the same frame
        y2_=(out*LWc).sum(0,keepdim=True);hd_=sm(hp_*2.2).reshape(1,H,W);fk_=(skin.reshape(1,H,W)*a.reshape(1,H,W)*hd_).clamp(0,1);yv_=y2_[fk_>.6]
        if yv_.numel()>800:
            cf_=(out*fk_).sum((1,2),keepdim=True)/(y2_*fk_).sum().clamp(min=1e-6);yf_=float(torch.quantile(yv_[::max(1,yv_.numel()//100000)],.5))
            if i<=71:
                kwo_=max(0.,min(1.,(i-18)/2.,(49-i)/2.));kw_=max(0.,min(1.,(i-16)/2.,(73-i)/2.));hk_=(skin.reshape(1,H,W)*a.reshape(1,H,W)*(1-hd_)*sm((yy-240)/40.).reshape(1,H,W)).clamp(0,1);g_=(sm((yy-780)/50.)*sm((xx-960)/60.)).reshape(1,H,W);r_=(y2_/max(yf_,1e-6)).clamp(min=1e-4);w_=(sm((r_-1.)/.3)*hk_*kwo_).clamp(0,1);o1_=out*(1-w_)+yf_*r_**P['HMG']*cf_*w_;w_=(hk_*kw_).clamp(0,1);cm_=(out/y2_.clamp(min=1e-6))*(1-P['HMT'])+cf_*P['HMT'];cm_=cm_/(cm_*LWc).sum(0,keepdim=True).clamp(min=1e-6);cm_=1+(cm_-1)*P['HMS'];out=o1_*(1-g_)+(out*(1-w_)+y2_*P['HMV']*cm_*w_)*g_      # v3d: colour only. Hue moved towards the face, saturation -30 percent, every pixel of the hand darker by the same factor so the shading between the fingers stays (v3c pressed only the bright parts and flattened it)      # hand: where it is brighter than the face it is brought down towards the face (ratio to the power .35) in the colour of the face, its own shading kept
            else:
                kw_=max(0.,min(1.,(i-286)/2.,(307-i)/7.));r_=(y2_/max(yf_,1e-6)).clamp(min=1e-4);w_=(sm((r_-P['FHK'])/.25)*fk_*kw_).clamp(0,1);out=out*(1-w_)+yf_*P['FHK']*(r_/P['FHK'])**P['FHS']*cf_*w_      # forehead: only what is much brighter than the median is pressed towards it, in the colour of the face
    sk_=skin.reshape(1,H,W)*a.reshape(1,H,W)
    if P['SCAP']>0 and float(sk_.sum())>500:          # skin is never brighter than the plate showed it (+3 L*), measured through both display curves at 18 px: the relight may shade him, not bleach him
        GWc=T([.299,.587,.114])[:,None,None];srf=lambda t:torch.where(t<.0031308,t*12.92,1.055*t.clamp(min=1e-6)**(1/2.4)-.055);lp_=lambda t:gauss((t*sk_)[None],P['SCR'])[0]/gauss(sk_[None],P['SCR'])[0].clamp(min=.02)
        Dp=lp_(srf(y00.reshape(1,H,W)));k_=torch.ones_like(Dp)
        for _ in range(5):Dc=lp_((agx(out*k_*EXPO)*GWc).sum(0,keepdim=True));k_=(k_*((Dp+P['SCM'])/Dc.clamp(min=1e-4))**2.2).clamp(.3,1.)
        k_=1-(1-k_)*P['SCAP'];out=out*(1-sk_)+out*k_*sk_;_c('cap',out)
        yq=(out*LWc).sum(0,keepdim=True);sv_=yq[sk_>.6]
        if sv_.numel()>500:          # the brightest skin faces are pressed a little, with a wide soft edge: no hard pale patch on the temple
            sv_=sv_[::max(1,sv_.numel()//100000)];q8=float(torch.quantile(sv_,.80));q98=float(torch.quantile(sv_,.985));pm_=gauss((sm((yq-q8)/max(q98-q8,1e-6))*sk_)[None],12.)[0];out=out*(1-P['SPK']*pm_)           # he is never more than a stop under the forest right around him
        lq_=lambda t:gauss((t*sk_)[None],P['SCR2'])[0]/gauss(sk_[None],P['SCR2'])[0].clamp(min=.02);Dq=lq_(srf(y00.reshape(1,H,W)))
        for _ in range(3):Dc=lq_((agx(out*EXPO)*GWc).sum(0,keepdim=True));out=out*(1-sk_)+out*(((Dq-P['SCN'])/Dc.clamp(min=1e-4)).clamp(min=1e-3)**2.2).clamp(1.,P['SCU'])*sk_          # and at 40 px the face is not darker than the plate showed it (-SCN): the lit side keeps its level, the lanterns are in the picture
    if os.environ.get('DBGL'):print('actor mean',round(ya_,4),'ring',round(Ym,4),'ratio',round(ya_/Ym,3),'lift',round(lf_,3))
    _c('post',out)
    if os.environ.get('DBGQ'):_w('ypost',(out*LWc).sum(0)*8);_w('yflat',yq*8)
    if V4P['V4']>0 and float(sk_.sum())>500:
        # v4: the skin is not a graded plate any more. The plate gives the brown of the skin and the shape of its light and shade; the light itself is the forest of this frame:
        # shadows and midtones take the colour of the blurred background around him, the highlight of the plate stays where it was and takes the colour of what shines in the direction that surface faces
        Q=V4P;yp_=(c*LWc).sum(0,keepdim=True).reshape(1,H,W);lpw=lambda t,s_:gauss((t*sk_)[None],s_)[0]/gauss(sk_[None],s_)[0].clamp(min=.02)
        Lb_=lpw(yp_,18.);ex4=(yp_-Lb_*Q['V4HK']).clamp(min=0);yd_=yp_-ex4;mv_=yp_[(sk_*sm(head*1.6).reshape(1,H,W))>.6];mv_=mv_ if mv_.numel()>800 else yp_[sk_>.6];ymed=float(torch.quantile(mv_[::max(1,mv_.numel()//100000)],.5))
        ch_=c.reshape(3,H,W)/yp_.clamp(min=1e-5);ch_=ch_/(1+Q['V4OR']*(V3(1.25,1.,.72)-1));ch_=ch_/(ch_*LWc).sum(0,keepdim=True).clamp(min=1e-5);ch_=(1+(ch_-1)*Q['V4SAT']).clamp(min=.02)
        b8=TF.avg_pool2d(bg[None],8);yb8=(b8*LWc[None]).sum(1,keepdim=True);col8=gauss(b8*yb8,10.)/gauss(yb8,10.).clamp(min=1e-7);lev8=gauss(yb8,10.)
        grid=torch.stack([(xx/(W-1)*2-1)+N[0]*Q['V4R']*2/W,(yy/(H-1)*2-1)+N[1]*Q['V4R']*2/H],-1)[None]
        envc=TF.grid_sample(col8,grid,mode='bilinear',padding_mode='border',align_corners=True)[0];envl=TF.grid_sample(lev8,grid,mode='bilinear',padding_mode='border',align_corners=True)[0]
        envc=gauss(envc[None],8.)[0];hc=envc/(envc*LWc).sum(0,keepdim=True).clamp(min=1e-6)
        ac=(Cm*.5+Ec*.5);ac=ac/(ac*LWc).sum(0,keepdim=True).clamp(min=1e-6);acd=ac*(1-Q['V4DE'])+hc*Q['V4DE'];acd=(1+(acd-1)*Q['V4AS']).clamp(min=.03);hc=(1+(hc-1)*Q['V4HS']).clamp(min=.03);hc=hc/(hc*LWc).sum(0,keepdim=True)
        r4=yd_/max(ymed,1e-5);shw=1-sm((r4-.35)/.8);t4=Q['V4TM']+(Q['V4TS']-Q['V4TM'])*shw;lt4=(1-t4)+acd*t4
        sc4=Q['V4T']*S['gain']/(max(ymed,1e-5)**Q['V4N']*Q['V4YP']**(1-Q['V4N']));rc4=r4.clamp(min=1e-4)**Q['V4C'];rc4=torch.where(rc4>1.6,1.6+(rc4-1.6)/(1+(rc4-1.6)),rc4)
        new4=ch_*lt4*rc4*ymed*sc4+ex4*sc4*Q['V4HG']*(envl/max(Ym,1e-6)).clamp(.5,2.)**.5*(hc*(1-Q['V4HA'])+hc*ch_*Q['V4HA'])+acd*Ym*Q['V4AA']*ch_.clamp(max=1.5)*.5*shw
        if os.environ.get('DBGL'):print('V4',i,'plate face median',round(ymed,4),'out skin median',round(float(torch.quantile((out*LWc).sum(0,keepdim=True)[sk_>.6][::7],.5)),4),'new',round(float(torch.quantile((new4*LWc).sum(0,keepdim=True)[sk_>.6][::7],.5)),4),'gain',round(S['gain'],3),'Ym',round(Ym,4),flush=True)
        w4=(sk_*Q['V4']).clamp(0,1);out=out*(1-w4)+new4*w4;L['v4hl']=ex4[0];L['v4env']=hc
    if P['HF']>0:
        # relight changes the low frequencies only: the detail under 2.5 px is the plate's, scaled with the light (same relative contrast on screen as in the plate).
        # g_ = slope of the plate's display curve over the slope of this comp's display curve at that level, so the ratio holds after the grade, not only in scene values
        wA=a[None];lo_=lambda t:gauss((t*wA)[None],2.5)[0]/gauss(wA[None],2.5)[0].clamp(min=.05);yo=(out*LWc).sum(0,keepdim=True);yl0=lo_(y00).clamp(min=1e-5);ol=lo_(out).clamp(min=1e-6)
        GW=T([.299,.587,.114])[:,None,None];dg=lambda t:torch.log((agx(t*EXPO)*GW).sum(0,keepdim=True).clamp(min=1e-4));s_o=((dg(ol*1.08)-dg(ol/1.08))/(2*np.log(1.08))).clamp(min=.15)
        sr=lambda t:torch.where(t<.0031308,t*12.92,1.055*t.clamp(min=1e-6)**(1/2.4)-.055);s_p=(torch.log(sr(yl0*1.08))-torch.log(sr(yl0/1.08)))/(2*np.log(1.08));g_=(s_p/s_o).clamp(.35,1.6)*P['HF']*(.80+.20*sm((yl0-.006)/.02));g_=g_*(1-sk_)+g_.clamp(max=P['SKX'])*P['SKG']*sk_
        ein=sm((gauss(a[None,None],1.3)[0]-.90)/.08)*(1-bm)*(1-sm((gauss(y00[None],1.2)[0]-.45)/.25))                                   # not in the last 2 px of the contour (no stair dots on the head arc), not on the blue marker spots
        out=out*(((y00+.0015)/(yl0+.0015))**g_/((yo+.0015)/(lo_(yo)+.0015)).clamp(min=.2)).clamp(.25,4.)**ein;cmk_=sm((gauss(y00[None],1.2)[0]-.45)/.25)*a[None]*P['CLIPS'];out=out*(1-cmk_)+lo_(out)*cmk_;kx_=(sm((gauss(rb0_[None],1.5)[0]-P['SKR'])/.7)*sm((gauss(torch.exp(lg0[0]).reshape(1,1,H,W),1.5)[0]-.45)/.3)*sk_*P['SKS']).clamp(0,1);lo4=lambda t:gauss((t*wA)[None],P['SKL'])[0]/gauss(wA[None],P['SKL'])[0].clamp(min=.05);out=out*(1-kx_)+lo4(out)*kx_;L['hfg']=g_[0]          # where the plate is clipped there is no texture to keep, only speckle: the highlight is smooth
    L['hair']=hairm[0];L['headm']=sm(head*2.)*a;L['dz']=dz;L['m_a_leaf']=ka;L['m_a_canopy']=((1-sm((gk_-.30)/.4))*.46*(kkc*(1-skin)+kks*skin)[0]*a) if RLON else torch.zeros_like(xx);L['m_c_sky']=shS*a;L['m_c_moon']=shM*a;L['m_d_contact']=AO;L['skin']=skin;L['gun']=gun[0];L['sk2']=sk2;L['move']=move;L['S']=S;L['kk']=(kkc*(1-skin)+kks*skin)[0];L['RY']=RY;L['LKEY']=LKEY
    _c('end',out)
    if os.environ.get('DBGQ'):_w('yend',(out*LWc).sum(0)*8)
    return torch.cat([out*a,a[None]]),head,N,L
