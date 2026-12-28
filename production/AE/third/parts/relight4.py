# ======== v4 relight. One light for the whole actor: skin, hair, cloth and metal are the same photographed surface under the same lamps, no region has a grade of its own.
# Works on the plate in its own picture values (scene linear of sRGB) and is written back through the inverse of this comp's display curve, so contrast and texture on screen are those of the plate.
R4=dict(ON=1,E=.74,EN=.70,EC=.84,EH=.66,EG=.74,KF=.38,EY=.085,GB0=.34,GBK=.30,GBS=.42,GBKS=.26,KD=.55,KDG=.74,NEU=.85,CT=1.20,CTG=1.38,PV=.055,ROPE=1.,KB=26.,RGF=.62,TC=(.84,1.03,1.10),TW=.40,TWS=.20,DIRC=.55,ENVR=260.,RIM=5.2,GP=2.1,HR=.24,RCAP=.06,SPEC=.55,DIFF=.8,WARM=1.,MINT=44.,GOLD=4.,MK=.35,MH=.35,HG=14,KS=.78,GRV=1.,GRC=.11,CLK=.80,FHG=.70,NEARC=.9,RPL=1.6,AXK=.10,FMK=.86,KC=.93,KWM=.28,MR=.085,MW=.0,MD=.46,MCAP=.075,MGUN=.35,MS=.9,FL=1.,AIR=.03,WR=.10,GOBO=.16,SH=.35,HL=.55,KNEE=.20,SAT=1.06,GLS=.85)
for k_ in list(R4):
    if 'R4'+k_ in os.environ:R4[k_]=eval(os.environ['R4'+k_])
_F4={}
def facelev(i):
    """median level of the face in the plate, smoothed inside each cut (v4_face.csv): exposure follows it without steps"""
    if not _F4:
        f=TH/'v4_face.csv'
        if f.exists():
            for r in np.loadtxt(f,delimiter=',',skiprows=1):_F4[int(r[0])]=float(r[2])
    return _F4.get(i)
def dinv(t):
    """picture value (linear of sRGB) -> scene value that agx(x*EXPO) shows as exactly that"""
    d=torch.where(t<.0031308,t*12.92,1.055*t.clamp(min=1e-7)**(1/2.4)-.055).clamp(0,.97);g=gI(d);s=g/EXPO
    for _ in range(10):s=(s*(g/gI(agx(s*EXPO)).clamp(min=1e-5)).clamp(.6,1.6)).clamp(0,12)
    return s
def skinkeep(i,sk,A,ex,ey):
    # skin is the face and neck, the arm on the rope and the hand on the rifle. A patch that hangs on none of them is amber cloth (flank and hip of f62), not skin
    f=TH/'weapon_v4/mask'/f'{i:04d}.png'
    if i>=260 or not f.exists():return None
    q=2;k=((sk*A)[0,::q,::q]>.35).cpu().numpy().astype('u1');k=cv.morphologyEx(k,cv.MORPH_OPEN,np.ones((5,5),'u1'));n,l,st,_=cv.connectedComponentsWithStats(k)
    if n<2:return None
    m=cv.imread(str(f),-1);m=m if m.ndim==2 else m[...,0];d=cv.distanceTransform((m[::q,::q]<=m.max()*.5).astype('u1'),cv.DIST_L2,5)*q if m.max()>0 else np.full(k.shape,9999.,'f4')
    Y,X=np.mgrid[0:k.shape[0],0:k.shape[1]]*q;hd=(((X-ex)/150)**2+((Y-ey+10)/200)**2)<1;up=Y<ey-20;ok=[0]
    for j in range(1,n):
        c_=l==j
        if (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4 or np.percentile(d[c_],3)<22:ok.append(j)
    bad=(k>0)&~np.isin(l,ok)
    F_={}
    if 1:
        pf=cv.imread(str(TH/'platef'/f'{i:04d}.png'));pf=cv.resize(pf,(k.shape[1],k.shape[0]),interpolation=cv.INTER_AREA).astype('f4')/255;pf=np.where(pf<.04045,pf/12.92,((pf+.055)/1.055)**2.4)+.002;lb_=np.log(pf.mean(2));tx=np.abs(lb_-cv.GaussianBlur(lb_,(0,0),3))
        for j in range(1,n):
            c_=l==j
            if st[j,4]<100 or (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4:continue
            co=cv.morphologyEx(c_.astype('u1'),cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(35,35)));m_=np.median(pf[c_],0);F_[j]=(float(np.log(m_[1]/m_[0])),int(st[j,4]*4),c_,int(co.sum()*4))
            if os.environ.get('DBGL'):print('COMP',i,int(X[c_].mean()),int(Y[c_].mean()),int(st[j,4]*4),int(co.sum()*4),round(float(np.percentile(d[c_],3)),1),round(float(np.log(m_[1]/m_[0])),3),round(float(np.log(m_[2]/m_[1])),3),round(float(tx[c_].mean()),4),flush=True)
    # of all patches at the rifle one is the hand: the largest with the green/blue ratio of skin (.0-.4). Orange fittings of the rifle have .5-.8, they are metal
    # the hand is one thick blob (12000 px and more), the hem of the jacket has none: chosen by size alone the hem won in f157-159 and the hand went grey
    B_=[j for j in F_ if j in ok and F_[j][0]<.62 and F_[j][3]>3000];H_=[j for j in F_ if j in ok and F_[j][0]<.42 and F_[j][1]>1500]
    if B_ or H_:
        h_=max(B_,key=lambda j:F_[j][3]) if B_ else max(H_,key=lambda j:F_[j][1]);nr=cv.distanceTransform((~F_[h_][2]).astype('u1'),cv.DIST_L2,5)*q
        for j in F_:
            if j in ok and j!=h_ and not (F_[j][0]<.42 and (nr[F_[j][2]].min()<60 if not B_ else nr[F_[j][2]].min()<40 and F_[j][1]<6000)):ok.remove(j);bad|=l==j
    # the ragged jacket beside the grip is thin and hangs on the hand (f115-119). The hand is one thick blob: what is thin and further than 30 px from that blob goes
    for j in ok[1:]:
        c_=(l==j)
        if (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4:continue
        co=cv.morphologyEx(c_.astype('u1'),cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(35,35)))
        if co.sum()*4>5000:bad|=c_&(cv.dilate(co,cv.getStructuringElement(cv.MORPH_ELLIPSE,(31,31)))==0)
    P_=HAND2(i)
    if P_ is not None:          # f231-244, f255: near the rifle only the outline read on the plate is skin
        P_=P_[::q,::q]>.4;hu=np.zeros(k.shape,bool)
        for j in range(1,n):
            c_=l==j
            if (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4:hu|=c_
        bad=(k>0)&~hu&~P_
    if os.environ.get('DBGL'):print('SKIN',i,'dropped',int(bad.sum()*4),[(int(st[j,0]*q),int(st[j,1]*q),int(st[j,4]*4)) for j in range(1,n) if j not in ok and st[j,4]>60],flush=True)
    if not bad.any():return None
    b=cv.dilate(bad.astype('u1'),np.ones((13,13),'u1'));g=cv.dilate((np.isin(l,ok[1:])&~bad).astype('u1'),np.ones((5,5),'u1')) if len(ok)>1 else b*0;g=g if P_ is None else np.maximum(b*0,cv.dilate(((hu|P_)&(k>0)&~bad).astype('u1'),np.ones((5,5),'u1')));b=cv.resize(cv.GaussianBlur((b&(1-g)).astype('f4'),(0,0),2.),(W,H))
    return 1-T(b)[None]
def riflemask(i):
    # the rifle's own mask, 24 px wider: amber cloth beside the rifle looks like amber metal to the colour test and was left out of the cloth rule
    f=TH/'weapon_v4/mask'/f'{i:04d}.png'
    if not f.exists():return None
    m=cv.imread(str(f),-1);m=m if m.ndim==2 else m[...,0]
    if m.max()==0:return torch.zeros(1,H,W,device=dev)
    return T(np.clip((30-cv.distanceTransform((m<=m.max()*.5).astype('u1'),cv.DIST_L2,5))/12,0,1).astype('f4'))[None]
def relight4(i,c,a,bg,N,dz,RY,skin,hairU,gun,head,ex,ey,S,L,k,axc,axl,AO,shS,shM,move,beam,ka,DIR):
    Q=R4;A=a[None];sk=skin.reshape(1,H,W);gn=gun.reshape(1,H,W);lum=lambda t:(t*LWc).sum(0,keepdim=True)
    lp=lambda t,s_,w=A:gauss((t*w)[None],s_)[0]/gauss(w[None],s_)[0].clamp(min=.02)
    c=c.clamp(min=0)
    # the skin mask holds only part of the hand on the grip: it grows over the warm pixels beside it, so one hand has one treatment
    sk0=sk;wr_=torch.log((c[0:1]+.004)/(c[1:2]+.004));gb_=torch.log((c[1:2]+.004)/(c[2:3]+.004));wm_=(sm((wr_-.26)/.16)*(1-sm((gb_-.75)/.4)*(1-sk))*sm((A-.5)/.3)*(1-hairU.reshape(1,H,W))*sm((((xx-ex)**2+(yy-ey)**2).sqrt()[None]-230)/60.))[None];wm_=TF.avg_pool2d(gauss(wm_,2.),2);g0=TF.avg_pool2d(sk[None],2)
    for _ in range(Q['HG']):g0=torch.maximum(g0,TF.max_pool2d(g0,9,1,4)*sm((wm_-.35)/.3))
    sk=torch.maximum(sk,gauss(TF.interpolate(g0,size=(H,W),mode='bilinear',align_corners=False),2.)[0]).clamp(0,1);kp_=skinkeep(i,sk,A,ex,ey)
    if GV and kp_ is not None:kp_=GV.keep(i,kp_,a)          # the hand on the rope and the bare skin in the hole of the sleeve always stay skin
    if kp_ is not None:sk=sk*kp_;sk0=sk0*kp_;skin=skin*kp_.reshape(skin.shape)
    kp_=None;L['r4_skin']=sk[0]
    # a piece of clear plastic on the rifle shows the green screen: dark glass, not a white block
    pf=cv.imread(str(TH/'platef'/f'{i:04d}.png'))
    r_=ge=None
    if pf is not None:
        r_=T(pf.astype('f4')/255).permute(2,0,1)[[2,1,0]];ge=gauss(sm((r_[1:2]-torch.maximum(r_[0:1],r_[2:3])-.10)/.12)[None]*sm((gauss(A[None],2.)-.55)/.2)*sm(gauss(TF.max_pool2d(gn[None],41,1,20),6.)*2.),1.2)[0]*(1-sk);c=c*(1-Q['GLS']*ge)
    # 1. the studio key. It is a lamp on the left, like the flower lanterns of the forest, but it was exposed far too hot and yellow: red clips first. Green still holds the relief there.
    e_=.004;gb=torch.log((c[1:2]+e_)/(c[2:3]+e_));lim_=Q['GB0']+(Q['GBS']-Q['GB0'])*sk;ks_=Q['GBK']+(Q['GBKS']-Q['GBK'])*sk
    K=sm((gb-lim_)/1.3);Kw=(lp(K,Q['KB'])*.6+lp(K,8.)*.4).clamp(0,1)                                                # amount of key: a smooth map, continuous over the hairline, the brow and the collar
    x_=(gb-lim_).clamp(min=0);gb2=torch.where(gb>lim_,lim_+ks_*(1-torch.exp(-x_/1.0)),gb);B2=((c[1:2]+e_)*torch.exp(-gb2)-e_).clamp(min=0)
    clip=sm((c[0:1]-.55)/.4);R2=torch.maximum(c[0:1],c[1:2]*math.exp(Q['RGF'])*K+c[0:1]*(1-K));c1=torch.cat([R2,c[1:2],torch.maximum(B2,c[2:3])]);Y0=lum(c);Y1=lum(c1)
    Yk=Y0*(1-clip*K)+(c[1:2]*1.15)*clip*K;c1=c1*(Yk/Y1.clamp(min=1e-5))                                             # where red is clipped the level follows green
    c1=c1*(1-(Q['KD']+(Q['KDG']-Q['KD'])*(1-sk))*Kw);yk_=lum(c1);c1=c1*(lp(yk_,34.)/yk_.clamp(min=1e-5)).clamp(.3,1.6)**(Q['KF']*Kw)                                                                         # and the whole pool of light sinks together, core and falloff
    # skin and hair: the lamp pool sinks into the skin beside it. Its colour goes to that skin's colour, its level is pressed by one monotone curve (nothing turns darker than its neighbours, so no seam), pores and wrinkles come back from green
    wA=A*sm((A-.6)/.35);hs=torch.maximum(sk,sm(head*2.).reshape(1,H,W));gG=lambda t,s_:gauss((t*wA)[None],s_)[0]/gauss(wA[None],s_)[0].clamp(min=.02);red=torch.log((c[0:1]+e_)/(c[1:2]+e_))
    ye_=((xx-ex)/120)**2+((yy-ey)/90)**2;gt_=sm((Y0-.32)/.12)*sm((.16-gb)/.10)*sm((.24-red)/.10)*sm((1.2-ye_)/.3).reshape(1,H,W);gt_=(gauss(gt_[None],.6)[0]*1.2).clamp(0,1)*wA      # catchlights of the eyes: a neutral mirror of the lamp, they never take the colour of skin
    lit=sm((gG(gb,1.6)-.28)/.75);cl2=sm((c[0:1]-.45)/.35)*lit;li_=gauss(TF.max_pool2d((lit*wA)[None],25,1,12),5.)[0].clamp(0,1);yk=Y0*(1-cl2)+c[1:2]*1.22*cl2;cs=c*(yk/Y0.clamp(min=1e-5));g_=sk*(1-lit)**3*wA*sm((yk-.010)/.02);wg=gauss(g_[None],36.)[0];gS=lambda t:gauss((t*g_)[None],36.)[0]/wg.clamp(min=1e-4);ok=sm(wg/.05)
    ly=torch.log(yk+.003);lr=gS(ly);chs=gS(cs/yk.clamp(min=1e-5));chs=chs/lum(chs).clamp(min=1e-3);f_=gG(ly,4.);l2=f_-(f_-lr).clamp(min=0)*Q['KS']*li_*ok+(ly-f_)*(1-.25*cl2);
    if i>=288:          # return cut: the burnt pool lay on a wrinkled temple, two slanting grooves stay black there. Only where the pool was: relief comes down to the amount of the skin beside it, both ways, without blur
        pl_=(lit*wA)[None];pl_=-TF.max_pool2d(-TF.max_pool2d(pl_,23,1,11),23,1,11);kg=(gauss(pl_,1.6)[0]*1.5).clamp(0,1)*ok*Q['GRV']*(1. if i<=289 else max(.30,1-.35*(i-289)))      # the pool with its grooves closed: does not grow over the brow or the hairline
        lb=gG(l2,7.);dt=l2-lb;cap=Q['GRC'];l3=lb+(lr-lb).clamp(min=0)*.5+cap*torch.tanh(dt/cap)      # relief of the pool is limited softly to the relief of plain skin, fine pores (below the limit) stay
        if os.environ.get('DBGG') and i==288:
            for px_,py_ in((1150,402),(1143,418),(1134,434),(1135,405),(1155,425),(1175,430),(1140,462)):print('GRV',px_,py_,*[round(float(t.reshape(1,H,W)[0,py_,px_]),3) for t in(lit,pl_,hairU,ok,kg,ly,l2,lb,lr,l3)])
        l2=l2*(1-kg)+l3*kg
    y2_=(torch.exp(l2)-.003).clamp(min=0);qr_=sm((gG(gb,1.6)-.24)/.50);q_=Q['KC']*torch.maximum(qr_,li_)*ok*(1-.75*sm((red-.95)/.25)*(1-sm((gb-.04)/.14)))*sm((red-.05)/.2)*(1-gt_)
    cs=y2_*(cs/yk.clamp(min=1e-5)*(1-q_)+chs*q_)*(1+Q['KWM']*gG(lit,20.)*V3(1.30,1.,.62));c1=c1*(1-hs)+cs*hs
    yn=lum(c1);c1=c1+(yn-c1)*Q['NEU']*(1-.85*sm((red-.85)/.25)*(1-sm((gb-.7)/.4))*(1-gn))*(1-torch.maximum(sk,sm(head*2.).reshape(1,H,W)))*sm((gb-.22)/.45)                            # leather and metal have no colour of their own: the hot key leaves warm silver on them, not copper
    # cloth: jacket, flank and sleeve are one dark navy suit in every shot. What the amber studio lamp left on them (red AND green over blue) goes to that navy, by one rule for the whole film. Red cord, tassels and stitches (red over green, green not over blue), skin, hair and rifle are left alone
    hU_=hairU.reshape(1,H,W);nsk_=sm(gauss(TF.max_pool2d(sk[None],9,1,4),2.5)[0]*1.5);cr_=sm((red-gb-.60)/.4)*sm((red-1.10)/.35);gm_=riflemask(i);gc_=gn if gm_ is None else gn*gm_;yn=lum(c1);wc_=Q['CLK']*(1-nsk_)*(1-gc_)*(1-hU_)*(1-cr_)*sm((torch.log((c1[0:1]+e_)/(c1[2:]+e_))+.05)/.5);tg_=V3(.97,.98,1.16);tg_=tg_/lum(tg_);c1=c1*(1-wc_)+yn*tg_*wc_*(1-.10*wc_);L['r4_cloth']=wc_[0]
    if os.environ.get('DBGCL'):
        for px_,py_ in eval(os.environ['DBGCL']):print('CLOTH',px_,py_,dict(zip(('skin','gun','rifle','hair','cord','red','gb','w'),[round(float((t if torch.is_tensor(t) else torch.zeros(1,H,W,device=dev)).reshape(1,H,W)[0,py_,px_]),2) for t in(nsk_,gn,gc_,hU_,cr_,red,gb,wc_)])),flush=True)
    nr_=1-sm((red-.62)/.25);out_=sm(((((xx-ex)/150)**2+((yy-ey+10)/185)**2)**.5-.86)/.18).reshape(1,H,W)          # red things (tongue, lips) and the shine of the forehead are not marker and not bounce
    cl_=-TF.max_pool2d(-TF.max_pool2d(sk0[None],41,1,20),41,1,20)[0];nb=((1-gt_)*cl_*nr_*out_*sm((c1[2:]-c1[1:2]*1.08)/(.14*c1[1:2]+2e-4)))[None];nb=gauss(TF.max_pool2d(nb,5,1,2),1.5)[0];ys_=lum(c1);gs_=sk*(1-nb);ch_=gauss((c1*gs_)[None],14.)[0]/gauss((ys_*gs_)[None],14.)[0].clamp(min=1e-5);c1=c1*(1-nb)+ys_*ch_*nb      # blue marker on the neck (a hole inside the skin): takes the colour of the skin around it
    nk=(1-gt_)*(.35+.65*out_)*nr_*sm(gauss(TF.max_pool2d(sk[None],61,1,30),14.)[0]*1.5)*sm((c1[0:1]-c1[1:2]*1.03)/(.10*c1[1:2]+1e-4));c1=torch.cat([c1[:2],c1[2:]*(1-nk)+torch.minimum(c1[2:],c1[1:2]*.93)*nk])      # violet bounce on the neck: brown skin again
    # 2. exposure of the shot and the sweat: a wide soft shoulder, the relief under it stays
    fl_=facelev(i);El_=Q['E']*(min(1.06,(Q['EY']/max(fl_,.02))**Q['EN']) if fl_ else 1.)*min(1.2,max(.85,(S['Ym']/.065)**.25));c1=c1*El_*(sk+(1-sk)*(Q['EC']*(1-hairU.reshape(1,H,W))+Q['EH']*hairU.reshape(1,H,W)))*(1-(1-Q['EG'])*gn*(1-sk))
    y=lum(c1);kn=Q['KNEE'];y2=torch.where(y>kn,kn+(y-kn)/(1+(y-kn)/(kn*1.6)),y);c1=c1*(y2/y.clamp(min=1e-6))
    y=lum(c1);yl=lp(y,16.);hl=((y-yl*1.12).clamp(min=0)*sk);y_h=y.clamp(min=1e-6)
    # 3. what the forest of this frame sends from the direction each surface faces (blurred background looked up along the normal; it pans and changes with the shot)
    b8=TF.avg_pool2d(bg[None],8);b8=gauss(b8,7.)*.6+gauss(b8,20.)*.4;gr=torch.stack([(xx/(W-1)*2-1)+N[0]*Q['ENVR']*2/W,(yy/(H-1)*2-1)+N[1]*Q['ENVR']*2/H],-1)[None]
    env=TF.grid_sample(b8,gr,mode='bilinear',padding_mode='border',align_corners=True)[0];env=gauss(env[None],6.)[0];ye=lum(env).clamp(min=1e-5);ec=env/ye;ref=max(S['Ym'],1e-4);le=(ye/ref).clamp(.15,3.)
    cool=V3(*Q['TC']);cool=cool/lum(cool)
    tint=1+(ec*.4+cool*.6-1)*(Q['TW']+(Q['TWS']-Q['TW'])*sk);tint=tint/lum(tint)
    sh_=1-sm((y/yl.clamp(min=1e-5)-.55)/.7)                                                                              # shadows take more of the ambient colour than lit skin
    form=(.62+.38*N[2].clamp(0,1))*(1+Q['DIRC']*(le-1).clamp(-.6,.9)*(1-N[2].clamp(0,1)).clamp(min=.15))
    form=form/((form*A).sum()/A.sum().clamp(min=1));gob=1+Q['GOBO']*(move.reshape(1,H,W)-.7).clamp(-.7,.9)*(1-Kw)
    m=(1-Kw)*(tint*(1-.25*sh_)+cool*.25*sh_*1.0)*form*gob*(1-Q['SH']*(.6*shS+.4*shM).reshape(1,H,W)*(1-Kw))+Kw*V3(1.03,1.,.93)*(1-.45*ka.reshape(1,H,W))
    o=c1*m*(1-.30*AO.reshape(1,H,W))
    hx=hl*El_*0+hl;o=o-o*(hx/y_h)*(1-Kw)*Q['HL']+hx*(1-Kw)*Q['HL']*(ec*.55+.45)*.8                                                    # sweat mirrors the lamps, not the skin colour
    yo=lum(o);o=yo+(o-yo)*Q['SAT'];o=o*((yo+.002)/Q['PV']).clamp(.05,3.)**(Q['CT']-1+(Q['CTG']-Q['CT'])*gn*(1-sk))
    # 4. light from behind and beside him, added: moon and falls on the right and above, lanterns wherever they hang. Broad, by the normal; it starts inside the outline and never draws one
    al=(o/lum(o).clamp(min=1e-5)).clamp(0,2.6)*(.30+.70*(y/yl.clamp(min=1e-5)).clamp(0,2.))                                          # skin / cloth colour with the relief of the plate
    a0=.55*sk+.40*(1-sk)*(1-hairU.reshape(1,H,W))+.30*hairU.reshape(1,H,W);ins=.18+.82*sm((1-gauss(A[None],30.)[0])/.32);gz=(1-N[2].clamp(0,1));LM=S['RIMD'] if 'RIMD' in S else (.62,-.42,-.35)
    nl=((N[0]*LM[0]+N[1]*LM[1]+N[2]*LM[2]+.30)/1.30).clamp(min=0)[None];hU=hairU.reshape(1,H,W);side=gz[None]**Q['GP']*(le.clamp(max=2.6))*(ec*.5+V3(.42,.80,1.12)/.74*.5)*ref
    mc=V3(.42,.80,1.12);mo=nl**1.2*gz[None]**1.2*2.*ref*(.75+.5*move.reshape(1,H,W))*(1-.7*shM.reshape(1,H,W))
    rel=(y/yl.clamp(min=1e-5)).clamp(0,2.5);hq=1-hU+hU*rel.clamp(max=2.)**1.6          # back light runs up to the last pixel of the outline (it used to start 4 px inside: a dark line with a pale band behind it), and cannot reach into the collar, where the body closes the sky
    add=(side*1.1+mc*mo*1.25)*Q['RIM']*ins*(1-(1-Q['HR'])*hU)*(Q['DIFF']*al*a0*hq+Q['SPEC']*rel**1.5*.22*gz[None]*(1-.7*hU));add=add/(1+lum(add)/Q['RCAP']);o=o+add*(1-.6*Kw);L['r4_rim']=lum(add)[0]
    del li_,qr_,sk0,wA,hs,gG,lit,cl2,yk,cs,g_,wg,gS,ok,ly,lr,chs,f_,l2,y2_,q_,gb_,wm_,g0,x_,gb2,B2,R2,Yk,Y0,Y1,K,ge,r_,cl_,nb,nk,nr_,out_,ys_,gs_,ch_,red,yn,y2,hl,hx,b8,gr,env,ec,tint,sh_,form,gob,m,nl,side,mo,add,le,ye;torch.cuda.empty_cache()
    # 5. small lamps close to him
    if axc is not None and axl>0 or (axc is not None and i in AXFINF):
        f=RY[2];px=lambda x,y_,d:CAMO+ray1(RY,x,y_)*d;Pa=CAMO[:,None,None]+RY[0]*dz;s_=axc[2];da=AXD.get(i,ACT_D-.15);da=min(max(da,ACT_D-.6),ACT_D+.1)
        body=plamp(Pa,N,RY[1],px(axc[0],axc[1]+.15*s_,da),Q['MR'],Q['MW'])[None];crw=plamp(Pa,N,RY[1],px(axc[0],axc[1]-.55*s_,da-.02),.075,.30)[None]
        sA=gauss(sss(RY,dz,a,Lpos=px(axc[0],axc[1],da),reach=.8)[None,None],3.)[0];body=body*(1-Q['MS']*sA);rg_=sm((Q['MD']-(Pa-px(axc[0],axc[1],da)[:,None,None]).norm(dim=0))/(.7*Q['MD']))[None];body=body*rg_;crw=crw*rg_;w_=1.;fg_=(1-Q['FMK']*float(np.interp(i,[0,20,27],[1,1,0]))*torch.maximum(sm(1.60-((((xx-ex-5)/130)**2+((yy-ey-45)/165)**2)**.5)),.82*sm(1.75-((((xx-ex+100)/85)**2+((yy-ey-85)/75)**2)**.5))).reshape(1,H,W)) if i<27 else (1.-float(os.environ.get('FKF','.45'))*T(FACE(i))[None] if 100<=i<=231 else 1.);body=body*fg_;kp=(sm((.52-(Pa-px(axc[0],axc[1],da)[:,None,None]).norm(dim=0))/.34)[None]*Kw*(1-.5*sA)*fg_).clamp(0,1);o=o*(1-Q['MK']*kp);ym=lum(o);fh_=(gauss(hU[None],2.5)[0]*1.6).clamp(0,1)*sm(head*2.).reshape(1,H,W);wm=(Q['MH']*kp*(1-Q['FHG']*fh_)).clamp(0,1);body=body*(1-Q['FHG']*fh_);nc_=1+Q['NEARC']*sm((.30-(Pa-px(axc[0],axc[1],da)[:,None,None]).norm(dim=0))/.22)[None]*(1-(gauss(TF.max_pool2d(sk[None],13,1,6),16.)[0]*1.25).clamp(0,1))*(1-sk)*(1-gn)*(1-hU);o=o*(1-wm)+ym*V3(.66,1.06,.84)*wm;am=al*(1-.60*sk)+.60*sk*(.45+.55*rel);ad=(am*a0*(1-(1-Q['MGUN'])*gn)+.06*rel**2)*(1-.6*hU)*ins*(body*V3(.34,1.,.72)*.050*Q['MINT']+crw*V3(1.,.56,.20)*.060*Q['GOLD']);ad=ad*rel.clamp(max=1.6)**(.5+.6*gn);o=o+ad/(1+lum(ad)/Q['MCAP'])*w_*nc_;L['r4_axo']=(body+crw)[0]
    if 'flash' in L:o=o+al*a0*L['flash'][None]*V3(1.25,.10,.45)*.9*Q['FL']
    # 6. the air of the place in front of him and the forest behind bleeding over soft edges (hair, fur, sleeve)
    wi=sm((-TF.max_pool2d(-A[None],5,1,2)-.90)/.08);oi=gauss(o[None]*wi,1.8)[0]/gauss(wi,1.8)[0].clamp(min=1e-3);ew=(1-wi[0])*sm(gauss(wi,1.8)[0]/.04);o=o*(1-ew)+(oi*(.5+.5*(lum(o)/lum(oi).clamp(min=1e-5)).clamp(.7,1.5)))*ew          # last 2-3 px: colour of the head just inside, not the dark mix of the matte
    amb=gauss(bg[None],90)[0];o=dinv(o.clamp(0,1.));o=o*(1-Q['AIR'])+amb*Q['AIR']
    ed=((1-gauss(A[None],2.2)[0])*1.7).clamp(0,1)*A;o=o*(1-.35*ed*Q['WR']/.16)+gauss(bg[None],7.)[0]*ed*Q['WR']*2.2
    L['r4_key']=Kw[0]
    if os.environ.get('DBGL'):q=lum(o)[(sk*A)>.6];print('R4',i,'face plate',fl_,'gain',round(El_,3),'scene skin median',round(float(q.median()),4) if q.numel()>100 else None,'Ym',round(S['Ym'],4),flush=True)
    return o
