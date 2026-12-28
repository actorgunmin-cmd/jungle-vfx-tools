"""Rifle clean-up for the third-person comp (v4).  Works on the result of relight4(), only inside the rifle mask AE/third/weapon_v4/mask/####.png (SAM 3.1, 'rifle'); no mask file -> the picture comes back unchanged.
  import weapon_v4 as WV;  WV.bind(globals())                      once, after gauss/sm/T/agx/EXPO/LWc exist
  out  = WV.weapon(i,out,c,a,gun,skin,y00,N)                       last line of actor(), before return
  act  = WV.link(i,act)                                           on the premultiplied actor that actor() returns
  shd_ = WV.shadow(i,shd_)                                         where the axolotl shadow is read (axaux): display values, it is raised to 2.2 afterwards
`gun` is accepted for the agreed signature and not used: the colour test lands on sleeves and covers one band of the rifle."""
import os,math,numpy as np
W4=dict(METAL=.92,BASE=.55,GAM=1.25,WARM=.40,KN=.17,TOP=.42,GLASS=.96,SHF=.38)
for _k in W4:
    if 'W4'+_k in os.environ:W4[_k]=float(os.environ['W4'+_k])
G={};_M={};_T={};_X=[]
def bind(g):G.update({k:g[k] for k in('T','sm','gauss','LWc','V3','TF','torch','cv','TH','EXPO','agx','H','W','dinv')})
def mask(i):
    """rifle, 0..1, edge softened over about 2 px (the rifle's own motion blur is in the matte and in the plate)"""
    if i in _M:return _M[i]
    f=G['TH']/'weapon_v4/mask'/f'{i:04d}.png';v=G['cv'].imread(str(f),0) if f.exists() else None
    m=None if v is None else G['gauss'](G['T'](v.astype('f4')/255)[None,None],2.)[0]
    _M.clear();_M[i]=m;return m
def grid():
    if not _X:t=G['torch'];_X.extend(G['T'](v.astype('f4')) for v in np.meshgrid(np.arange(G['W']),np.arange(G['H'])))
    return _X
def tab(i):
    if not _T:_T.update({int(r[0]):r[1:] for r in np.loadtxt(G['TH']/'weapon_v4/tab.csv',delimiter=',',skiprows=1)})
    return _T.get(i)
def link(i,act):
    """the rifle of the shoot is broken: air between receiver and stock (f170-212). A short dark steel tube closes it. act: premultiplied scene rgb+alpha of the actor; the tube only covers the gap, never the hand below it"""
    q=tab(i)
    if q is None or not 169<=i<=219 or os.environ.get('W4NOLK'):return act
    torch,sm=G['torch'],G['sm'];X,Y=grid();x,y,w,h,dx,dy=map(float,q);k=min(1.,(i-168)/2.,(220-i)/1.);e=max(0.,min(1.,(i-211)/3.))          # f212-219: the gap closes only now; the tube runs on into the open cup of the stock, to the plug inside it
    xa=x+w/2-5;xb=x+{212:49,213:47,214:36,215:37,216:42,217:30,218:24,219:34}.get(i,dx+9);dy=dy+8*e;s=(X-xa)/max(xb-xa,8.);cy=y+1+(dy-1)*s.clamp(0,1);r=.33*h;v=(Y-cy)/r                                   # axis from the plastic to the face of the stock, radius a third of the plastic
    m=sm((X-xa+3)/6)*sm((xb+5-.16*(Y-cy)-X)/6)*sm((1.04-v.abs())*r/3.);u=v.clamp(-1,1)
    lv=.010+.030*torch.exp(-((u+.48)/.20)**2)+.012*(1-u*u).clamp(min=0)+.007*torch.exp(-((u-.80)/.14)**2);lv=lv*(1-.55*sm((.16-s)/.16))*(1-.45*sm((s-.80)/.2))*(1-.30*sm((torch.sin(s*math.pi*5)-.55)/.3))      # round body, cool top light, dark where it enters both ends, three grooves
    col=G['dinv'](lv[None]*G['V3'](.86,1.,1.10));m=G['gauss'](m[None,None],1.2)[0]*k;return act*(1-m)+torch.cat([col*m,m])
def pic(t):
    """scene value -> picture value (linear of sRGB) as this comp shows it; inverse of dinv"""
    d=G['agx'](t*G['EXPO']).clamp(0,1);return G['torch'].where(d<.04045,d/12.92,((d+.055)/1.055)**2.4)
def weapon(i,out,c,a,gun,skin,y00,N,L=None):
    M=mask(i)
    if M is None or float(M.max())<.2:return out
    torch,sm,gauss,LWc,V3,H,W=(G[k] for k in('torch','sm','gauss','LWc','V3','H','W'));A=a.reshape(1,H,W);sk=skin.reshape(1,H,W);lum=lambda t:(t*LWc).sum(0,keepdim=True)
    # the smeared, half transparent rim of the moving rifle lies outside the drawn mask: near the mask, where the matte is not solid, it is rifle too (no brown fringe)
    near=gauss(G['TF'].max_pool2d(M[None],25,1,12),4.)[0]*(1-sm((G['TF'].avg_pool2d(-G['TF'].max_pool2d(-A[None],5,1,2),5,1,2,count_include_pad=False)[0]-.80)/.19));M=torch.maximum(M,near)
    M=(M*(1-sm(gauss(sk[None],1.5)[0]*1.6))*sm(A/.05)).clamp(0,1);c=c.clamp(min=0);o=pic(out)
    # the pink light of the shot on the rifle belongs to the muzzle owner: taken off first, put back untouched at the end
    pk=V3(1.25,.10,.45);t=((o[2:3]-1.15*o[1:2])/(.45-.115)).clamp(min=0);t=torch.minimum(t,((o[0:1]-1.1*o[1:2])/(1.25-.11)).clamp(min=0));t=torch.minimum(t,o[0:1]*.8/1.25);t=t*(0. if L is not None and 'flash' not in L else 1.);t=torch.minimum(t,o[1:2]*.9/.10);o=o-t*pk;yo=lum(o).clamp(min=1e-5);yc=lum(c).clamp(min=1e-5)
    # how much of the studio lamp lies on this metal: red far over blue. The lamp's own colour is divided out, what is left is grey steel with its scratches and edges
    lg=torch.log((c[0:1]+.004)/(c[2:3]+.004));K=sm((lg-.35)/1.1);wM=M;lo=lambda t,s:gauss((t*wM)[None],s)[0]/gauss(wM[None],s)[0].clamp(min=.03)
    # red is clipped in the hot lamp, green carries the relief there
    rel=yc*(1-K)+c[1:2]*1.25*K;clp=sm((c[0:1]-.80)/.15);rel=rel*(1-clp)+gauss((rel*M)[None],2.2)[0]/gauss(M[None],2.2)[0].clamp(min=.05)*clp;rl=lo(rel,28.).clamp(min=1e-4);r=(rel/rl).clamp(.02,6.);Kl=lo(K,14.)
    # dark metal: level under the lamp comes down, relief gets the contrast of a glossy surface back
    lev=lo(yo,28.);yn=lev*(1-Kl*(1-W4['BASE']))*r**(1+(W4['GAM']-1)*Kl);kl=sm(Kl/.22);yn=yo*(1-kl)+yn*kl      # metal without the lamp keeps the level v4 gave it
    kn=W4['KN'];tp=.27+(W4['TOP']-.27)*K;yn=torch.where(yn>kn,kn+(tp-kn)*(1-torch.exp(-(yn-kn)/(tp-kn))),yn)                     # soft shoulder: bright edges keep steps, no flat white patch
    hot=sm((r-1.35)/.9)*K                                                                                                # the lamp stays as amber glints on the bright faces and edges, not as paint on everything
    steel=V3(.86,1.,1.10);amber=V3(1.55,.92,.48);steel=steel/lum(steel);amber=amber/lum(amber);wa=W4['WARM']*(.12*K+.88*hot);tint=steel*(1-wa)+amber*wa
    ch=o/yo;sat=(c.amax(0,keepdim=True)-c.amin(0,keepdim=True))/c.amax(0,keepdim=True).clamp(min=1e-3);led=sm((c[0:1]/(c[1:2]+.01)-5.)/3.)*sm((c[0:1]-.25)/.2)*(1-sm((c[1:2]/(c[2:3]+.004)-3.)/2.));led=gauss(led[None],1.5)[0]      # the red lamps of the rifle keep their colour
    wC=W4['METAL']*(1-led)*sm((lg+.10)/.55);n=yn*(ch*(1-wC)+tint*wC);n=n*(1-led)+o*led
    # the lamp's own white-hot heart (red and green both clipped, blue not) sits inside the red ring: it was taken for lit metal and went grey
    core=sm((c[1:2]-.45)/.2)*sm((c[0:1]-.75)/.1)*sm((gauss(led[None],4.)[0]-.10)/.10);core=gauss(core[None],.8)[0]*M;n=n*(1-core)+V3(.92,.42,.30)*core
    # the broken joint of the prop: yellow-green plastic at the end of the receiver, red and blue inside the stock -> the same dark steel
    q=tab(i)
    if q is not None and not os.environ.get('W4NOGL'):
        p=G['cv'].imread(str(G['TH']/'platef'/f'{i:04d}.png'))
        p=G['T'](p.astype('f4')/255).permute(2,0,1)[[2,1,0]];x,y,w,h,dx,dy=q;X,Y=grid();pr,pg,pb=p[0:1],p[1:2],p[2:3]
        bx=lambda x0,x1,y0,y1:(sm((X-x0)/8)*sm((x1-X)/8)*sm((Y-y0)/8)*sm((y1-Y)/8))[None]
        pl=sm((pg-torch.maximum(pr,pb)+.01)/.05)*sm((torch.minimum(pr,pb)/pg.clamp(min=.05)-.36)/.08)*bx(x-w/2-16,x+w/2+18,y-h/2-16,y+h/2+16)
        if i==126:pl=torch.maximum(pl,sm((p.amin(0,keepdim=True)-.42)/.12)*bx(x-w/2-8,x+w/2+14,y-h/2-10,y+h/2+10))          # one frame where the plastic mirrors the lamp: white square for 1/24 s
        if not 150<=i<=228:pl=G['TF'].max_pool2d(pl[None],7,1,3)[0]          # f100-149, 229-231: the pale mixed outline of the plastic goes too
        red=sm((pr/torch.maximum(pg,pb).clamp(min=.04)-1.35)/.35)*sm((pr-.14)/.08);blu=sm((pb/pr.clamp(min=.04)-1.12)/.2)*sm((pb-.14)/.08)*sm((Y-(y+dy-22))/8)[None]          # red rim and blue plug of the stock; above the plug blue is his strap and jacket
        if 206<=i<=219:
            mp=G['TF'].max_pool2d
            if i<208:c=mp(torch.maximum(red,blu)[None],15,1,7);blu=torch.maximum(blu,-mp(-c,15,1,7)[0]*mp((blu*bx(x+dx-6,x+dx+44,y+dy-22,y+dy+30))[None],9,1,4)[0])          # white glint on the plug: closed over from the colour around it, next to the blue only (his gold zip counts as red)
            blu=mp(blu[None],5,1,2)[0]          # the soft edge of the plug kept a blue outline
        co=torch.maximum(red,blu)*bx(max(x+w/2-6,x+dx-20),x+dx+44,y+dy-46,y+dy+46)
        ge=gauss((torch.maximum(pl,co)*sm((A-.1)/.25)*(1-sk))[None],1.6)[0].clamp(0,1)*max(W4['GLASS'],.01)
        fl=.016+.045*lum(p)
        ks=max(0.,min(1.,(i-160)/6.,(219-i)/6.)) if not os.environ.get('W4FLAT') else 0.          # f161-218, rifle nearly level: the plastic is a round steel collar like the tube beside it, not a flat plate
        if ks>0:
            v=(Y-y)[None]/(.5*h+1);vc=v.clamp(-1,1);cy=.012+.050*torch.exp(-((v+.50)/.24)**2)+.016*(1-vc*vc)+.008*torch.exp(-((v-.80)/.16)**2);u=(X-(x-w/2))[None]/max(w,8.)
            cy=cy*(1-.50*sm((torch.cos(u*math.pi*6)-.62)/.3)*sm((u+.05)/.1)*sm((1.05-u)/.1))*(1-.35*sm((u-.86)/.14))*(.80+.55*lum(p)/gauss(lum(p)[None],9.)[0].clamp(min=.05)*.36)          # turned grooves, darker where the tube enters, the plate's own fine relief
            fl=fl*(1-ks)+cy*ks
        n=n*(1-ge)+steel*fl*ge;t=t*(1-ge);M=torch.maximum(M,ge/W4['GLASS'])
    new=G['dinv']((n+t*pk).clamp(0,1));return out*(1-M)+new*M
def shadow(i,s):
    """the axolotl's shadow layer falls to .08 (x**2.2 = .004, pure black). A body a hand's width off still lets the forest light in from the sides: the deepest part stops at SHF of the light, thin shade is unchanged"""
    if s is None:return None
    f=W4['SHF'];return (s**2.2*(1-f)+f)**(1/2.2)
