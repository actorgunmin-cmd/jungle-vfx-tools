from prepare import *
def sat(a):
 return np.clip(a,0,1)
def section(theta,v):
 # Opposing 10-pair warp/weft braid on a cylindrical shell. Individual tows rise at alternate crossings.
 u=theta*(5/np.pi)
 a=u+v/22.; b=u-v/22.
 na=np.rint(a);nb=np.rint(b)
 fa=a-na;fb=b-nb
 hs=np.cos(np.pi*(na+b))
 ht=np.cos(np.pi*(nb+a))
 ha=.92*hs-7.8*fa**2
 hb=-.92*ht-7.8*fb**2
 visible=ha>hb
 f=np.where(visible,fa,fb)
 micro=2*np.pi*(f*6+.09*np.sin(v*.89+theta*6)+.07*np.sin(theta*17-v*.31))
 fiber=np.cos(micro)
 height=np.maximum(ha,hb)+.086*fiber+.055*np.sin(2*np.pi*f*2)
 return height,fiber,visible,f,na,nb
def normal(t,v):
 eps=.65
 drdt=(section(t+eps/24,v)[0]-section(t-eps/24,v)[0])/(2*eps)
 drdv=(section(t,v+eps)[0]-section(t,v-eps)[0])/(2*eps)
 x=np.sin(t)-drdt*np.cos(t)
 z=np.cos(t)+drdt*np.sin(t)
 y=-drdv
 inv=(1+drdt*drdt+drdv*drdv)**(-.5)
 return x*inv,y*inv,z*inv
def light(nx,ny,nz,x,z,v,off,energy):
 # Approximate reflected canopy, strip sources, and local mint point light.
 dx=50-x;dy=off-v;dz=45-z
 il=(dx*dx+dy*dy+dz*dz)**(-.5)
 dx*=il;dy*=il;dz*=il
 fall=energy/(1+((off-v)/137)**2)
 sky=sat(-.57*nx-.57*ny+.59*nz)
 skyspec=sat(-.45*nx-.43*ny+.783*nz)**34
 right=sat(.79*nx-.32*ny+.50*nz)**44
 mint=sat(dx*nx+dy*ny+dz*nz)
 spec=sat((dx*nx+dy*ny+(dz+1)*nz)/np.sqrt(2+2*dz))**30
 return sky,skyspec,right,mint,spec,fall
def render(i,x,q,radius,spin):
 # Orthographic rays in local cable space intersect an iterated radial displacement field.
 X=x*24/radius


 theta=np.arcsin(np.clip(X/24.,-.999,.999))
 for _ in range(3):
  h=section(theta+spin,q)[0]
  theta=np.arcsin(np.clip(X/(24+h),-.999,.999))
 H,fiber,visible,f,na,nb=section(theta+spin,q)
 nx,ny,nz=normal(theta+spin,q)
 nx,nz=nx*np.cos(spin)-nz*np.sin(spin),nz*np.cos(spin)+nx*np.sin(spin)
 Z=(24+H)*np.cos(theta)
 energy=track[i,7]
 sky,ss,side,mint,spec,fall=light(nx,ny,nz,X,Z,q,222,energy)
 ao=.32+.68*sat((H+1.16)/1.84)
 fres=(1-np.cos(theta))**2
 variation=.94+.06*np.cos((na-nb)*4)+.13*fiber
 black=(.43+.76*sky)*variation*ao
 glint=ao*(.95*ss+.8*side+.31*fres)
 local=fall*ao*(mint+.36*fres+1.9*spec)
 tracer=np.where(visible&(np.mod(na,5)==1),sat((.092-abs(f-.025))/.07),0.)
 tracer*=sat((H+1.1)/1.45)*(.77+.23*np.sin(na*17+q*.065))
 B=7+28*black+113*glint+53*local+86*tracer
 G=5+21*black+85*glint+65*local+103*tracer
 R=3+13*black+51*glint+24*local+30*tracer
 # Turned clamp with fine radial grooves, polished beveled edges and a red recessed insulator.
 dist=abs(q)
 bevel=np.exp(-((dist-27)/.92)**2)
 groove=np.exp(-((dist-22)/.95)**2)+np.exp(-((dist-9)/1.15)**2)
 tx=np.clip(X/28,-.998,.998);tz=np.sqrt(1-tx*tx)
 brushed=np.sin(q*5+np.sin(tx*14)*.4)*.08+.05*np.sin(q*2.03)
 brush=1+brushed+.03*np.cos(tx*75+q*.12)
 sheen=.45*np.exp(-((tx+.52)/.25)**2)+.44*np.exp(-((tx-.65)/.11)**2)+.22*np.exp(-((tx-.4)/.38)**2)
 grain=brush*(.29+.52*tz+1.25*sheen)
 metal=grain*(1-.64*groove)+bevel*(.21+.78*sheen)
 lock=sat(6.5-dist)
 contact=.68+.32*sat((dist-29)/12)
 B=np.where(dist<29,metal*61*(1-lock*.53)+fall*tx*12,B*contact)
 G=np.where(dist<29,metal*51*(1-lock*.52)+fall*tx*18,G*contact)
 R=np.where(dist<29,metal*(38+lock*98),R*contact)
 return np.stack([B,G,R],axis=-1)
def hero():
 i=180
 yy=np.array([0,29,70,148,210,370,450,560,650,750,875,1079])
 center=anchor(i)+np.interp(y,yy,[111,116,119,122,123,126,126,126,125,125,125,124])-S
 width=np.interp(y,yy,[45,45,46,47,47,47,47,48,48,48,48,48])
 p=np.arange(240)[None,:]
 Y=y[:,None]
 boundary=np.interp(p,[0,89,103,111,119,122,125,128,144,151,240],[635,645,652,655,658,666,679,682,685,687,687])
 mask=sat((boundary-Y+2)/4)+sat((Y-873-(p-104)*1.08+2)/4)
 cut=sat((p-(103-Y*.147)+.5)/1.5)
 mask*=cut
 return center,width,mask

