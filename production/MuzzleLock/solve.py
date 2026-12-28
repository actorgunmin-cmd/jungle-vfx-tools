from fit import *
from keyframes import ids
f=np.load('fits.npy')
col=np.load('color.npy')
rows=prev.copy()
# Offscreen edge re-entry and blurred/front-on poses. Offsets in the original
# native 1920x1080 plate, angle in screen degrees, positive clockwise.
# Fitted on the center of the opening, not the streak from the bright rim.
manual={
25:(-1,9.6,12.5,.47),45:(-.2,3.2,3.8,.42),
65:(-4,4,144,.28),66:(4,11,153.6,.49),67:(5,8.5,157,.51),68:(-2.5,1.7,165.5,.63),
72:(1.2,1.3,159.5,.72),73:(.5,.8,156.6,.7),74:(.4,.2,159.1,.85),
75:(1.,.5,157.4,.62),76:(-1.5,1.1,154.2,.66),83:(.1,.2,159.2,.76),
84:(.4,2.2,157.2,.43),85:(.5,1.8,157,.35),86:(.5,.4,156.4,.35),
87:(.6,1.1,156.1,.35),88:(.5,4.3,155,.39),89:(-1.,3.2,155.8,.65),90:(-1.4,3.1,156.6,.65),
91:(1.,5.3,154,.36),95:(2.1,-4.6,161,.38),
114:(-1,4.5,164.8,.54),115:(-3,5.,174.3,.39),116:(-4.3,8.5,186.1,.36),
117:(-2.7,-1.6,198.6,.52),118:(2.7,-4.8,203.9,.63),119:(1.1,-2.2,208.5,.68),
120:(1.7,-2.8,213.6,.65),121:(2.7,-.4,220.1,.6),122:(.8,-3,222.7,.38),
135:(1,3,232.1,.29),136:(.8,1.1,228.9,.46),137:(4.9,-6.4,223.7,.46),138:(.6,-4.4,214.4,.44),
139:(2.6,.8,201.4,.39),140:(1,1.8,189,.36),141:(-5,3.7,175.9,.39),142:(.8,1.5,163.3,.53),
143:(.4,-1.1,156.3,.78),144:(-2.8,6.3,168.5,.52),145:(1.,-1.3,181.4,.79),
146:(-1.7,.5,178.5,.52),147:(.7,.5,167.4,.81),148:(2.1,.9,171.4,.81),
149:(2.3,1.1,166.7,.57),150:(.5,-.5,156.7,.78),151:(-.5,-1.7,160.6,.65),
168:(-.1,.5,183.7,.44),223:(-.5,.6,177.1,.4),224:(-.25,.45,179.9,.6),
229:(3.3,5.3,158.2,.42),230:(5.2,1.7,146.3,.44),231:(9.1,-4.3,141.6,.43),
232:(12.7,-7.8,132.7,.4),233:(4.4,-3.1,112.5,.41),234:(-3.2,1.8,104.3,.46),
235:(-8.4,-.8,83.8,.4),236:(-13.4,-10.6,53.2,.37),237:(-5.4,4.8,45.8,.59),
238:(-1.2,1.2,43.1,.74),239:(-4.7,1.8,36.2,.54),240:(-7.6,2.1,34.6,.55),
241:(-.6,2.6,31.9,.63),242:(-3.1,4.7,24.1,.72),243:(-3.3,5.7,20,.76),
274:(-10.9,-2.3,46.1,.39),275:(-14,2,55.7,.24)}
def apply():
 for i in ids:
  x,y,u,v=prev[i,1:5]
  if i in manual:
   dx,dy,theta,conf=manual[i]
   rows[i,1:3]=[x+dx,y+dy]
   rows[i,3:5]=np.cos(np.radians(theta)),np.sin(np.radians(theta))
   rows[i,6]=conf
   continue
  if not prev[i,5]:continue
  ar,b,err,count,width,lo,edge,hi=f[i]
  cr,cb,ce,cc,cw,back=col[i]
  robust=count>=35 and err<1.3 and abs(ar)<3 and abs(b)<5
  match=cc>=28 and ce<1.4 and abs(cr)<3 and abs(cb)<5
  # Cross-check alpha shaft center with non-green color on unkeyed footage.
  if robust:
   angle=.75*ar+.25*cr if match else ar
   mid=.75*b+.25*cb if match else b
  elif match:angle,mid=cr,cb
  else:angle,mid=0.,0.
  mid=float(np.clip(mid,-3.3,3.3))
  # Subpixel fore/aft offset from motion-broadened aperture ellipse. Shaft angle
  # determines its visible radius. Avoid rim estimates clipped by frame bounds.
  along=0.
  if np.isfinite(edge) and np.isfinite(hi) and 2<=hi<=37 and (lo-hi)<12:
   radius=np.interp(i,[26,42,69,82,96,109,113,152,161,166,225,244,248,255,266,271,273],
    [21,21,23,22,17,14,15,20,18,20,19,14,9,7,9,15,19])
   along=.49*np.clip((hi*.55+edge*.45)-radius,-4,4)
  rows[i,1:3]=[x+u*along-v*mid,y+v*along+u*mid]
  th=np.arctan2(v,u)+np.radians(angle)
  rows[i,3:5]=np.cos(th),np.sin(th)
  if not (robust and match):rows[i,6]=min(rows[i,6],.82)
  if abs(np.linalg.norm(prev[i+1,1:3]-prev[i-1,1:3]))>115:rows[i,6]=min(rows[i,6],.71)
 rows[:,5]=(rows[:,1]>=0)&(rows[:,1]<1920)&(rows[:,2]>=0)&(rows[:,2]<1080)&(rows[:,6]>0)
 return rows
def write(name):
 with open(name,'w',newline='') as f:
  w=csv.writer(f);w.writerow('i x y dx dy visible confidence'.split())
  for i,x,y,u,v,vis,c in rows:w.writerow([int(i),round(x,2),round(y,2),round(u,7),round(v,7),int(vis),round(c,3)])
 d=np.loadtxt(name,delimiter=',',skiprows=1)
 assert d.shape==(360,7) and (d[:,0]==np.arange(360)).all()
 assert abs(np.hypot(d[:,3],d[:,4])-1.).max()<1e-6
 print('Visible',np.where(np.diff(np.pad(d[:,5],1)))[0].reshape(-1,2)-[0,1])
 print('Changed visibility',np.where(d[:,5]!=prev[:,5])[0])
if __name__=='__main__':
 apply();write('candidate.csv')
