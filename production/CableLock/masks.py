from shade import *
poses=np.load('../Cable/center.npy')
top,bottom=np.load('../Cable/gates.npy')
Y=y[:,None]
def center(i):
 c,w=poses[i].copy()
 a=anchor(i)
 if 121<=i<=135:
  cx=[92,77,74,72,70,69,71,73,74,75,74,71,69,67,79][i-121]
  c+=sat((335-y)/148)*(a+cx+(y-100)*.17-S-c)
 if 17<=i<=19:
  left=[83,39,17][i-17]
  c+=sat((213-y)/115)*(a+left+22+y*.16-S-c)
 if 20<=i<=30:
  c+=sat((168-y)/100)*(a+30+y*.19-S-c)
 if 237<=i<=245 or 270<=i<=275 or 297<=i<=334:
  lo,hi=(142,425) if i>=297 else (130,474)
  if i==273:lo,hi=0,392
  c[lo:hi]=np.linspace(c[lo],c[hi],hi-lo+1)[:-1]
 if 34<=i<=44:
  c+=sat((y-491)/107)*sat((950-y)/150)*(np.interp(y,[545,650,780,915],[8,6.8,2,0])+a-c)
 if 46<=i<=55:
  c-=np.interp(i,[46,49,53,55],[4,9,10,0])*np.exp(-.5*((y-351)/38)**2)
 if 287<=i<=292:c+=6*sat((178-y)/82)
 if 238<=i<=245:
  c+=sat((y-193)/111)*sat((476-y)/77)*(a+c[477]-a[477]-c)
 return c,w
def maskraw(i):
 if i==180:return hero()
 c,w=center(i)
 dx=np.arange(-S,S,dtype='f')[None,:]-(c-anchor(i)).astype('f')[:,None]
 b,g,r=cv.split(cv.imread(f'../Cable/cache/{i}.png').astype('f'))
 p=.46*r+.54*g-1.45*np.maximum(g-r,0)-np.maximum(0,b-g)
 mask=np.ones_like(p)
 if i<20:
  y0=np.interp(i,[0,6,12,16,17,18,19],[69,63,56,52,45,42,37])
  high=sat((y0+np.interp(i,[0,3,11,19],[6,2,1,0])-1.14*dx-Y+3)/6)
  low1=np.interp(i,[0,5,10,14,16,17,18,19],[667,658,650,631,603,591,576,556])
  low2=low1-np.interp(i,[0,6,12,16,19],[.39,.43,.58,1.04,1.32])*dx
  valid=sat((p-66)/43)
  low=sat((Y-low2+67)/45)*np.maximum(sat((Y-low2-12)/18),valid)
  if i>=16:
   gate=np.interp(i,[16,17,18,19],[25,19,15,10])
   low=np.maximum(low,sat((Y-196)/34)*sat((dx-gate+2)/4)*sat((r-b-12)/14)*sat((p-55)/32))
  mask=np.maximum(high,low)
 if 20<=i<=60:
  t=np.interp(i,[20,26,32,41,48,52,56,60],[212,176,160,143,129,127,117,104])
  edge=np.interp(i,[20,25,33,40,47,54,60],[11,4,-3,-9,-14,-20,-24])
  left=edge-np.maximum(Y-325,0)*np.interp(i,[20,33,55],[.025,.048,.07])
  cut=sat((dx-left+6)/4)*sat((Y-t+.74*dx+5)/10)
  q=sat((r-b-11)/12)*sat((r-51)/25)
  mask=np.maximum(sat((Y-537)/52),np.minimum(cut,np.maximum(q,sat((dx-left+2)/4))))
  if i<=29:mask=np.maximum(mask,sat((np.interp(i,[20,23,26,29],[28,17,8,-5])-.55*dx-Y+2)/4))
 if 61<=i<=176:
  cross=np.interp(i,[61,68,80,94,108,119,128,138,145,153,160,167,176],[100,84,54,42,48,56,74,91,94,84,65,41,-8])
  mask*=sat((Y+.99*dx-cross+12)/12)
 if 66<=i<=229 and i not in [143,144,145]:
  t=top[i];d=bottom[i]
  if 116<=i<=139:
   tilt=np.interp(i,[116,120,123,127,129,132,136,139],[.16,-.55,-.65,-.52,-.25,.87,1.06,1.1])
   upper=sat((t+tilt*dx-Y+7)/14)
   tilt=np.interp(i,[116,120,125,130,135,139],[-.16,.36,.27,.38,.95,1.1])
   if i==135:d+=38
   if i==139:d+=40
   lower=sat((Y-d-tilt*dx+9)/18)
   keep=np.maximum(upper,lower)
   if i>=137:keep=np.maximum(keep,sat((p-95)/50)*sat((Y-337)/30))
  elif 173<=i<=201:
   shade=sat((r-g-4)/14)*sat((r-51)/41)
   upper=np.minimum(sat((t+48-Y)/18),np.maximum(sat((t-16-Y)/14),shade))
   upper*=sat((t+dx*.39+29-Y)/13)
   if i<179:
    lower=sat((Y-d-15-dx*.55+4)/8)
   else:lower=sat((Y-d-dx*.99+4)/8)
   if i>=199:lower=sat((Y-d-dx*.63+22)/26)*np.maximum(sat((Y-d-22)/18),sat((p-127)/37))
   keep=np.maximum(upper,lower)
  else:
   strength=sat((p-86)/39)*sat((r-g-3)/9)
   strength=cv.GaussianBlur(cv.morphologyEx(strength,cv.MORPH_CLOSE,np.ones((14,5),np.uint8)),(5,5),1.2)
   dist=np.maximum(t-Y,Y-d)
   wiggle=39 if i in (141,142,146,147,148,149,150,229) else 65
   keep=np.minimum(sat((dist+wiggle)/15),np.maximum(sat((dist-20)/32),strength))
  splits={82:(679,756),83:(708,786),95:(738,833),96:(707,837),162:(580,661),163:(572,681),168:(564,623),169:(576,631),209:(579,641),210:(564,629),211:(560,620),212:(550,612)}
  if i in splits:
   a,z=splits[i]
   hit=np.maximum(a-Y,Y-z)
   keep*=np.maximum(sat((hit-12)/28),sat((p-104)/66))
  if 221<=i<=224:keep=np.maximum(keep,sat((p-159)/36)*sat((Y-562)/10)*sat((613-Y)/14))
  mask*=keep
 if 227<=i<=286:
  lo=np.interp(i,[227,231,235,239,243,246,251,258,266,271,276,280,286],[-25,-19,-8,0,10,20,29,39,31,18,-1,-16,-29])
  lean=lo-.041*Y
  shade=sat((r-b-7)/13)*sat((r-g-2)/9)*sat((r-45)/32)
  if 245<=i<=270:shade*=sat((Y-213)/40)
  shade*=np.maximum(sat((Y-235)/69),sat((dx-lo+6)/7))
  shade=cv.morphologyEx(shade,cv.MORPH_CLOSE,np.ones((14,5),np.uint8))
  arm=np.maximum(shade,sat((dx-lean-6)/10)*sat((Y-235)/80))
  mask*=np.maximum(sat((Y-290)/65),arm)
 if 288<=i<=334:
  leg=np.interp(i,[288,292,298,303,306,310,315,320,325,330,334],[1080,1056,1044,1043,1038,907,892,925,940,988,1080])
  xp=np.interp(i,[288,293,300,304,308,311,316,320,324,330,334],[31,18,7,2,13,3,-6,-8,0,8,32])
  boundary=leg-dx*.76
  valid=sat((p-127)/48)*sat((g-114)/35)
  mask*=np.maximum(valid,np.minimum(sat((boundary-Y+33)/9),np.maximum(sat((xp-dx+2)/5),sat((leg-105-Y)/90))))
  if i<=307:
   # Foreground trouser folds and hard hip fitting.
   trim=leg-Y-.5*dx
   mask*=np.maximum(sat((trim+8)/10),sat((p-149)/40))
   right=sat((xp+7-dx+.40*(1000-Y))/10)
   mask*=np.maximum(right,sat((936-Y)/63))
  if 308<=i<=330:
   mask*=np.maximum(sat((leg+34-Y)/16),sat((p-164)/42))
 return c,w,cv.GaussianBlur(mask,(5,5),.86)


