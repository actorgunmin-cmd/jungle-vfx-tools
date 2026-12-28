from refine import *
tab=fit(table.copy())
tab[180:200,1]=[573,571,555,562,579,597,596,604,598,576,529,541,572,566,531,536,539,561,621,714]
tab[180:200,2]=[187,187,188,187,186,184,184,184,184,185,189,188,186,186,188,188,188,186,183,177]
tab[274,2]=44
export(tab)
crops(tab,'detail.jpg')
rows=[]
for i in [35,44,66,78,95,112,116,121,136,143,156,167,180,224,230,235,238,248,257,270,274,276,280,359]:
 x,y,t,c=tab[i]
 im=cv.imread(f'wip/s{(i//20)*20}.jpg')
 yy=i%20//4*270;xx=i%4*480
 im=im[yy:yy+270,xx:xx+480].copy()
 pos=(int(round(x/4)),int(round(y/4)))
 u,v=np.cos(np.radians(t)),np.sin(np.radians(t))
 vis=0<=x<1920 and 0<=y<1080
 if c>0:
  cv.line(im,(int(pos[0]-u*94),int(pos[1]-v*94)),pos,(240,220,85),1,16)
  cv.circle(im,pos,8,(255,255,0),1,16)
  cv.circle(im,pos,2,(0,0,255),-1,16)
  cv.arrowedLine(im,(round(pos[0]+10*u),round(pos[1]+10*v)),(round(pos[0]+50*u),round(pos[1]+50*v)),(0,205,255),2,16,tipLength=.2)
 foot=np.full((31,480,3),(36,25,22),np.uint8)
 cv.putText(foot, f'F{i:03d}   '+ ('TIP' if vis else 'OUT' if c>0 else 'GONE') + ('      %4d  %4d   /   %.2f' % (x,y,c) if c>0 else ''),(10,22),0,.54,(255,249,205) if vis else (125,183,255),1,16)
 rows.append(np.vstack([im,foot]))
cv.imwrite('qa.jpg',np.vstack([np.hstack(rows[i:i+4])for i in range(0,len(rows),4)]),[1,95])
cv.imwrite('wip/quick.jpg',cv.resize(cv.imread('qa.jpg'),(1280,1204),interpolation=cv.INTER_AREA))
print('visible',sum(0<=x<1920 and 0<=y<1080 for x,y,t,c in tab))
