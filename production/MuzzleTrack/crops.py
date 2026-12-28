from track import *
def crops(tab,name,indices=None):
 if indices is None:indices=[i for i,(x,y,t,c) in enumerate(tab) if 0<=x<1920 and 0<=y<1080]
 parts=[]
 for i in indices:
  x,y,t,c=tab[i]
  f=cv.imread(f'wip/p{i}.png')
  m=np.array([[1,0,100-175-x+table[i,0]],[0,1,70-150-y+table[i,1]]])
  crop=cv.warpAffine(f,m,(200,140))
  cv.circle(crop,(100,70),10,(255,255,0),1,16)
  cv.circle(crop,(100,70),1,(0,0,255),1,16)
  u,v=np.cos(np.radians(t)),np.sin(np.radians(t))
  cv.line(crop,(round(100+u*15),round(70+v*15)),(round(100+u*50),round(70+v*50)),(0,210,255),1,16)
  cv.putText(crop,str(i),(4,20),0,.55,(255,255,255),1,16)
  parts.append(crop)
 while len(parts)%8:parts.append(np.zeros_like(parts[-1]))
 full=np.vstack([np.hstack(parts[i:i+8])for i in range(0,len(parts),8)])
 cv.imwrite(name,full,[1,96])
 if name.startswith('wip/'):
  for i in range(0,full.shape[0],840):
   cv.imwrite(name[:-4]+f'{i}.jpg',full[i:i+840],[1,95])
if __name__=='__main__':crops(table,'wip/pre.jpg')
