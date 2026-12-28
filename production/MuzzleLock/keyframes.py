from source import *
ids=[*range(25,46),*range(64,123),*range(135,169),*range(222,276)]
def orig(i,frame):
 x,y=prev[i,1:3].round().astype(int)
 out=cv.warpAffine(frame,np.float32([[1,0,160-x],[0,1,122-y]]),(320,244))
 cv.imwrite(str(base/f'raw{i}.png'),out,[16,2])
def tile(i):
 p=cv.imread(str(base/f'raw{i}.png'))
 cv.line(p,(160,44),(160,98),(60,40,250),1,16)
 cv.line(p,(160,145),(160,179),(60,40,250),1,16)
 cv.line(p,(116,122),(143,122),(60,40,250),1,16)
 cv.line(p,(180,122),(204,122),(60,40,250),1,16)
 cv.drawMarker(p,(160,122),(0,0,255),cv.MARKER_CROSS,5,1)
 cv.putText(p,str(i),(8,24),0,.7,(245,245,255),2,16)
 return p
def grid(ids,name,n=4):
 cols=[tile(i) for i in ids]
 while len(cols)%n:cols.append(cols[-1]*0)
 cv.imwrite(name+'.jpg',np.vstack([np.hstack(cols[i:i+n]) for i in range(0,len(cols),n)]),[1,97])
if __name__=='__main__':
 cap=cv.VideoCapture('../Rope_Action_1080p_15s.mp4',cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
 for i in range(276):
  ok,img=cap.read();assert ok
  if i in ids:orig(i,img)
 grid([25,26,44,45,64,65,66,67,84,85,87,88,89,90,91,95],'edge')
 grid([114,115,116,117,118,119,120,121,135,136,137,138,139,140,141,142,143,144,145,146],'swing')
 grid([*range(227,242),274],'pivot')
