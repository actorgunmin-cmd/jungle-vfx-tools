from muzzle import *
table=keytable()
fixed={26:(1910,998),43:(1875,832),44:(1905,819),45:(1930,821),65:(648,1085),84:(272,1078),85:(280,1093),86:(296,1097),87:(323,1098),88:(341,1081),89:(346,1068),90:(346,1067),91:(340,1095),95:(232,1088),122:(585,-15),136:(684,19),223:(-27,673),224:(8,652)}
for k,p in fixed.items():table[k,:2]=p
def export(tab):
 with open('draft.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow("i x y dx dy visible confidence".split())
  for i,(x,y,t,c) in enumerate(tab):w.writerow([i,round(x,2),round(y,2),round(np.cos(np.deg2rad(t)),7),round(np.sin(np.deg2rad(t)),7),int(0<=x<1920 and 0<=y<1080),round(c,3)])
 r=np.loadtxt('draft.csv',skiprows=1,delimiter=',')
 assert len(r)==360 and (np.abs(np.hypot(r[:,3],r[:,4])-1)<1e-6).all()
 print('Visible',np.where(np.diff(np.pad(r[:,5],1)))[0].reshape(-1,2)-[0,1]);Path('draft.csv').replace('track.csv')
if __name__=='__main__':export(table)
