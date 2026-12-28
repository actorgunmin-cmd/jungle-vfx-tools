"""02_Matchmove : one process, one full view at a time, Korean explanation captions"""
import sys,os
os.environ['TAKE']='T5'
import edit as e;from edit import *
from PIL import Image,ImageDraw,ImageFont
ft=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',44)
def text(o,t,a):
    im=Image.new('L',(W,120),0);sh=Image.new('L',(W,120),0);w=ImageDraw.Draw(im).textlength(t,font=ft);x=(W-w)/2;assert w<W-160,(t,w)
    ImageDraw.Draw(im).text((x,H-80),'',font=ft)
    ImageDraw.Draw(im).text((x,60),t,font=ft,fill=255,anchor='lm');ImageDraw.Draw(sh).text((x,60),t,font=ft,fill=255,anchor='lm',stroke_width=5,stroke_fill=255)
    m=np.asarray(im).astype(np.float32)/255;s=cv2.GaussianBlur(np.asarray(sh).astype(np.float32)/255,(0,0),4)
    g=np.clip((np.arange(H)-(H-300))/300,0,1)[:,None,None]**1.2*.6;y0=H-80-22-60   # glyph box ends 80 px above the frame edge
    o=o.astype(np.float32)*(1-g);r=o[y0:y0+120];r*=1-(s*.75*a)[...,None];mm=(m*a)[...,None];r[:]=r*(1-mm)+248*mm
    return (o+.5).astype(np.uint8)
G0=float(os.environ.get('G0','1.1'))
CV=(0,60,1575)
def s1(j):return view(mv('T5').at(T('T5',145+max(j-6,0),9.4,12.6)),lerpR(PT,CV,io((j-6)/26)))
def s2(j):return view(mv('K5').at(G0+j/24),lerpR((0,84,1575),(0,84,1530),io(j/47)))
def s3(j):return view(mv('K3').at(T('K3',145+j,9.2,12.4)),lerpR(PS,(0,60,1575),io((j-4)/24)))
def s3b(j):return view(mv('K3').at(T('K3',145+j//2,CL[0],CL[1])),lerpR((87,165,1400),(287,279,1000),out(j/40)))
def s4(j):return view(mv('S1').at(T('S1',148+j,32.3,39.8)+(j==7)/60),lerpR(CV,PS,io(j/47)))
def s5(j):return view(mv('T5').at(T('T5',145+j//2,15.95,17.6)),lerpR(CV,(150,170,1240),out(j/36)))
def s6(j):
    n=141+j//2;f=mv('film').at(n/24);x,y,w=follow(n);k=f.shape[1]/1920;return view(f,(x*k,y*k,w*k))
CL=[18.1,20.0]
SEG=[('mark',60,s1,'벽에 찍힌 점의 위치를 프레임마다 추적합니다'),
('curve',48,s2,'점의 이동으로 카메라 회전(주황·파랑)과 배율(초록)만 근사 계산'),
('check',50,s3,'계산한 위치(검은 원)와 실제 점(주황 십자)을 겹쳐 비교'),
('close',48,s3b,'벽의 흰 점 확대 · 전체 오차 중앙값 1.6픽셀 (½ 속도)'),
('set',48,s4,'같은 카메라를 3D 정글에 적용해 배경 움직임을 맞춤'),
('lock',48,s5,'총구도 추적해 화면을 고정하고 궤적을 확인 (½ 속도)'),
('film',48,s6,'같은 총구 궤적에 섬광을 붙인 본편 장면 (½ 속도)')]
if __name__=='__main__':
    os.makedirs('fr2',exist_ok=True);k=int(sys.argv[1]);only=sys.argv[2:];i0=0
    for i,(name,n,f,t) in enumerate(SEG):
        for j in range(n):
            if i%4==k and (not only or name in only):cv2.imwrite(f'fr2/{i0+j:04d}.png',text(f(j),t,min(1,(j+1)/3)),[cv2.IMWRITE_PNG_COMPRESSION,1])
        i0+=n
    print('N',i0,round(i0/24,2))
