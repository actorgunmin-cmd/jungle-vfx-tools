import av,cv2,json,bisect,numpy as np,csv
B='E:/GreenScreen_3D/';R=B+'BTS/recordings/'
class V:
    def __init__(s,p):
        s.c=av.open(p);s.s=s.c.streams.video[0];s.s.codec_context.thread_count=2;s.s.thread_type='AUTO';s.tb=float(s.s.time_base);s.fps=float(s.s.average_rate);s.t0=(s.s.start_time or 0)*s.tb;s.it=None;s.last=(-1,None)
    def at(s,t):
        i=int(round(t*s.fps))
        if i==s.last[0]:return s.last[1]
        if s.it is None or i<s.last[0] or i-s.last[0]>90:
            s.c.seek(int((max(0,t-0.02)+s.t0)/s.tb),stream=s.s,backward=True);s.it=s.c.decode(s.s)
        for f in s.it:
            k=int(round((f.pts*s.tb-s.t0)*s.fps))
            if k>=i:break
        a=f.to_ndarray(format='bgr24',src_colorspace='ITU709',dst_colorspace='ITU709',interpolation='BICUBIC');s.last=(k,a);return a
P={'u2':'Jungle_Unreal_capture_02_Forest','07':'Jungle_Blender_capture_07_POV_Hands','01':'Jungle_Blender_capture_01_PovA_v02','02':'Jungle_Blender_capture_02_Actor_mesh','2b':'Jungle_Blender_capture_02b_Actor_wire','03':'Jungle_Blender_capture_03_Actor_relight','04':'Jungle_Blender_capture_04_Actor_maps','05':'Jungle_Blender_capture_05_POV_Ship_A','ue':'Jungle_Unreal_capture_01_Forest'}
_v={}
def rec(k):
    if k not in _v:_v[k]=V(B+'Rope_Action_1080p_15s.mp4' if k=='src' else R+P[k]+'.mp4')
    return _v[k]
_l={}
def tl(k):
    if k not in _l:
        n=R+'log/'+P[k];d=json.load(open(n+'.drawn.json'));s=[x[1] for x in json.load(open(n+'.shots.json'))];_l[k]=(d,s)
    return _l[k]
def tsf(k,n,lo=0,hi=1e9):
    """video time showing scene frame n, within the video window"""
    d,s=tl(k)
    for j,(f,t,_) in enumerate(d):
        if f!=n or t<s[0]:continue
        t2=d[j+1][1] if j+1<len(d) else t+.04
        i=bisect.bisect_left(s,t2)-1
        if i>=0 and lo<=i/60<=hi:return i/60
    return None
T=[r for r in csv.DictReader(open(B+'AE/third/v4f_table.csv'))]
def film(n):
    if 72<=n<=99:return cv2.imread(B+f'AE/early/match1/A/{n:04d}.png')
    return cv2.imread(B+'AE/third/'+T[n]['path'])
