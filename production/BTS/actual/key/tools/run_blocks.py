"""CorridorKey2_Rope_api.json over the shot in 12 blocks (32 frames + 4 spare on both sides), then the same two clean-up lines as AE/third/corridor.py.
ComfyUI must be running with tools/server_gpu.sh.   python run_blocks.py [first last] [--port 8198] [--check]      -> output/CK2_Rope/final/0000.png ...
--check only prints the blocks, queues nothing. Finished blocks are skipped, so it can be stopped and started again. It waits while the card has less than 5.5 GB free."""
import json,sys,os,glob,time,subprocess,argparse,cv2 as cv
from srv import post,wait
q=argparse.ArgumentParser();q.add_argument('range',type=int,nargs='*',default=[0,360]);q.add_argument('--port',type=int,default=8198);q.add_argument('--check',action='store_true');a=q.parse_args();lo,hi=a.range
R='E:/GreenScreen_3D/';K=R+'BTS/actual/key/';G=json.load(open(K+'CorridorKey2_Rope_api.json',encoding='utf8'));O=K+'output/CK2_Rope/final/';os.makedirs(O,exist_ok=True)
def used():return [int(x) for x in subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()][0]
for b in range(lo//32*32,hi,32):
    e=min(b+32,360);s=max(0,b-4);t=min(e+4,360);print('block',b,e,'reads',s,t,flush=True)
    if a.check or all(os.path.exists(f'{O}{i:04d}.png') for i in range(b,e)):continue
    while used()<5500:print('waiting for the GPU',flush=True);time.sleep(15)
    g=json.loads(json.dumps(G));run=f'{b:04d}_{int(time.time())}'
    for n,v in(('2',s),('3',t-s),('4',b-s),('5',e-b)):g[n]['inputs']['value']=v
    g['14']['inputs']['filename_prefix']='CK2_Rope/raw/'+run;g['16']['inputs']['filename_prefix']='CK2_Rope/qc_'+run
    r=post(a.port,g)
    if 'prompt_id' not in r:sys.exit(str(r))
    h=wait(a.port,r['prompt_id'],1800)
    if h['status']['status_str']!='success':sys.exit(json.dumps(h['status'])[:2000])
    F=sorted(glob.glob(K+f'output/CK2_Rope/raw/{run}_*.png'));assert len(F)==e-b,len(F)
    for i,p in zip(range(b,e),F):
        k=cv.imread(p,-1);x=cv.imread(R+f'RigQA/exclude/{i:04d}.png',0);u=cv.imread(R+f'Roto/guide/{i:04d}.png',0);k[(x>0)&(u==0)]=0;k[k[:,:,3]<64]=0;assert cv.imwrite(f'{O}{i:04d}.png',k,[cv.IMWRITE_PNG_COMPRESSION,2])
print('done')
