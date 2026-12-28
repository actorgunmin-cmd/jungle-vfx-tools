from pathlib import Path
import os, sys, subprocess
os.environ['OPENBLAS_NUM_THREADS']='1'
root=Path(__file__).resolve().parent
for step in ['dump','rotation','measure','opt','export']:
    subprocess.run([sys.executable,str(root/(step+'.py'))],cwd=root,check=True)
