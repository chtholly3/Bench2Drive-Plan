"""Train upstream planners on cached adapter outputs without changing networks."""
import argparse,os,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--planner',required=True,choices=['pluto','diffusion','instructdriver','bev_mask','bev_rgb'])
    p.add_argument('--upstream',required=True,type=Path,help='Upstream model source root (LlamaFactory for InstructDriver)')
    p.add_argument('--train-manifest',required=True,type=Path)
    p.add_argument('--val-manifest',type=Path)
    p.add_argument('--output',required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--epochs',type=int)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--devices',type=int,default=1)
    p.add_argument('--max-steps',type=int,default=-1,help='Optional short integration run; default trains normally')
    p.add_argument('--resume',help='Upstream checkpoint to resume, including optimizer state')
    p.add_argument('--no-pretrained',action='store_true',help='Raster only: skip pretrained image weights')
    p.add_argument('--pretrained-checkpoint',help='Diffusion initialization checkpoint (distinct from resume)')
    p.add_argument('--normalization',help='Diffusion normalization JSON')
    p.add_argument('--save-every',type=int,default=1,help='Diffusion checkpoint interval in epochs')
    p.add_argument('--model',help='InstructDriver HF model ID or local model directory')
    a=p.parse_args();a.upstream=a.upstream.resolve()
    if not a.upstream.is_dir():p.error(f'Upstream source root does not exist: {a.upstream}')
    if a.batch_size<1 or a.workers<0:p.error('Invalid batch size or worker count')
    source=a.upstream/'src' if a.planner=='instructdriver' else a.upstream
    sys.path.insert(0,str(source))
    if a.planner in ['pluto','bev_mask','bev_rgb']:
        from .training.lightning_train import train
    elif a.planner=='diffusion':
        from .training.diffusion_train import train
    else:
        from .training.instructdriver_train import train
    train(a)

if __name__=='__main__':main()
