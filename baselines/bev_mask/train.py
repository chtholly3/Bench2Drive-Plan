"""Train the bundled bev_mask baseline from preprocessed caches."""
import argparse
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,str(HERE/'model'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-manifest',required=True,type=Path)
    p.add_argument('--output',required=True)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--epochs',type=int)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--max-steps',type=int,default=-1)
    p.add_argument('--resume',help='Checkpoint file to resume')
    p.add_argument('--val-manifest',type=Path)
    p.add_argument('--devices',type=int,default=1)
    p.add_argument('--no-pretrained',action='store_true')
    args=p.parse_args()
    if args.batch_size<1 or args.workers<0:p.error('Invalid batch size or worker count')
    args.planner='bev_mask'
    args.upstream=HERE/'model'
    from b2d_plan.training.lightning_train import train
    train(args)


if __name__=='__main__':main()
