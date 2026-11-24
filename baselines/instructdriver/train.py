"""Train the bundled instructdriver baseline from preprocessed caches."""
import argparse
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,str(HERE/'model'/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-manifest',required=True,type=Path)
    p.add_argument('--output',required=True)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--epochs',type=int)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--max-steps',type=int,default=-1)
    p.add_argument('--resume',help='LlamaFactory checkpoint directory to resume', metavar='CHECKPOINT_DIRECTORY')
    p.add_argument('--val-manifest',type=Path)
    p.add_argument('--config',type=Path,default=HERE/'instructdriver_sft.yaml')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    args=p.parse_args()
    if args.batch_size<1 or args.workers<0:p.error('Invalid batch size or worker count')
    args.planner='instructdriver'
    args.upstream=HERE/'model'
    from b2d_plan.training.instructdriver_train import train
    train(args)


if __name__=='__main__':main()
