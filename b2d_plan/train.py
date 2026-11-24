"""Compatibility redirect to the individual baseline training scripts."""
import argparse
import runpy
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__,add_help=False)
    p.add_argument('--planner',required=True,choices=['pluto','diffusion','bev_mask','bev_rgb','instructdriver'])
    args,remaining=p.parse_known_args()
    script=Path(__file__).resolve().parents[1]/'baselines'/args.planner/'train.py'
    sys.argv=[str(script),*remaining]
    runpy.run_path(str(script),run_name='__main__')

if __name__=='__main__':main()
