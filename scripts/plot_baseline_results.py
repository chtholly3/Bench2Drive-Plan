"""Render a monochrome results table for the README."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    assets=Path(__file__).resolve().parents[1]/'assets'
    with (assets/'baseline_results.csv').open() as stream:
        rows=list(csv.reader(stream))[1:]
    scores=np.asarray([row[1:] for row in rows],dtype=float)
    plt.rcParams.update({'font.family':'DejaVu Serif','svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(16,3.7),dpi=200)
    fig.patch.set_facecolor('white');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    widths=np.asarray([.225,.075,.075,.105,.10,.12,.095,.11,.095])
    widths=widths/widths.sum()
    edges=np.r_[0,np.cumsum(widths)];centers=(edges[:-1]+edges[1:])/2
    def rule(y,x0=0,x1=1,width=1):
        ax.plot([x0,x1],[y,y],color='black',lw=width,solid_capstyle='butt')
    rule(.975,width=1.8)
    ax.text(.012,.82,'Method',ha='left',va='center',fontsize=15,weight='bold')
    ax.text((edges[1]+edges[3])/2,.91,'Overall',ha='center',va='center',fontsize=14)
    ax.text((edges[3]+edges[-1])/2,.91,'Driving abilities',ha='center',va='center',fontsize=14)
    rule(.855,edges[1]+.008,edges[3]-.008,.7)
    rule(.855,edges[3]+.008,1,.7)
    labels=['DS ↑','SR ↑','Overtaking','Merging','Emergency\nbrake','Give way','Traffic\nsigns','Mean']
    for x,label in zip(centers[1:],labels):
        ax.text(x,.765,label,ha='center',va='center',fontsize=12.5,linespacing=1.2)
    rule(.685,width=1)
    ys=[.60,.48,.36,.21,.09]
    for i,(row,y) in enumerate(zip(rows,ys)):
        name=row[0]+(' (ours)' if row[0].startswith('BEV-') else '')
        ax.text(.012,y,name,ha='left',va='center',fontsize=14.5)
        for j,(x,value) in enumerate(zip(centers[1:],scores[i])):
            ax.text(x,y,f'{value:.2f}',ha='center',va='center',fontsize=14,
                    weight='bold' if value==scores[:,j].max() else 'normal')
    rule(.285,width=.45)
    rule(.015,width=1.8)
    fig.subplots_adjust(left=.015,right=.985,bottom=.025,top=.975)
    for suffix in ['png','svg']:
        path=assets/f'baseline_results.{suffix}'
        fig.savefig(path,facecolor='white',bbox_inches='tight',pad_inches=.08)
        if suffix=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':main()
