"""Render a compact, grayscale results table for the README."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    assets=Path(__file__).resolve().parents[1]/'assets'
    with (assets/'baseline_results.csv').open() as stream:
        rows=list(csv.reader(stream))[1:]
    scores=np.asarray([row[1:] for row in rows],dtype=float)
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
    # Size columns for their contents rather than stretching them across a page.
    widths=np.asarray([1.90,.68,.68,1.12,.94,1.10,.93,1.00,.72])
    edges=np.r_[0,np.cumsum(widths)];centers=(edges[:-1]+edges[1:])/2
    row_height=.43;header_height=.64
    width=edges[-1];height=header_height+len(rows)*row_height
    fig,ax=plt.subplots(figsize=(width+.14,height+.14),dpi=220)
    fig.patch.set_facecolor('white')
    ax.set_xlim(0,width);ax.set_ylim(0,height);ax.axis('off')
    ax.add_patch(Rectangle((0,height-header_height),width,header_height,
                           facecolor='#e9e9e9',edgecolor='none'))
    labels=['Method','DS ↑','SR ↑','Overtaking','Merging','Emergency\nbrake','Give way','Traffic\nsigns','Mean']
    for j,label in enumerate(labels):
        ax.text(.12 if j==0 else centers[j],height-header_height/2,label,
                ha='left' if j==0 else 'center',va='center',fontsize=11.4,
                weight='semibold',color='#171717',linespacing=1.25)
    for i,row in enumerate(rows):
        top=height-header_height-i*row_height
        if i%2==0:
            ax.add_patch(Rectangle((0,top-row_height),width,row_height,
                                   facecolor='#f4f4f4',edgecolor='none'))
        y=top-row_height/2
        ax.text(.12,y,row[0],ha='left',va='center',fontsize=12.2,color='#151515')
        for j,value in enumerate(scores[i]):
            ax.text(edges[j+2]-.13,y,f'{value:.2f}',ha='right',va='center',
                    fontsize=12.2,color='#151515',
                    weight='bold' if value==scores[:,j].max() else 'normal')
    for y,line_width in [(height,.9),(height-header_height,.55),(0,.9)]:
        ax.plot([0,width],[y,y],color='#343434',lw=line_width,
                solid_capstyle='butt',clip_on=False)
    fig.subplots_adjust(left=.008,right=.992,bottom=.025,top=.975)
    for suffix in ['png','svg']:
        path=assets/f'baseline_results.{suffix}'
        fig.savefig(path,facecolor='white',bbox_inches='tight',pad_inches=.06)
        if suffix=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':main()
