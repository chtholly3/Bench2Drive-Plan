"""Render the paper's five privileged-planner results for the README."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb


def main():
    assets=Path(__file__).resolve().parents[1]/'assets'
    with (assets/'baseline_results.csv').open() as stream:
        rows=list(csv.reader(stream))
    scores=np.asarray([row[1:] for row in rows[1:]],dtype=float)
    labels=['Planner','DS ↑','SR ↑','Overtaking','Merging','Emergency\nbrake','Give way','Traffic\nsigns','Ability\nmean']
    text=[[row[0],*[f'{value:.2f}' for value in values]] for row,values in zip(rows[1:],scores)]
    fig,ax=plt.subplots(figsize=(16,4.2),dpi=180)
    fig.patch.set_facecolor('white');ax.axis('off')
    fig.text(0.035,0.90,'Privileged planner baselines',fontsize=22,weight='bold',color='#183047')
    fig.text(0.035,0.81,'Bench2Drive · 220 evaluation routes · Higher is better',fontsize=12,color='#52677b')
    table=ax.table(cellText=text,colLabels=labels,cellLoc='center',
                   colWidths=[.21,.085,.085,.105,.095,.12,.095,.105,.10],bbox=[0,.06,1,.84])
    table.auto_set_font_size(False);table.set_fontsize(13)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('white');cell.set_linewidth(2)
        cell.get_text().set_color('#183047')
        if r==0:
            cell.set_facecolor('#e9eff5');cell.get_text().set_weight('bold');cell.get_text().set_fontsize(12)
        elif c==0:
            cell.set_facecolor('#f3f6f9');cell.get_text().set_ha('left');cell.PAD=.06
        else:
            value=scores[r-1,c-1]
            low,high=scores[:,c-1].min(),scores[:,c-1].max()
            strength=.10+.32*(value-low)/(high-low) if high>low else .15
            tint=np.asarray(to_rgb('#6097c2' if c<3 else '#78b6a4'))
            cell.set_facecolor((1-strength)*np.ones(3)+strength*tint)
            if value==high:cell.get_text().set_weight('bold')
    fig.text(.035,.055,'Ability mean is the unweighted average of the five driving abilities.',fontsize=11,color='#52677b')
    plt.subplots_adjust(left=.035,right=.975,bottom=.13,top=.76)
    for suffix in ['png','svg']:
        path=assets/f'baseline_results.{suffix}'
        fig.savefig(path,facecolor='white',bbox_inches='tight',pad_inches=.15)
        if suffix=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':main()
