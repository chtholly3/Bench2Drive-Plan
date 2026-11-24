"""Typeset the benchmark results using LaTeX booktabs; export PNG and SVG."""
from pathlib import Path
import csv
import subprocess
import tempfile
import re


def main():
    assets=Path(__file__).resolve().parents[1]/'assets'
    with (assets/'baseline_results.csv').open() as stream:
        rows=list(csv.reader(stream))[1:]
    scores=[[float(value) for value in row[1:]] for row in rows]
    maxima=[max(column) for column in zip(*scores)]
    body=[]
    for i,(row,values) in enumerate(zip(rows,scores)):
        if i%2==0:body.append(r'\rowcolor{stripe}')
        cells=[row[0]]
        for value,best in zip(values,maxima):
            text=f'{value:.2f}'
            cell=r'\textbf{'+text+'}' if value==best else text
            if len(cells) in [1,2]:cell=r'\cellcolor{overall}'+cell
            cells.append(cell)
        body.append(' & '.join(cells)+r'\\')
    source=r'''\documentclass[border=7pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{tgheros}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{booktabs}
\usepackage[table]{xcolor}
\usepackage{microtype}
\definecolor{ink}{HTML}{202020}
\definecolor{muted}{HTML}{666666}
\definecolor{stripe}{HTML}{F7F7F7}
\definecolor{overall}{HTML}{ECECEC}
\begin{document}
\color{ink}
\fontsize{10.5}{13}\selectfont
\setlength{\tabcolsep}{4.5pt}
\renewcommand{\arraystretch}{1.50}
\begin{tabular}{lcc@{\hspace{12pt}}cccccc}
\toprule[0.9pt]
& \multicolumn{2}{>{\columncolor{overall}}c@{\hspace{12pt}}}{\color{muted}\fontsize{8.5}{10}\selectfont\textls[70]{OVERALL}}
& \multicolumn{6}{c}{\color{muted}\fontsize{8.5}{10}\selectfont\textls[70]{DRIVING ABILITIES}}\\[-4pt]
\cmidrule(lr){2-3}\cmidrule(lr){4-9}
Method & \cellcolor{overall}DS $\uparrow$ & \cellcolor{overall}SR $\uparrow$ & Overtaking & Merging & Emergency brake & Give way & Traffic signs & Mean \\
\midrule[0.5pt]
'''+ '\n'.join(body)+r'''
\bottomrule[0.9pt]
\end{tabular}
\end{document}
'''
    tex=assets/'baseline_results.tex';tex.write_text(source)
    with tempfile.TemporaryDirectory(prefix='b2d-table-') as directory:
        subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',
                        '-output-directory='+directory,str(tex)],check=True,capture_output=True)
        pdf=Path(directory)/'baseline_results.pdf'
        subprocess.run(['pdftoppm','-png','-scale-to','2000','-singlefile',
                        str(pdf),str(assets/'baseline_results')],check=True)
        svg=assets/'baseline_results.svg'
        subprocess.run(['pdftocairo','-svg',str(pdf),str(svg)],check=True)
        raw=svg.read_text()
        def themed(background, dark=False):
            value=raw
            if dark:
                colors={32:'#e6edf3',102:'#a6b0bc',247:'#171d25',236:'#29323e'}
                def recolor(match):
                    channel=round(float(match.group(2).split(',')[0].strip().rstrip('%'))*2.55)
                    color='#536172' if match.group(1)=='stroke' else colors.get(channel,'#e6edf3')
                    return match.group(1)+':'+color
                value=re.sub(r'(fill|stroke):rgb\(([^)]*)\)',recolor,value)
            value=re.sub(r'(<svg\b[^>]*>)',lambda m:m.group(1)+
                '<title>Planner results: overall performance and driving abilities.</title>'+
                f'<rect width="100%" height="100%" fill="{background}"/>',value,count=1)
            return '\n'.join(line.rstrip() for line in value.splitlines())+'\n'
        svg.write_text(themed('#ffffff'))
        (assets/'baseline_results_dark.svg').write_text(themed('#0d1117',dark=True))


if __name__=='__main__':main()
