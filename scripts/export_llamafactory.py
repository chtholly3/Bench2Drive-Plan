"""Convert adapter sample PKLs into the original Alpaca-style SFT JSON layout."""
import argparse,json,pickle
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--samples',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args();rows=[]
for f in sorted(a.samples.glob('*.pkl')):
 with f.open('rb') as stream:s=pickle.load(stream)
 if s.get('format')!='llamafactory_alpaca':raise ValueError(f'{f}: not an InstructDriver sample')
 if 'output' not in s['targets']:raise ValueError(f'{f}: regenerate with --include-targets')
 rows.append({**s['inputs'],**s['targets']})
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
print(f'Wrote {len(rows)} SFT samples')
