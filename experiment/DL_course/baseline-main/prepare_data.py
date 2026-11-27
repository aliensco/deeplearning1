"""新检测器缓存转换为课程输入/标签目录，用于数据集与检测器替换。"""
import argparse,gzip,hashlib,json
from pathlib import Path
from data_loader import read_json

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True);p.add_argument('--splits-dir',required=True);p.add_argument('--categories',default='data/categories.json');p.add_argument('--output',required=True);a=p.parse_args()
 raw={k.removesuffix('.nii.gz'):v for k,v in read_json(a.cache).items()};out=Path(a.output);cats=read_json(a.categories)
 if out.exists():raise FileExistsError('请指定新目录，勿覆盖原数据')
 groups={s:(Path(a.splits_dir)/f'{s}.txt').read_text().splitlines() for s in ['train','public']};flat=sum(groups.values(),[]);assert len(flat)==len(set(flat)),'划分需互斥'
 for n in flat:
  assert n in raw and 'gold_data' in raw[n],n
  for ds in raw[n]['detect_data'].values():
   for d in ds:assert len(d['semantic_feature'])==256 and len(d['class_logits'])==len(cats)
 for part in ['inputs','labels','splits']:(out/part).mkdir(parents=True)
 hashes={};summary={}
 for s,ns in groups.items():
  (out/'splits'/f'{s}.txt').write_text('\n'.join(ns)+'\n');count=0
  for n in ns:
   c=dict(raw[n]);gold=c.pop('gold_data');count+=sum(map(len,c['detect_data'].values()))
   for part,obj in [('inputs',c),('labels',gold)]:
    f=out/part/f'{n}.json.gz';f.write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0));hashes[str(f.relative_to(out))]=hashlib.sha256(f.read_bytes()).hexdigest()
  summary[s]=dict(cases=len(ns),nodes=count)
 (out/'categories.json').write_text(json.dumps(cats,indent=2));(out/'manifest.json').write_text(json.dumps(dict(summary=summary,files_sha256=hashes),indent=2));print(summary)
if __name__=='__main__':main()
