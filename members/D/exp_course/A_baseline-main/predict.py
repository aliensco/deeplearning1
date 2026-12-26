"""测试入口：直接输出GNN节点类别及原生代理三维位置，无额外工程后处理。"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from data_loader import load_config,load_cases,read_json
from runtime import setup,load_checkpoint,categories
from evaluate import (classification_metrics,detection_counts,summarize_detection,
                      native_proxy3d,proxy3d_counts,candidate_targets)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config.yaml');p.add_argument('--checkpoint',default=None)
    p.add_argument('--split',choices=['train','public'],default='public')
    p.add_argument('--output-dir',default=None);p.add_argument('--no-evaluate',action='store_true')
    a=p.parse_args();cfg=load_config(a.config);device=setup(cfg)
    model,checkpoint=load_checkpoint(a.checkpoint or Path(cfg['output_dir'])/'last.pt',device)
    cats=categories(cfg['data_dir']);assert cats==checkpoint['categories']
    # 先只读取候选输入；GT不会进入下面的模型前向。
    cases=load_cases(cfg['data_dir'],a.split,with_labels=False)
    out=Path(a.output_dir) if a.output_dir else Path(cfg['output_dir'])/a.split
    out.mkdir(parents=True,exist_ok=True);targets=[];predictions=[];per_case={}
    counts=dict(tp=0,fp=0,fn=0,gold_detections=0);counts3d=dict(tp=0,fp=0,fn=0,gold=0);errors=[]
    with torch.inference_mode():
        for name,case in cases.items():
            (logits,nodes),_=model({name:case})
            # 每行仍对应输入中的一个候选框，保存框、切片号与完整类别概率供诊断。
            probs=logits.softmax(1).cpu().numpy();meta=nodes[:,:23].cpu().numpy()
            pred=probs.argmax(1);score=probs.max(1)
            # 三维代理由末层坐标还原成毫米；只输出有候选被判为该类的代理。
            # 空图（该例零候选）时模型没有前进过 cckagnn，last_proxy_pos / last_coordinate_diagnostics
            # 会是上一例的残留值，必须直接给空列表，否则会把别的病人的代理坐标写进这一例。
            proxy=native_proxy3d(model,probs,case,cats) if nodes.shape[0]>0 else []
            np.savez_compressed(out/f'{name}.npz',probabilities=probs,predicted_class=pred,
                                score=score,boxes=meta[:,7:11],slice_id=meta[:,3].astype(np.int64))
            (out/f'{name}_proxy3d.json').write_text(json.dumps(proxy,indent=2))
            # 默认进入评分分支；--no-evaluate跳过标签读取和所有指标计算。
            if not a.no_evaluate:
                # 预测已保存，再读取GT用于独立评测。
                gold=read_json(Path(cfg['data_dir'])/'labels'/f'{name}.json.gz')
                labels=candidate_targets(case,gold,cats);assert len(labels)==len(pred)
                targets.append(labels);predictions.append(pred)
                records=[(int(s.rsplit('_',1)[-1]),g) for s,items in gold.items() for g in items if g['category']!='BG' and g.get('visible',True)]
                det=detection_counts(meta[:,7:11],meta[:,3].astype(np.int64),pred,score,
                    np.array([g['bbox'] for s,g in records]),np.array([s for s,g in records]),
                    np.array([cats.index(g['category']) for s,g in records]))
                result3d=proxy3d_counts(proxy,gold,case['image_spacing'])
                per_case[name]=dict(slice_detection=det,proxy3d=result3d)
                for k in counts:counts[k]+=det[k]
                for k in counts3d:counts3d[k]+=result3d[k]
                errors.extend(result3d['matched_errors_mm'])
    if not a.no_evaluate:
        # 汇总所有病例的计数后计算集合指标，避免平均病例比例造成权重偏差。
        tp,fp,fn=(counts3d[k] for k in ['tp','fp','fn'])
        metrics=dict(split=a.split,cases=len(cases),**classification_metrics(np.concatenate(targets),np.concatenate(predictions),len(cats)),
            **summarize_detection(counts),proxy3d=dict(counts3d,precision_20mm=tp/max(tp+fp,1),recall_20mm=tp/max(tp+fn,1),
            f1_20mm=2*tp/max(2*tp+fp+fn,1),matched_le_mm=float(np.mean(errors)) if errors else None,
            protocol='native proxy centers; GT mean annotated slice-box centers; class-correct distance <=20mm; not official VerSe'))
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'per_case.json').write_text(json.dumps(per_case,indent=2))
        print(json.dumps({k:v for k,v in metrics.items() if k!='confusion_matrix'},indent=2))
    print(f'Saved predictions: {out}')

if __name__=='__main__':main()
