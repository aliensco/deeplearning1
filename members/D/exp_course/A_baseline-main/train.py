"""GNN训练入口；读取完整train集合并保存最后一轮权重。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import torch
from data_loader import load_config,load_cases
from runtime import setup,build,categories


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config.yaml');a=p.parse_args()
    cfg=load_config(a.config);device=setup(cfg);cats=categories(cfg['data_dir'])
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    if (out/'last.pt').exists():raise FileExistsError('请更改 config.yaml 的 output_dir，保留旧实验')
    # 训练只载入train清单；标签用于分类损失和监督关系构造。
    data=load_cases(cfg['data_dir'],'train',with_labels=True);names=list(data)
    # 此入口不载入已有权重，按本次种子初始化 GNN。
    model=build(cfg,cats,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['train']['learning_rate'],weight_decay=cfg['train']['weight_decay'])
    generator=torch.Generator().manual_seed(cfg['seed']);history=[];started=time.perf_counter()
    print(f'TRAIN: {len(names)} CTs, parameters={sum(p.numel() for p in model.parameters())}, device={device}',flush=True)
    for epoch in range(1,cfg['train']['epochs']+1):
        # 每轮置乱病例顺序，独立的生成器让病例次序可按种子重现。
        model.train();order=torch.randperm(len(names),generator=generator).tolist()
        total,ce,correct,count,steps=0.,0.,0,0,0;bs=cfg['train']['batch_size']
        for start in range(0,len(names),bs):
            batch={names[i]:data[names[i]] for i in order[start:start+bs]}
            optimizer.zero_grad(set_to_none=True)
            # logits为类别得分；nodes[:,4]为GT标签，loss由分类与关系损失构成。
            (logits,nodes),loss=model(batch)
            # 空图：该例检测器一个候选都没有，模型在 build 阶段就返回空输出，
            # 既没有梯度也没有 last_loss_components，跳过这一步即可（VerSe 上不会出现，
            # CTSpine1K 的 4 例 COVID 会出现）。
            if nodes.shape[0]==0:
                continue
            if not torch.isfinite(loss):raise FloatingPointError('损失非有限')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['train']['grad_clip'],error_if_nonfinite=True)
            optimizer.step()
            total+=float(loss.detach());ce+=float(model.last_loss_components['classification']);steps+=1
            correct+=int((logits.argmax(1)==nodes[:,4].long()).sum());count+=len(nodes)
        row=dict(epoch=epoch,train_loss=total/steps,classification_loss=ce/steps,train_accuracy=correct/max(count,1),seconds=time.perf_counter()-started)
        history.append(row);print(json.dumps(row),flush=True)
    payload=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},config=cfg,categories=cats,epoch=cfg['train']['epochs'])
    # 保存固定最后一轮，配套配置与类别顺序一并写入权重。
    torch.save(payload,out/'last.pt')
    with (out/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    meta=dict(config=cfg,device=str(device),torch=str(torch.__version__),parameters=sum(p.numel() for p in model.parameters()),train_cases=len(names),seconds=time.perf_counter()-started,
              checkpoint_sha256=hashlib.sha256((out/'last.pt').read_bytes()).hexdigest(),
              source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    print(f'Saved {out}/last.pt',flush=True)

if __name__=='__main__':main()
