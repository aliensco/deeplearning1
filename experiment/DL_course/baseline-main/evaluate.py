"""候选节点分类、逐切片框检测与三维代理中心评测。"""
import numpy as np


def box_iou(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(rb-lt, 0).prod(-1)
    area_a = np.maximum(a[:, 2:]-a[:, :2], 0).prod(-1)
    area_b = np.maximum(b[:, 2:]-b[:, :2], 0).prod(-1)
    return inter / np.maximum(area_a[:, None]+area_b[None]-inter, 1e-8)


def classification_metrics(target, prediction, num_classes):
    """计算候选混淆矩阵；BG参与准确率，不参与前景Macro-F1平均。"""
    cm = np.bincount(target*num_classes+prediction,
                     minlength=num_classes*num_classes).reshape(num_classes, num_classes)
    tp = cm.diagonal()
    support = cm.sum(1)
    denominator = cm.sum(0)+support
    f1 = 2*tp / np.maximum(denominator, 1)
    # Macro F1 的类别集合为本集合 GT 中实际出现的前景类；缺失类别不纳入均值。
    foreground_classes = np.flatnonzero(support[1:] > 0)+1
    return dict(node_accuracy=float(tp.sum()/max(cm.sum(), 1)),
                foreground_accuracy=float(tp[1:].sum()/max(support[1:].sum(), 1)),
                foreground_macro_f1=float(f1[foreground_classes].mean()) if len(foreground_classes) else 0.,
                nodes=int(cm.sum()), foreground_nodes=int(support[1:].sum()),
                evaluated_foreground_classes=foreground_classes.tolist(),
                confusion_matrix=cm.tolist())


def detection_counts(boxes, slices, predicted, scores, gold_boxes, gold_slices, gold_classes):
    # 每 CT、每切片、同类别 IoU >= 0.5；置信度降序贪心一对一匹配。
    # 重复预测记 FP，YOLO 完全没有提出的 GT 仍记 FN。无额外阈值或 NMS。
    tp = 0
    used = set()
    for i in np.argsort(-scores, kind='stable'):
        if predicted[i] == 0:
            continue
        candidates = np.flatnonzero((gold_slices == slices[i]) & (gold_classes == predicted[i]))
        candidates = np.array([j for j in candidates if int(j) not in used], dtype=np.int64)
        if len(candidates):
            overlap = box_iou(boxes[i:i+1], gold_boxes[candidates])[0]
            best = int(overlap.argmax())
            if overlap[best] >= 0.5:
                used.add(int(candidates[best]))
                tp += 1
    return dict(tp=tp, fp=int((predicted > 0).sum())-tp, fn=len(gold_classes)-tp,
                gold_detections=len(gold_classes))


def summarize_detection(counts):
    """使用累计TP/FP/FN计算P、R、F1；零分母对应结果为0。"""
    tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
    return dict(counts, slice_precision=tp/max(tp+fp, 1),
                slice_recall=tp/max(tp+fn, 1), slice_f1=2*tp/max(2*tp+fp+fn, 1))


def native_proxy3d(model,probs,case,categories):
    """直接读模型最后一层代理坐标；不将预测框再聚类、融合或序列修复。"""
    labels=probs.argmax(1)
    positions=model.cckagnn.last_proxy_pos.detach().cpu().numpy()
    proxy_labels=model.last_proxy_label_ids.detach().cpu().numpy()
    d=model.last_coordinate_diagnostics
    spacing=np.asarray(case['image_spacing'],np.float64)
    output=[]
    for label,p in zip(proxy_labels,positions):
        if not np.any(labels==label):continue
        raw=p*d['denominator']
        raw[2]=raw[2]/d['gamma']+d['z_origin']
        output.append(dict(category=categories[int(label)],center_mm=(raw*spacing).tolist(),
                           score=float(probs[:,label].max())))
    return output


def proxy3d_counts(predictions,gold,spacing):
    """GT中心为同类别标注切片框中心的三维均值；同类距离<=20mm匹配。"""
    by_class={}
    for key,records in gold.items():
        z=int(key.rsplit('_',1)[-1])
        for g in records:
            if g['category']=='BG' or not g.get('visible',True):continue
            b=np.asarray(g['bbox'],np.float64)
            p=np.array([(b[0]+b[2])/2,(b[1]+b[3])/2,z])*np.asarray(spacing)
            by_class.setdefault(g['category'],[]).append(p)
    centers={c:np.mean(points,axis=0) for c,points in by_class.items()}
    tp=0;errors=[];used=set()
    for pred in predictions:
        c=pred['category']
        if c in centers and c not in used:
            error=float(np.linalg.norm(np.asarray(pred['center_mm'])-centers[c]))
            if error<=20:
                tp+=1;errors.append(error);used.add(c)
    return dict(tp=tp,fp=len(predictions)-tp,fn=len(centers)-tp,gold=len(centers),
                matched_errors_mm=errors)


def candidate_targets(case,gold,categories):
    """生成候选评测标签：同切片IoU>=0.25，贪心一对一匹配，未匹配为BG。"""
    import torch
    from math_utils import IOU,greedy_match
    targets=[]
    for key,records in case['detect_data'].items():
        if not records:continue
        label=np.zeros(len(records),np.int64)
        gold_records=[g for g in gold.get(key,[]) if g['category'] in categories]
        if gold_records:
            # cost=1-IoU；接受cost<=0.75等价于IoU>=0.25。
            cost=1-IOU([g['bbox'] for g in gold_records],[r['bbox'] for r in records])
            rows,cols=greedy_match(cost,0.75)
            for row,col in zip(rows.tolist(),cols.tolist()):label[col]=categories.index(gold_records[row]['category'])
        targets.extend(label.tolist())
    return np.asarray(targets,np.int64)
