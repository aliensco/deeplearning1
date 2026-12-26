
import math
import torch
import numpy as np

# from scipy.spatial.distance import pdist

class Vertebrae(object):
    def __init__(self, 
                 label=0, 
                 keypoints=torch.zeros(6, 2), 
                 score=1.0, 
                 visible=True,
                 feature=[]):
        self.label = int(label) if label > -1 else (torch.argmax(feature) if feature else 0)
        self.keypoints = keypoints.view(-1, 2) if torch.is_tensor(keypoints) else torch.tensor(keypoints, dtype=torch.float32).view(-1,2)
        self.score = score
        self.visible = visible             
        if len(feature):
            self.feature = feature.view(1, -1) if torch.is_tensor(feature) else torch.tensor(feature, dtype=torch.float32).view(1,-1)  
        else:
            self.feature = torch.zeros(1, 28)
            self.feature[0, self.label] = 1.0

    @property
    def bbox(self, mode="xyxy"):
        kpts = self.keypoints.view(-1, 2)    
        box = torch.tensor([kpts[:,0].min(), kpts[:,1].min(), kpts[:,0].max(), kpts[:,1].max()])    
          
        if mode == "tlwh":
            box = torch.cat((box[:2], box[2:]-box[:2]), dim=-1)        
        elif mode == "xywh":
            box = torch.cat(((box[:2]+box[2:])/2, box[2:]-box[:2]), dim=-1) 
        return box

    @property
    def polygon_area(self):
        A = 0.0
        pt1 = self.keypoints[-1]
        for pt2 in self.keypoints:
            A += (pt1[1]*pt2[0]-pt1[0]*pt2[1])
            pt1 = pt2
        return abs(A)/2

    @property
    def bbox_area(self):
        return (self.bbox[2] - self.bbox[0])*(self.bbox[3] - self.bbox[1])    

    @property
    def centroid(self):
        eps = 1e-10
        A = self.polygon_area + eps
        cx = cy = 0.0  
        pt1 = self.keypoints[-1]
        for pt2 in self.keypoints:
            cx += ((pt2[0]+pt1[0])*(pt2[1]*pt1[0]-pt2[0]*pt1[1]))
            cy += ((pt2[1]+pt1[1])*(pt2[1]*pt1[0]-pt2[0]*pt1[1]))
            pt1 = pt2
        if cx == 0 and cy == 0:
            cx = torch.mean(self.keypoints[:, 0])*6*A
            cy = torch.mean(self.keypoints[:, 1])*6*A
        return cx/(6*A), cy/(6*A)

    @property
    def AnteriorHeight(self):
        x1, y1 = self.keypoints[0]  
        x2, y2 = self.keypoints[-1]         
        return ((x2-x1)**2+(y2-y1)**2)**0.5

    @property
    def MiddleHeight(self):
        x1, y1 = self.keypoints[1]  
        x2, y2 = self.keypoints[-2]         
        return ((x2-x1)**2+(y2-y1)**2)**0.5
    
    @property
    def PosteriorHeight(self):
        x1, y1 = self.keypoints[2]  
        x2, y2 = self.keypoints[-3]         
        return ((x2-x1)**2+(y2-y1)**2)**0.5    

    @property
    def AverageHeight(self):              
        #return (self.AnteriorHeight+self.MiddleHeight+self.PosteriorHeight)/3
        return (self.AnteriorHeight+self.PosteriorHeight)/2

    def Contains(self, pt_in=[0, 0]):
        #判断一个点是否包含在这个多边形中
        x, y = pt_in
        result = False
        x1, y1 = self.keypoints[-1]
        for x2, y2 in self.keypoints:
            if (x, y) in [(x1, y1), (x2, y2)]:
                return True
            if (y2 > y) != (y1 > y):
                x3 = x2 + (y - y2) * (x1 - x2) / (y1 - y2)
                if x == x3:
                    return True
                if x < x3:
                    result = not result
            x1, y1 = x2, y2
        return result

    def IOU(self, bbox):
        #返回指定bbox与本实例的交并比
        return IOU(self.bbox, bbox, iou_type="iou")

    def Move(self, value=[0, 0]):
        #value=(x, y), x<0是向左移动，x>0是向右移动，y<0是向上移动， y>0是向下移动
        value = torch.tensor(value)
        self.keypoints += value

    def Resize(self, value=[0, 0]):
        value = torch.tensor(value)
        self.keypoints[:, 0] = self.keypoints[:, 0]*value[0]
        self.keypoints[:, 1] = self.keypoints[:, 1]*value[1]

def IOU(a, b, iou_type = "iou", mode = "xyxy"):
        """
        Parameters
        ----------
        a: (N, 4) ndarray of float or tensor
        b: (K, 4) ndarray of float or tensor
        iou_type: str, ["iou","giou","diou","ciou","eiou"]
        Returns
        -------
        IoUs: (N, K) ndarray of overlap between boxes and query_boxes
        """

        # Ensure inputs are tensors
        a = torch.as_tensor(a, dtype=torch.float32)
        b = torch.as_tensor(b, dtype=torch.float32)   

        # a = a.view(-1,4)
        # b = b.view(-1,4)

        a = ConvertCoords(a, mode=f"{mode}2xyxy")
        b = ConvertCoords(b, mode=f"{mode}2xyxy")

        # Calculate dimensions
        width_a, height_a = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]  # [N]
        width_b, height_b = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]  # [K]

        area_a = width_a * height_a  # [N]
        area_b = width_b * height_b  # [K]

        # Calculate intersection
        inter_width = torch.clamp(torch.min(a[:, 2][:, None], b[:, 2]) - torch.max(a[:, 0][:, None], b[:, 0]), min=0)
        inter_height = torch.clamp(torch.min(a[:, 3][:, None], b[:, 3]) - torch.max(a[:, 1][:, None], b[:, 1]), min=0)
        inter_area = inter_width * inter_height  # [N, K]

        # Calculate union
        union_area = torch.unsqueeze(area_a, dim=1) + area_b - inter_area  # [N, K]
        union_area = torch.clamp(union_area, min=1e-8)  # Avoid division by zero

        # Calculate IoU
        IoUs = inter_area / union_area  # [N, K]

        if iou_type == "diou" or iou_type == "ciou":
            c_w = torch.max(torch.unsqueeze(a[:, 2], dim=1), b[:, 2]) - torch.min(torch.unsqueeze(a[:, 0], 1), b[:, 0])  #最小闭包区域的width
            c_h = torch.max(torch.unsqueeze(a[:, 3], dim=1), b[:, 3]) - torch.min(torch.unsqueeze(a[:, 1], 1), b[:, 1])  #最小闭包区域的height
            c2 = c_w**2 + c_h**2
            rho2 = ((b[:,0]+b[:,2]-torch.unsqueeze(a[:, 0], 1)-torch.unsqueeze(a[:, 2], dim=1))**2+(b[:,1]+b[:,3]-torch.unsqueeze(a[:, 1], 1)-torch.unsqueeze(a[:, 3], dim=1))**2)/4  #中心距离
            alpha = 1e-8
            if iou_type == "ciou":
                v = (4/math.pi**2)*torch.pow(torch.atan(b_w/b_h)-torch.unsqueeze(torch.atan(a_w/a_h),dim=1),2)
                with torch.no_grad():
                    alpha = v**2/(v-IoUs+(1+1e-8))
            IoUs = IoUs - rho2/(c2+alpha)
        elif iou_type == "giou":
            cw = torch.max(a[:, 2], b[:, 2]) - torch.min(a[:, 0], b[:, 0])  #最小闭包区域的width
            ch = torch.max(a[:, 3], b[:, 3]) - torch.min(a[:, 1], b[:, 1])  #最小闭包区域的height
            c_area = cw*ch
            IoUs = IoUs - (c_area-u_area)/c_area       

        if type=="ndarray":
            IoUs = np.array(IoUs)
        return IoUs

# def SIM(a, b, metric = "cosine"):
#         """
#         Parameters
#         ----------
#         a: list
#         b: list
#         metric: str, "braycurtis", "canberra", "chebyshev", "cityblock", "correlation", "cosine", "dice", "euclidean", "hamming", "jaccard", "kulsinski", "mahalanobis", "matching", "minkowski", "rogerstanimoto", "russellrao", "seuclidean", "sokalmichener", "sokalsneath", "sqeuclidean", "yule".
#         Returns
#         -------
#         sims: (N, K) ndarray of similarity between a and b
#         """
#         sims = np.zeros((len(a),len(b)))
#         for i, va in enumerate(a):
#             for j, vb in enumerate(b):
#                 data = np.vstack([va.feature, vb.feature])
#                 sims[i, j] = pdist(data, "cosine")
      
#         return 1-sims

def OKS(dks, gks, gt_bboxes, sigmas):
    """
    parameters
    ----------
    ka: (n, m) list [[x1,y1,x2,y2,x3,y3,...]]
    kb: (k, m) list [[x1,y1,x2,y2,x3,y3,...]]
    returns
    -------
    oks: (n, k) compute oks between each detection and ground truth object
    """
            
    # dimention here should be NxK

    oks = np.zeros((len(dks), len(gks)))   #[N, K]
    vars = (sigmas * 2)**2
    k = len(sigmas)

    # compute oks between each detection and ground truth object
    for j, gk in enumerate(gks):
        # create bounds for ignore regions(double the gt bbox)
        g = np.array(gk)
        xg = g[0::2]; 
        yg = g[1::2]; 
        
        bb = gt_bboxes[j]
        gt_area = (bb[0] - bb[2])*(bb[1] - bb[3])
        for i, dk in enumerate(dks):
            d = np.array(dk)
            xd = d[0::2]; 
            yd = d[1::2]
            
            # measure the per-keypoint distance if keypoints visible
            dx = xd - xg
            dy = yd - yg
           
            e = (dx**2 + dy**2) / vars / (gt_area+np.spacing(1)) / 2
            #exp = np.exp(-e)
            value = np.sum(np.exp(-e)) / e.shape[0]
            oks[i, j] = value if value > 0.0001 else 0
    return oks

def ConvertCoords(bboxes, mode="xyxy2tlwh"):
    assert mode in ["xyxy2tlwh","tlwh2xyxy","xyxy2xywh","xywh2xyxy","tlwh2xywh","xywh2tlwh","xyxy2xyxy","xywh2xywh","tlwh2tlwh"], "mode is not recognize"

    if bboxes.shape[0]:
        # bboxes = bboxes.reshape(-1, 4)
        if mode == "xyxy2tlwh":
            bboxes = np.concatenate((bboxes[...,:2], bboxes[...,2:]-bboxes[...,:2]),axis=-1) 
        elif mode == "tlwh2xyxy":
            bboxes = np.concatenate((bboxes[...,:2], bboxes[...,:2]+bboxes[...,2:]),axis=-1)
        elif mode == "xyxy2xywh":
            bboxes = np.concatenate(((bboxes[...,:2]+bboxes[...,2:])/2, bboxes[...,2:]-bboxes[...,:2]),axis=-1) 
        elif mode == "xywh2xyxy":
            bboxes = np.concatenate((bboxes[...,:2]-bboxes[...,2:]/2, bboxes[...,:2]+bboxes[...,2:]/2),axis=-1)
        elif mode == "tlwh2xywh":
            bboxes = np.concatenate((bboxes[...,:2]+bboxes[...,2:]/2, bboxes[...,2:]),axis=-1)
        elif mode == "xywh2tlwh":
            bboxes = np.concatenate((bboxes[...,:2]-bboxes[...,2:]/2, bboxes[...,2:]),axis=-1)
        else:
            bboxes = bboxes 
    else:
        bboxes = bboxes 
    if type=="ndarray":
        bboxes = np.array(bboxes)
    return bboxes