
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import math as _math

CHARS      = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
BLANK_IDX  = len(CHARS)          # 36
VOCAB_SIZE = len(CHARS) + 1      # 37

BARCODE_TYPES = ['EAN13', 'UPCA', 'CODE128']
NUM_TYPES     = len(BARCODE_TYPES)

_CHAR_TO_IDX = {c: i for i, c in enumerate(CHARS)}

def char_to_idx(c: str) -> int:  return _CHAR_TO_IDX.get(c.upper(), BLANK_IDX)
def idx_to_char(i: int) -> str:  return CHARS[i] if i < len(CHARS) else ''


def ean13_checksum_valid(s):
    if len(s) != 13 or not s.isdigit(): return False
    t = sum(int(d)*(1 if i%2==0 else 3) for i,d in enumerate(s[:12]))
    return (10-(t%10))%10 == int(s[12])

def _ean13_correct(s):
    if len(s) != 13 or not s.isdigit(): return s
    if ean13_checksum_valid(s): return s
    d = list(s)
    for c in '0123456789':
        if ean13_checksum_valid(''.join(d[:12])+c): return ''.join(d[:12])+c
    for pos in range(12):
        orig = d[pos]
        for c in '0123456789':
            if c==orig: continue
            d[pos]=c
            if ean13_checksum_valid(''.join(d)): return ''.join(d)
        d[pos]=orig
    return s

def upca_checksum_valid(s):
    if len(s) != 12 or not s.isdigit(): return False
    t = sum(int(d)*(3 if i%2==0 else 1) for i,d in enumerate(s[:11]))
    return (10-(t%10))%10 == int(s[11])

def _upca_correct(s):
    if len(s) != 12 or not s.isdigit(): return s
    if upca_checksum_valid(s): return s
    d = list(s)
    for c in '0123456789':
        if upca_checksum_valid(''.join(d[:11])+c): return ''.join(d[:11])+c
    for pos in range(11):
        orig = d[pos]
        for c in '0123456789':
            if c==orig: continue
            d[pos]=c
            if upca_checksum_valid(''.join(d)): return ''.join(d)
        d[pos]=orig
    return s

def code128_valid(s):    return len(s)>0 and all(c in _CHAR_TO_IDX for c in s.upper())
def _code128_correct(s): return s.upper()

def checksum_correct(s, bartype):
    if bartype=='EAN13':   return _ean13_correct(s)
    if bartype=='UPCA':    return _upca_correct(s)
    if bartype=='CODE128': return _code128_correct(s)
    return s

def checksum_valid(s, bartype):
    if bartype=='EAN13':   return ean13_checksum_valid(s)
    if bartype=='UPCA':    return upca_checksum_valid(s)
    if bartype=='CODE128': return code128_valid(s)
    return False

def ean13_checksum_correct(s): return _ean13_correct(s)   # backward compat


# ── Building blocks ───────────────────────────────────────────────────────────

class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(nn.Linear(ch,ch//r,bias=False),nn.ReLU(inplace=True),
                                   nn.Linear(ch//r,ch,bias=False),nn.Sigmoid())
    def forward(self,x):
        b,c,_,_=x.size(); return x*self.fc(self.pool(x).view(b,c)).view(b,c,1,1)

class ResBlock(nn.Module):
    def __init__(self,in_ch,out_ch,stride=1,dilation=1,use_se=True):
        super().__init__()
        pad=dilation
        self.conv1=nn.Conv2d(in_ch,out_ch,3,stride=stride,padding=pad,dilation=dilation,bias=False)
        self.bn1=nn.BatchNorm2d(out_ch)
        self.conv2=nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False)
        self.bn2=nn.BatchNorm2d(out_ch)
        self.se=SEBlock(out_ch) if use_se else nn.Identity()
        self.relu=nn.ReLU(inplace=True)
        self.shortcut=nn.Sequential()
        if stride!=1 or in_ch!=out_ch:
            self.shortcut=nn.Sequential(nn.Conv2d(in_ch,out_ch,1,stride=stride,bias=False),
                                         nn.BatchNorm2d(out_ch))
    def forward(self,x):
        out=self.relu(self.bn1(self.conv1(x)))
        out=self.bn2(self.conv2(out))
        return self.relu(self.se(out)+self.shortcut(x))


class BarcodeBackbone(nn.Module):
    def __init__(self,img_h=128):
        super().__init__()
        self.stem=nn.Sequential(
            nn.Conv2d(1,32,3,stride=1,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),
            nn.Conv2d(32,64,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.stage1=nn.Sequential(ResBlock(64,64,stride=2),ResBlock(64,64))
        self.stage2=nn.Sequential(ResBlock(64,128,stride=2),ResBlock(128,128))
        self.stage3=nn.Sequential(ResBlock(128,256,stride=1,dilation=1),
                                   ResBlock(256,256,stride=1,dilation=2),
                                   ResBlock(256,256,stride=1,dilation=4))
        self.height_pool=nn.AdaptiveAvgPool2d((1,None))
        self.proj=nn.Conv2d(256,256,1)

    def forward(self,x):
        x=self.stem(x)
        x=self.stage1(x)
        feat_fine=self.stage2(x)            # (B,128,H/8,W/8)
        feat_coarse=self.stage3(feat_fine)  # (B,256,H/8,W/8)
        feat_ctc=self.proj(self.height_pool(feat_coarse))  # (B,256,1,W/8)
        return feat_fine, feat_coarse, feat_ctc

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=512,dropout=0.1):
        super().__init__()
        self.dropout=nn.Dropout(p=dropout)
        pe=torch.zeros(max_len,d_model)
        pos=torch.arange(0,max_len).unsqueeze(1).float()
        div=torch.exp(torch.arange(0,d_model,2).float()*(-9.21034/d_model))
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer('pe',pe.unsqueeze(0))
    def forward(self,x): return self.dropout(x+self.pe[:,:x.size(1)])


class TransformerCTCDecoder(nn.Module):
    def __init__(self,in_channels=256,d_model=256,nhead=8,num_layers=4,
                 dim_ff=512,dropout=0.1,vocab_size=VOCAB_SIZE):
        super().__init__()
        self.input_proj=nn.Linear(in_channels,d_model) if in_channels!=d_model else nn.Identity()
        self.pos_enc=PositionalEncoding(d_model,dropout=dropout)
        enc_layer=nn.TransformerEncoderLayer(d_model=d_model,nhead=nhead,dim_feedforward=dim_ff,
                                              dropout=dropout,activation='gelu',
                                              batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(enc_layer,num_layers=num_layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d_model)
        self.fc=nn.Linear(d_model,vocab_size)
    def forward(self,x):
        B,C,_,W=x.shape
        x=x.squeeze(2).permute(0,2,1)
        x=self.pos_enc(self.input_proj(x))
        x=F.log_softmax(self.fc(self.norm(self.transformer(x))),dim=2)
        return x.permute(1,0,2)

class CTCDecoder(nn.Module):
    def __init__(self,in_channels=256,hidden=256,num_layers=2,vocab_size=VOCAB_SIZE):
        super().__init__()
        self.rnn=nn.LSTM(in_channels,hidden,num_layers=num_layers,batch_first=True,
                          bidirectional=True,dropout=0.2 if num_layers>1 else 0.0)
        self.fc=nn.Linear(hidden*2,vocab_size)
    def forward(self,x):
        B,C,_,W=x.shape; x=x.squeeze(2).permute(0,2,1)
        x,_=self.rnn(x); return F.log_softmax(self.fc(x),dim=2).permute(1,0,2)


class TypeClassifier(nn.Module):
    def __init__(self,in_channels=256,num_classes=NUM_TYPES):
        super().__init__()
        self.struct_conv=nn.Sequential(
            nn.Conv2d(in_channels,128,(1,7),padding=(0,3),bias=False),
            nn.BatchNorm2d(128),nn.ReLU(inplace=True),
            nn.Conv2d(128,64,(1,5),padding=(0,2),bias=False),
            nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.gap=nn.AdaptiveAvgPool2d(1)
        self.gmp=nn.AdaptiveMaxPool2d(1)
        self.mlp=nn.Sequential(nn.Linear(192,128),nn.ReLU(inplace=True),
                                nn.Dropout(0.4),nn.Linear(128,num_classes))

    def forward(self,feat_coarse):
        x   = self.struct_conv(feat_coarse)              # (B,64,H',W')
        gap = self.gap(x).flatten(1)                     # (B,64)
        gmp = self.gmp(x).flatten(1)                     # (B,64)
        xh  = x.mean(dim=2,keepdim=True)                 # (B,64,1,W')
        grad = ((xh[:,:,:,1:]-xh[:,:,:,:-1])**2).mean(dim=[2,3])  # (B,64)
        return self.mlp(torch.cat([gap,gmp,grad],dim=1))

class DetectionHead(nn.Module):
    def __init__(self,in_channels=128):
        super().__init__()
        self.conv=nn.Sequential(
            nn.Conv2d(in_channels,128,3,padding=1,bias=False),
            nn.BatchNorm2d(128),nn.ReLU(inplace=True),
            nn.Conv2d(128,64,3,padding=1,bias=False),
            nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.reg_head=nn.Conv2d(64,4,1)   # cx,cy,w,h  sigmoid-normalised
        self.obj_head=nn.Conv2d(64,1,1)   # objectness logit

    def forward(self,feat_fine):
        x=self.conv(feat_fine)
        return torch.sigmoid(self.reg_head(x)), self.obj_head(x)

    @staticmethod
    def decode_predictions(reg,obj,obj_thresh=0.5):
        B=reg.shape[0]; scores=torch.sigmoid(obj).squeeze(1)
        results=[]
        for b in range(B):
            mask=scores[b]>obj_thresh
            if mask.sum()==0:
                results.append({'boxes':torch.zeros(0,4),'scores':torch.zeros(0)}); continue
            s=scores[b][mask]; r=reg[b].permute(1,2,0)[mask]
            keep=_horizontal_nms(r,s)
            results.append({'boxes':r[keep],'scores':s[keep]})
        return results

def _horizontal_nms(boxes,scores,iou_thresh=0.4):
    if boxes.shape[0]==0: return torch.zeros(0,dtype=torch.long)
    x1=boxes[:,0]-boxes[:,2]/2; x2=boxes[:,0]+boxes[:,2]/2
    order=scores.argsort(descending=True); keep=[]
    while order.numel()>0:
        i=order[0].item(); keep.append(i)
        if order.numel()==1: break
        rest=order[1:]
        inter=(torch.min(x2[i],x2[rest])-torch.max(x1[i],x1[rest])).clamp(min=0)
        union=(x2[i]-x1[i])+(x2[rest]-x1[rest])-inter
        order=rest[inter/(union+1e-6)<=iou_thresh]
    return torch.tensor(keep,dtype=torch.long)

class BarcodeDecoder(nn.Module):
    def __init__(self,img_h=128,decoder_type='transformer',
                 d_model=256,nhead=8,num_layers=4,use_detection=True):
        super().__init__()
        self.backbone=BarcodeBackbone(img_h=img_h)
        self.decoder_type=decoder_type
        self.use_detection=use_detection
        if decoder_type=='transformer':
            self.ctc_head=TransformerCTCDecoder(256,d_model,nhead,num_layers,d_model*2,0.1,VOCAB_SIZE)
        else:
            self.ctc_head=CTCDecoder(256,d_model,num_layers,VOCAB_SIZE)
        self.type_head=TypeClassifier(256,NUM_TYPES)
        if use_detection:
            self.det_head=DetectionHead(128)

    def forward(self,x):
        feat_fine,feat_coarse,feat_ctc=self.backbone(x)
        out={'ctc_logits':self.ctc_head(feat_ctc),
             'type_logits':self.type_head(feat_coarse),
             'features':feat_coarse}
        if self.use_detection:
            reg,obj=self.det_head(feat_fine)
            out['det_reg']=reg; out['det_obj']=obj
        return out

    def decode(self,x,use_beam=True,beam_width=10,apply_checksum=True):
        self.eval()
        with torch.no_grad(): out=self.forward(x)
        decoded=(beam_search_ctc(out['ctc_logits'],beam_width)
                 if use_beam else greedy_ctc_decode(out['ctc_logits']))
        type_preds=[BARCODE_TYPES[t] for t in out['type_logits'].argmax(dim=1).tolist()]
        if apply_checksum:
            decoded=[checksum_correct(d,t) for d,t in zip(decoded,type_preds)]
        return decoded,type_preds


def greedy_ctc_decode(log_probs):
    T,B,V=log_probs.shape; blank=V-1; pred=log_probs.argmax(dim=2); results=[]
    for b in range(B):
        prev,chars=-1,[]
        for idx in pred[:,b].tolist():
            if idx!=blank and idx!=prev and idx<len(CHARS): chars.append(CHARS[idx])
            prev=idx
        results.append(''.join(chars))
    return results

def beam_search_ctc(log_probs,beam_width=10):
    T,B,V=log_probs.shape; blank=V-1; probs=log_probs.exp().cpu().numpy(); results=[]
    for b in range(B):
        beams=[((),0.0,0.0)]
        for t in range(T):
            p=probs[t,b]; new_beams={}
            for prefix,p_b,p_nb in beams:
                total=_math.log(_math.exp(p_b)+_math.exp(p_nb)+1e-30)
                k=(prefix,True); v=total+_math.log(p[blank]+1e-30)
                if k not in new_beams or new_beams[k]<v: new_beams[k]=v
                for c in range(V-1):
                    lp=_math.log(p[c]+1e-30); k2=(prefix+(c,),False)
                    np2=(p_b+lp) if (prefix and prefix[-1]==c) else (total+lp)
                    if k2 not in new_beams or new_beams[k2]<np2: new_beams[k2]=np2
            merged={}
            for (prefix,ib),lp in new_beams.items():
                if prefix not in merged: merged[prefix]=(-1e30,-1e30)
                pb,pnb=merged[prefix]
                merged[prefix]=(max(pb,lp),pnb) if ib else (pb,max(pnb,lp))
            scored=sorted([(p,_math.log(_math.exp(pb)+_math.exp(pnb)+1e-30))
                            for p,(pb,pnb) in merged.items()],key=lambda x:-x[1])[:beam_width]
            beams=[(p,merged[p][0],merged[p][1]) for p,_ in scored]
        best=max(beams,key=lambda x:_math.log(_math.exp(x[1])+_math.exp(x[2])+1e-30))[0]
        results.append(''.join(CHARS[i] for i in best if i<len(CHARS)))
    return results


class DetectionLoss(nn.Module):
    def __init__(self,alpha=0.25,gamma=2.0):
        super().__init__(); self.alpha=alpha; self.gamma=gamma

    def focal_bce(self,pred,target):
        p=torch.sigmoid(pred); bce=F.binary_cross_entropy_with_logits(pred,target,reduction='none')
        pt=target*p+(1-target)*(1-p); w=self.alpha*target+(1-self.alpha)*(1-target)
        return (w*(1-pt)**self.gamma*bce).mean()

    def forward(self,reg,obj,gt_boxes,has_box):
        B,_,Hf,Wf=reg.shape; device=reg.device
        obj_target=torch.zeros(B,1,Hf,Wf,device=device)
        reg_target=torch.zeros(B,4,Hf,Wf,device=device)
        pos_mask  =torch.zeros(B,1,Hf,Wf,dtype=torch.bool,device=device)
        for b in range(B):
            if not has_box[b]: continue
            cx,cy,w,h=gt_boxes[b]
            xs=(torch.arange(Wf,device=device)+0.5)/Wf
            ys=(torch.arange(Hf,device=device)+0.5)/Hf
            gx,gy=torch.meshgrid(xs,ys,indexing='xy')
            inside=((gx>cx-w/2)&(gx<cx+w/2)&(gy>cy-h/2)&(gy<cy+h/2))
            obj_target[b,0][inside]=1.0
            for k,v in enumerate([cx,cy,w,h]): reg_target[b,k][inside]=v
            pos_mask[b,0][inside]=True
        obj_loss=self.focal_bce(obj,obj_target)
        if pos_mask.sum()>0:
            reg_loss=F.smooth_l1_loss(reg[pos_mask.expand_as(reg)].view(-1,4),
                                       reg_target[pos_mask.expand_as(reg_target)].view(-1,4))
        else:
            reg_loss=torch.tensor(0.0,device=device)
        return {'obj_loss':obj_loss,'reg_loss':reg_loss,'det_loss':obj_loss+reg_loss}


class BarcodeLoss(nn.Module):
    """label_smoothing on type head prevents EAN-13 majority-class collapse."""
    def __init__(self,ctc_weight=1.0,type_weight=0.3,det_weight=0.5,label_smoothing=0.1):
        super().__init__()
        self.ctc_loss =nn.CTCLoss(blank=BLANK_IDX,reduction='mean',zero_infinity=True)
        self.type_loss=nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.det_loss =DetectionLoss()
        self.ctc_w=ctc_weight; self.type_w=type_weight; self.det_w=det_weight

    def forward(self,outputs,targets,target_lengths,type_labels,
                input_lengths=None,gt_boxes=None,has_box=None):
        ctc_logits=outputs['ctc_logits']; type_logits=outputs['type_logits']
        T,B,_=ctc_logits.shape
        if input_lengths is None: input_lengths=torch.full((B,),T,dtype=torch.long)
        ctc=self.ctc_loss(ctc_logits,targets,input_lengths,target_lengths)
        typ=self.type_loss(type_logits,type_labels)
        loss=self.ctc_w*ctc+self.type_w*typ
        det_losses={}
        if 'det_reg' in outputs and gt_boxes is not None and has_box is not None:
            det_losses=self.det_loss(outputs['det_reg'],outputs['det_obj'],gt_boxes,has_box)
            loss=loss+self.det_w*det_losses['det_loss']
        return {'loss':loss,'ctc_loss':ctc,'type_loss':typ,**det_losses}


def export_onnx(checkpoint_path='barcode_best.pth', output_path='barcode.onnx',
                img_h=128, img_w=256, opset=17):

    import os
    device=torch.device('cpu')
    model=BarcodeDecoder(img_h=img_h,decoder_type='transformer',use_detection=True).to(device)
    if os.path.exists(checkpoint_path):
        ckpt=torch.load(checkpoint_path,map_location=device)
        model.load_state_dict(ckpt['model_state'])
        print(f"Loaded {checkpoint_path}  val_acc={ckpt.get('val_acc','?')}")
    else:
        print(f"Warning: {checkpoint_path} not found — exporting random weights")
    model.eval()
    dummy=torch.zeros(1,1,img_h,img_w)
    torch.onnx.export(model,dummy,output_path,opset_version=opset,
        input_names=['images'],
        output_names=['ctc_logits','type_logits','det_reg','det_obj'],
        dynamic_axes={'images':{0:'batch'},'ctc_logits':{0:'time',1:'batch'},
                      'type_logits':{0:'batch'},'det_reg':{0:'batch'},'det_obj':{0:'batch'}})
    print(f"Exported → {output_path}  ({os.path.getsize(output_path)/1e6:.1f} MB)")


def model_summary(model):
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}")
    print(f"  BarcodeDecoder  decoder={getattr(model,'decoder_type','?')}")
    print(f"  Types: {BARCODE_TYPES}  |  Vocab: {len(CHARS)} chars + blank = {VOCAB_SIZE}")
    print(f"  Total params: {total:,}  |  Trainable: {trainable:,}")
    print(f"{'='*60}\n")


if __name__=='__main__':
    device='cuda' if torch.cuda.is_available() else 'cpu'
    m=BarcodeDecoder(img_h=128,use_detection=True).to(device)
    model_summary(m)
    x=torch.randn(2,1,128,256).to(device)
    o=m(x)
    for k,v in o.items():
        if hasattr(v,'shape'): print(f"  {k}: {tuple(v.shape)}")