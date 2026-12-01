"""B14 standalone binary ET SegResNet and verified B9* weight transfer."""
from __future__ import annotations
import hashlib
from typing import Any

import torch
from torch import nn

from src.models.segresnet import SegResNet

BACKBONE_LR=0.000016608642926442115
HEAD_LR=0.00016608642926442115
WEIGHT_DECAY=0.008403019628403166
THRESHOLD=0.5
SOURCE_PREFIX='b7.backbone.'
HEAD_WEIGHT='conv_final.2.conv.weight'
HEAD_BIAS='conv_final.2.conv.bias'

def tensor_hash(value:torch.Tensor)->str:
    tensor=value.detach().cpu().contiguous();h=hashlib.sha256();h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.numpy().tobytes());return h.hexdigest()

class BinaryETSpecialist(nn.Module):
    def __init__(self):
        super().__init__();self.backbone=SegResNet(in_channels=4,out_channels=1);self.name=self.backbone.name
    def forward(self,image:torch.Tensor)->torch.Tensor:return self.backbone(image)

def transfer_from_b9star(model:BinaryETSpecialist,b9_state:dict[str,torch.Tensor])->list[dict[str,Any]]:
    target=model.backbone.state_dict();copied={};manifest=[]
    for target_name,target_value in target.items():
        source_name=SOURCE_PREFIX+target_name
        if source_name not in b9_state:raise RuntimeError(f'Missing compatible B9* source parameter {source_name}')
        source_value=b9_state[source_name]
        if target_name in (HEAD_WEIGHT,HEAD_BIAS):
            if source_value.shape[0]!=3 or target_value.shape[0]!=1 or source_value.shape[1:]!=target_value.shape[1:]:raise RuntimeError('B9* ET output head is not channel-compatible')
            selected=source_value[0:1].clone();reason='copied B9* SegResNet ET output channel 0'
        else:
            if source_value.shape!=target_value.shape:raise RuntimeError(f'Incompatible shape {source_name}: {source_value.shape} -> {target_value.shape}')
            selected=source_value.clone();reason='exact compatible SegResNet parameter copy'
        copied[target_name]=selected
        manifest.append({'target_parameter':'backbone.'+target_name,'source_parameter':source_name,'copied':True,'source_shape':list(source_value.shape),
            'target_shape':list(target_value.shape),'source_hash':tensor_hash(selected),'target_hash':tensor_hash(selected),'reason':reason,'parameter_count':target_value.numel()})
    model.backbone.load_state_dict(copied,strict=True)
    actual=model.backbone.state_dict()
    for row in manifest:
        name=row['target_parameter'].removeprefix('backbone.')
        row['target_hash']=tensor_hash(actual[name]);row['hash_verified']=row['source_hash']==row['target_hash']
        if not row['hash_verified']:raise RuntimeError(f'Weight transfer hash mismatch: {name}')
    return manifest

def build_from_b9star(b9_state:dict[str,torch.Tensor],device='cpu')->tuple[BinaryETSpecialist,list[dict[str,Any]]]:
    model=BinaryETSpecialist();manifest=transfer_from_b9star(model,b9_state)
    for parameter in model.parameters():parameter.requires_grad_(True)
    return model.to(device),manifest

def create_optimizer(model:BinaryETSpecialist)->torch.optim.AdamW:
    head=list(model.backbone.conv_final[-1].parameters());head_ids={id(p) for p in head};body=[p for p in model.parameters() if id(p) not in head_ids]
    if {id(p) for p in body+head}!={id(p) for p in model.parameters()}:raise RuntimeError('B14 optimizer coverage failure')
    return torch.optim.AdamW([{'params':body,'lr':BACKBONE_LR,'name':'pretrained_full_specialist'},
        {'params':head,'lr':HEAD_LR,'name':'binary_ET_head'}],weight_decay=WEIGHT_DECAY)

def parameter_accounting(model:BinaryETSpecialist)->dict[str,Any]:
    total=sum(p.numel() for p in model.parameters());head=sum(p.numel() for p in model.backbone.conv_final[-1].parameters());trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total_parameters':total,'ET_head_parameters':head,'pretrained_body_parameters':total-head,'trainable_parameters':trainable,'all_parameters_trainable':trainable==total}

