import json
import os
import sys
from itertools import product

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from scipy.stats import hmean
from torch.cuda.amp import autocast
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm
import cv2
import wandb

import torch.nn.functional as F
import operator
import torch.nn as nn

from utils import *
from parameters import parser



cudnn.benchmark = True

device = "cuda" if torch.cuda.is_available() else "cpu"


def calculate_batch_entropy(logits):
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1) 

@torch.no_grad()
def get_entropy_weight_open(output, img_t=0.5, text_t=0.5, device='cuda'):
    with torch.cuda.amp.autocast():
        if len(output.shape) == 3:
            # get weights for images
            image_entropy = calculate_batch_entropy(output.mean(1)) 
            image_weights = F.softmax(-image_entropy/img_t, dim=-1) 

            # get weights for descriptors
            _, n_des, n_cls = output.shape
            anchor = output[0].mean(0)[None, None, :].repeat(n_des, n_cls, 1) 
            output_des = output[0].unsqueeze(-1) 
            scatter_indices = torch.arange(n_cls)[None, :, None].repeat(n_des, 1, 1).to(output_des.device) 
            anchor.scatter_(dim=2, index=scatter_indices, src=output_des) 
            text_entropy = calculate_batch_entropy(anchor) 
            text_weights = F.softmax(-text_entropy.t()/text_t, dim=-1) 

        else:
            image_entropy = calculate_batch_entropy(output.mean(2)) 
            image_weights = F.softmax(-image_entropy/img_t, dim=-1)
            B, _, n_des, n_cls = output.shape
            base_mean = output[:,0,:,:].mean(0, keepdim=True).expand(B,n_des, -1)  
            output0 = output[:,0,:,:]  

            entropies = []
            for j in range(n_cls):
                modified = base_mean.clone() 
                modified[:,:, j] = output0[:,:, j]
                entropies.append(calculate_batch_entropy(modified.unsqueeze(2)))  
            text_entropy = torch.cat(entropies, dim=-1).permute(0,2,1)  

            text_weights = F.softmax(-text_entropy / text_t, dim=-1)
    return image_weights, text_weights

def Sinkhorn_open(K, u, v):
    if len(K.shape) == 3:
        r = torch.ones_like(u)
        c = torch.ones_like(v) 
        thresh = 1e-2
        for i in range(100):
            r0 = r
            r = u / torch.matmul(K, c.unsqueeze(-1)).squeeze(-1)
            c = v / torch.matmul(K.permute(0, 2, 1).contiguous(), r.unsqueeze(-1)).squeeze(-1)
            err = (r - r0).abs().mean()
            if err.item() < thresh:
                break
        T = torch.matmul(r.unsqueeze(-1), c.unsqueeze(-2)) * K 
    else:
        B, n_cls, M, N = K.shape

        r = torch.ones_like(u).unsqueeze(1).expand(-1, n_cls, -1)  
        c = torch.ones_like(v)                                    
        thresh = 1e-2
        for i in range(100):
            r0 = r.clone()  
            Kc = torch.matmul(K, c.unsqueeze(-1)).squeeze(-1) 
            r = u.unsqueeze(1) / (Kc + 1e-8)                 

            Kr = torch.matmul(K.permute(0, 1, 3, 2), r.unsqueeze(-1)).squeeze(-1)  
            c = v / (Kr + 1e-8)                                                    

            err = (r - r0).abs().mean()
            if err.item() < thresh:
                break

        T = r.unsqueeze(-1) * K * c.unsqueeze(-2)  

    return T

def optimal_transport_open(logits, logit_scale, image_weights, text_weights):
    eps = 0.1
    sim = logits / logit_scale.exp()

    if len(sim.shape) == 3:
        sim = sim.permute(2, 0, 1)

        wdist = 1.0 - sim
        with torch.no_grad():
            KK = torch.exp(-wdist / eps) 
            T = Sinkhorn_open(KK, image_weights, text_weights) 
            T = T.permute(1, 2, 0) 
        assert not torch.isnan(T).any()

        return torch.sum(T * logits, dim=(0, 1)).unsqueeze(0)
    
    else:
        eps = 0.1
        sim = logits / logit_scale.exp() 
        sim = sim.permute(0, 3, 1, 2) 

        wdist = 1.0 - sim
        with torch.no_grad():
            KK = torch.exp(-wdist / eps) 
            T = Sinkhorn(KK, image_weights, text_weights) 
            T = T.permute(0, 2, 3, 1) 
        assert not torch.isnan(T).any()

        return torch.sum(T * logits, dim=(1, 2))



def Sinkhorn(K, u, v):
    if len(K.shape) == 3:
        r = torch.ones_like(u) 
        c = torch.ones_like(v) 
        thresh = 1e-2
        for i in range(100):
            r0 = r
            r = u / torch.matmul(K, c.unsqueeze(-1)).squeeze(-1)
            c = v / torch.matmul(K.permute(0, 2, 1).contiguous(), r.unsqueeze(-1)).squeeze(-1)
            err = (r - r0).abs().mean()
            if err.item() < thresh:
                break
        T = torch.matmul(r.unsqueeze(-1), c.unsqueeze(-2)) * K 
    else:
        B, n_cls, M, N = K.shape

        r = torch.ones_like(u).unsqueeze(1).expand(-1, n_cls, -1)  
        c = torch.ones_like(v)                                     
        thresh = 1e-2
        for i in range(100):
            r0 = r.clone()  
            Kc = torch.matmul(K, c.unsqueeze(-1)).squeeze(-1)
            r = u.unsqueeze(1) / (Kc + 1e-8)                  

            Kr = torch.matmul(K.permute(0, 1, 3, 2), r.unsqueeze(-1)).squeeze(-1)  
            c = v / (Kr + 1e-8)                                                    

            err = (r - r0).abs().mean()
            if err.item() < thresh:
                break

        T = r.unsqueeze(-1) * K * c.unsqueeze(-2)  

    return T



class MLPA(nn.Module): 
    def __init__(self, text_feats, device):
        super(MLPA, self).__init__()
        self.dim1, self.dim2 = text_feats.shape
        self.residual = nn.Parameter(torch.zeros([self.dim1, self.dim2], dtype=text_feats.dtype).to(device), requires_grad=True)

    def forward(self, x, weight):
        weight_reshaped = weight.view(weight.shape[0], -1, 1) 
        x = x.view(1, self.dim1, self.dim2).expand(weight.shape[0], -1, -1) 
        x_new = x.clone() + weight_reshaped * self.residual 
        x_new = F.normalize(x_new, dim=-1)
        return x_new


def contrastive_loss( x: torch.Tensor, y: torch.Tensor, temperature):
    x = F.normalize(x, dim=-1) 
    y = F.normalize(y, dim=-1)
    batch_size = x.shape[0]

    similarity_matrix = torch.mm(x, y.t()) * temperature.to(dtype=x.dtype) 

    labels = torch.arange(batch_size, device=x.device) 

    loss_x = F.cross_entropy(similarity_matrix, labels)
    loss_y = F.cross_entropy(similarity_matrix.t(), labels)

    return (loss_x + loss_y) / 2

def self_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def get_clip_logits_tsca(model, attr_logits, obj_logits, logits, pairs, alpha=10):
    clip_logits = model.logit_infer_new(attr_logits, obj_logits, logits, pairs, alpha)#[1, 116]

    return clip_logits

def get_clip_logits(img_feats, model, text_feats):
    clip_logits = model.clip.logit_scale.exp() * text_feats @ img_feats.float().unsqueeze(1).transpose(1, 2)
   
    entropy = self_entropy(clip_logits)
    pred = clip_logits.argmax(dim=1)[0].item()  

    return clip_logits, entropy, pred


def adaptive_update_weight(img_feats, text_feats, alpha=10):
    similarity = img_feats @ text_feats.T 
    x = 1 / (1 + torch.exp(alpha * similarity))
    return x



def predict_logits_text_first_awt_fea_tom(model, dataset, config):

    model.eval()
    all_attr_gt, all_obj_gt, all_pair_gt = (
        [],
        [],
        [],
    )
    attr2idx = dataset.attr2idx
    obj2idx = dataset.obj2idx

    pairs_dataset = dataset.pairs
    pairs = torch.tensor([(attr2idx[attr], obj2idx[obj])
                                for attr, obj in pairs_dataset]).to(config.device)
    dataloader = DataLoader(
                dataset,
                batch_size=config.eval_batch_size, 
                shuffle=False,
                num_workers=config.num_workers)
    
    csp_pairs = [(attr.replace(".", " ").lower(),
              obj.replace(".", " ").lower())
             for attr, obj in pairs_dataset]
    csp_pairs =  [f"{attr} {obj}" for attr, obj in csp_pairs]

    template = 'a photo of {}' 
  
    descriptor_path = 'your descriptor path'


    with open(descriptor_path, 'r', encoding='utf-8') as f:
        llm_descriptions = json.load(f)


    model.text_encoder.original_pos_emb = model.text_encoder.positional_embedding.clone().detach()
    model.text_encoder.use_long_context(config.context_aug_length)  
    num_descriptor = config.num_descriptor 

    prompts = []
    text_features_awt = []
    from clip_modules import clip
    if config.open_world:
        text_aug_path = 'your textual augment feature path for open world'
    else:
        text_aug_path = 'your textual augment feature path for closed world'

    if not os.path.exists(text_aug_path):
        os.makedirs('your file path', exist_ok=True)
        for classname in tqdm(csp_pairs, desc="Class...", unit="class"):
            prompts_ = []
            prompt = template.format(classname.replace("_", " "))
            prompts_.append(prompt) 

            # get descriptions
            assert len(llm_descriptions[classname]) >= num_descriptor
            for i in range(num_descriptor):
                prompt_desc = prompt + '. ' + llm_descriptions[classname][i]
                prompts_.append(prompt_desc)
            prompts.extend([prompts_]) 
            prompts_embed = torch.cat([clip.tokenize(p, context_length=config.context_aug_length, truncate=True) for p in prompts_]).to(config.device)
            
            test_batch_tokens = np.array_split(
                prompts_embed,
                len(prompts_embed))

            rep = torch.Tensor().to(config.device).type(model.dtype)
            with torch.no_grad():
                for batch_tokens in test_batch_tokens:
                    batch_tokens = batch_tokens.to(config.device)
                    _text_features = model.encode_text_for_open_awt(batch_tokens)
                    
                    rep = torch.cat((rep, _text_features), dim=0)

            text_features_awt.append(rep) 

        text_features_awt = torch.cat(text_features_awt) 
        torch.save(text_features_awt, text_aug_path)
    else:
        text_features_awt = torch.load(text_aug_path).to(config.device)

   
    model.text_encoder.use_short_context()  
    all_logits = torch.Tensor()
    loss = 0
    with torch.no_grad():
        text_feats = [[], [], []]
        num_text_batch = pairs.shape[0] // config.text_encoder_batch_size
        for i_text_batch in range(num_text_batch):
            cur_pair = pairs[i_text_batch*config.text_encoder_batch_size:(i_text_batch+1)*config.text_encoder_batch_size, :]
            cur_text_feats = model.encode_text_for_open(cur_pair)
            for i_item in range(len(text_feats)):
                text_feats[i_item].append(cur_text_feats[i_item])
        if pairs.shape[0] % config.text_encoder_batch_size != 0:
            cur_pair = pairs[num_text_batch*config.text_encoder_batch_size:, :]
            cur_text_feats = model.encode_text_for_open(cur_pair)
            for i_item in range(len(text_feats)):
                text_feats[i_item].append(cur_text_feats[i_item])
        for i_item in range(len(text_feats)):
            text_feats[i_item] = torch.cat(text_feats[i_item], dim=0)

        text_feats[1] = text_feats[1][:len(attr2idx),:]
        text_feats[2] = text_feats[2][:len(obj2idx),:]
        
        text_features_clone = text_features_awt.clone()
        for i in range(len(csp_pairs)):
            text_features_clone[i * (num_descriptor + 1), :] = text_feats[0][i, :]
        text_features_awt = text_features_clone
        config.dot_weight, config.base_weight = 0.35, 1      


    device = config.device
    awt_mask, gamma = 0.42, 1

    if config.use_fes_loss:
        fes_scores = nn.Parameter(torch.zeros(text_feats[0].shape[0], device=device))
        optimizer_fes = torch.optim.AdamW([
            {'params': [fes_scores], 'lr': config.fes_lr if hasattr(config, 'fes_lr') else config.text_lr, 
            'eps': config.fes_eps, 'weight_decay': config.fes_wd}
        ])

        print("fes_lr: {}, fes_eps {}, fes_wd: {}".format(config.fes_lr, config.fes_eps, config.fes_wd))

    text_kam = MLPA(text_feats[0], device)
    optimizer_t = torch.optim.AdamW([
        {'params': text_kam.parameters(), 'lr': config.text_lr, 'eps': config.eps, 'weight_decay': config.wd}
    ])


    text_feats_attr = text_feats[1]
    text_kam_attr = MLPA(text_feats_attr, device)
    optimizer_t_attr = torch.optim.AdamW([
        {'params': text_kam_attr.parameters(), 'lr': config.text_lr_attr, 'eps': config.eps, 'weight_decay': config.wd_attr}
    ])


    text_feats_obj = text_feats[2]
    text_kam_obj = MLPA(text_feats_obj, device)
    optimizer_t_obj = torch.optim.AdamW([
        {'params': text_kam_obj.parameters(), 'lr': config.text_lr_obj, 'eps': config.eps, 'weight_decay': config.wd_obj}
    ])
    batch_idx = -1

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Testing")
    for idx, data in pbar:
        batch_idx += 1
        if len(data[0].shape) == 5:
            data[0] = data[0].squeeze()  
        with torch.no_grad():
            normalized_img, normalized_img_list, _, cmt_text_feat = model.forward_for_open_fea_tom(data, text_feats)
    
            if len(normalized_img.shape) == 3:
                n_views = normalized_img.size(1) 
                n_prompt = num_descriptor + 1 

                output = model.clip.logit_scale.exp() * normalized_img.float() @ text_features_awt.float().t() 
                output = output.view(normalized_img.shape[0], n_views, -1, n_prompt).permute(0, 1, 3, 2).contiguous() 

                image_weights_list = []
                text_weights_list = []
                logits_awt = []
                for i in range(normalized_img.shape[0]):
                    single_output = output[i] 
                    iw, tw = get_entropy_weight_open(single_output,img_t=config.image_temperature, text_t=config.text_temperature,device=config.device)
                    image_weights_list.append(iw)
                    text_weights_list.append(tw)
                    log_awt = optimal_transport_open(single_output, model.clip.logit_scale, iw, tw)
                    logits_awt.append(log_awt)

                logits_awt = torch.cat(logits_awt, dim=0) 

                if config.use_fes_loss:
                    logits_awt[:,torch.sigmoid(fes_scores) < awt_mask] = 0
                    aaa = torch.where(torch.sigmoid(fes_scores) < awt_mask)
                    if aaa[0].shape[0] > 0:
                        print("Removed comps:", aaa[0])


            text_weight = adaptive_update_weight(normalized_img_list[0], text_feats[0], config.theta)           
            text_weight_attr = adaptive_update_weight(normalized_img_list[1], text_feats[1], config.theta_attr) 
            text_weight_obj = adaptive_update_weight(normalized_img_list[2], text_feats[2], config.theta_obj)   
            
        
        new_text_feats = text_kam(text_feats[0], text_weight) 
        new_text_feats_attr = text_kam_attr(text_feats[1], text_weight_attr) 
        new_text_feats_obj = text_kam_obj(text_feats[2], text_weight_obj)


        predict = list()
        new_text_feats = new_text_feats * gamma + cmt_text_feat[0] 
        new_text_feats = new_text_feats / new_text_feats.norm(dim=-1, keepdim=True)
        predict.append(
                torch.einsum(
                    "bd, bkd->bk", 
                    normalized_img_list[0], 
                    new_text_feats * model.clip.logit_scale.exp()
            ))

        new_text_feats_attr = new_text_feats_attr * gamma + cmt_text_feat[1]
        new_text_feats_attr = new_text_feats_attr / new_text_feats_attr.norm(dim=-1, keepdim=True)
        predict.append(
                torch.einsum(
                    "bd, bkd->bk", 
                    normalized_img_list[1], 
                    new_text_feats_attr * model.clip.logit_scale.exp()
            ))


        new_text_feats_obj = new_text_feats_obj * gamma + cmt_text_feat[2]
        new_text_feats_obj = new_text_feats_obj / new_text_feats_obj.norm(dim=-1, keepdim=True)
        predict.append(
                torch.einsum(
                    "bd, bkd->bk", 
                    normalized_img_list[2], 
                    new_text_feats_obj * model.clip.logit_scale.exp() 
            ))
        

        predict[0] = logits_awt * config.dot_weight + predict[0] * config.base_weight
        logits = model.logit_infer_new(predict, pairs, alpha=config.alpha_infer)


        if config.use_fes_loss:
            current_fes = torch.sigmoid(fes_scores)  
            logits = logits * current_fes.unsqueeze(0)  

        entropy = self_entropy(logits)     
        
        loss = entropy.mean()

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        optimizer_t.zero_grad()
        optimizer_t_attr.zero_grad()
        optimizer_t_obj.zero_grad()
        if config.use_fes_loss:
            optimizer_fes.zero_grad()

        loss.backward()

        optimizer_t.step()
        optimizer_t_attr.step()
        optimizer_t_obj.step()
        if config.use_fes_loss:
            optimizer_fes.step()

        attr_truth, obj_truth, pair_truth = data[1], data[2], data[3]
        logits = logits.cpu()
        all_logits = torch.cat([all_logits, logits], dim=0)
        all_attr_gt.append(attr_truth)
        all_obj_gt.append(obj_truth)
        all_pair_gt.append(pair_truth) 

    all_attr_gt, all_obj_gt, all_pair_gt = (
        torch.cat(all_attr_gt).to("cpu"),
        torch.cat(all_obj_gt).to("cpu"),
        torch.cat(all_pair_gt).to("cpu"),
    )

    return all_logits, all_attr_gt, all_obj_gt, all_pair_gt, loss / len(dataloader)

