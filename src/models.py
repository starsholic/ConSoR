import json
from PIL import Image
import torch
import torch.nn as nn
import torchvision
import re
from detectron2.layers import move_device_like, ShapeSpec
from detectron2.structures import ImageList
from detectron2.config import instantiate, LazyCall as L
from detectron2.modeling.poolers import ROIPooler
from detectron2.modeling.roi_heads import FastRCNNConvFCHead
from torch.nn import functional as F
import clip
from clip.model import CLIP
import numpy as np
from .clip_helper import ClipOutput
from src.SAN import SideAdapterNetwork, ShareSideAdapterNetwork
from src.clip_helper import build_visual_words_with_labels_prompts, TextClipOutput



# TODO: need check if change arch
clip_configs ={
    'pixel_mean': [123.25239296, 117.20384, 104.50194688],
    'pixel_std': [68.76916224, 66.89346048, 70.59894016],
    'ViT-B/32':{
        'embed_dim': 512, 
        'image_resolution': 224, 
        'vision_layers': 12, 
        'vision_width': 768, 
        'vision_patch_size': 32, 
        'context_length': 77, 
        'vocab_size': 49408, 
        'transformer_width': 512, 
        'transformer_heads': 8, 
        'transformer_layers': 12,
        'weights': 'projects/transocial/pretrained_weights/ViT-B-32.pt',
    },
    'ViT-B/16':{
        'embed_dim': 512, 
        'image_resolution': 224, 
        'vision_layers': 12, 
        'vision_width': 768, 
        'vision_patch_size': 16, 
        'context_length': 77, 
        'vocab_size': 49408, 
        'transformer_width': 512, 
        'transformer_heads': 8, 
        'transformer_layers': 12,
        'weights': 'projects/transocial/pretrained_weights/ViT-B-16.pt',
    },
    'ViT-L/14':{
        'embed_dim': 768, 
        'image_resolution': 224, 
        'vision_layers': 24, 
        'vision_width': 1024, 
        'vision_patch_size': 14, 
        'context_length': 77, 
        'vocab_size': 49408, 
        'transformer_width': 768, 
        'transformer_heads': 12, 
        'transformer_layers': 12,
        'weights': 'projects/transocial/pretrained_weights/ViT-L-14.pt',
    },
    'ViT-L/14@336px':{
        'embed_dim': 768, 
        'image_resolution': 336, 
        'vision_layers': 24, 
        'vision_width': 1024, 
        'vision_patch_size': 14, 
        'context_length': 77, 
        'vocab_size': 49408, 
        'transformer_width': 768, 
        'transformer_heads': 12, 
        'transformer_layers': 12,
        'weights': 'projects/transocial/pretrained_weights/ViT-L-14-336px.pt',
    },
}

class Gate(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.dim = dim
        self.trans1 = nn.Linear(dim,dim)
        self.trans2 = nn.Linear(dim,dim)
        self.trans_all = nn.Linear(dim*2,dim)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.apply(self.init_weights)
        
    def init_weights(self, module):
        if isinstance(module, (nn.Linear)):
            nn.init.xavier_normal_(module.weight)
    
    def forward(self,image_emb,text_emb):
        whole = torch.cat([image_emb,text_emb],1)
        z = self.sigmoid(self.trans_all(whole))
        image_emb = self.tanh(self.trans1(image_emb))
        text_emb = self.tanh(self.trans2(text_emb))
        emb = z*image_emb + (1-z)*text_emb
        return emb

def set_backbone_trainable_layers(visual_trainable_layers, text_trainable_layers, model, except_frozen_layer=None):
    if except_frozen_layer == ['all']:
        for name, param in model.named_parameters():
            param.requires_grad = True
    elif except_frozen_layer is not None:
        for name, param in model.named_parameters():
            if any([exclude in name for exclude in except_frozen_layer]) and 'visual.positional_embedding' not in name:
                param.requires_grad = True
            else:
                param.requires_grad = False


    # for visual
    blocks = model.visual.transformer.resblocks
    if visual_trainable_layers == 0:
        pass
    else:
        for param in blocks[-visual_trainable_layers:].parameters():
            param.requires_grad = True

    # for text
    blocks = model.transformer.resblocks
    if text_trainable_layers == 0:
        pass
    else:
        for param in blocks[-text_trainable_layers:].parameters():
            param.requires_grad = True

    print('model trainable parameters:')
    for name,param in model.named_parameters():
        if param.requires_grad:
            print(name,param.shape)

class ClipSocial_Visual(CLIP):
    def __init__(
        self,
        clip_arch,
        visual_trainable_layers,
        reason_module,
        hidden_dim,
        CLIP_FROZEN_EXCLUDE,
        frcnn_dim,
        gated,
        class_num
    ):
        self.hidden_dim = hidden_dim
        self.inter_num = int(reason_module['inter_num_layers'])
        self.context_num = int(reason_module['context_num_layers'])
        clip_config = clip_configs[clip_arch]
        self.clip_arch = clip_arch
        self.clip_config = clip_config
        super().__init__(clip_config['embed_dim'], clip_config['image_resolution'], clip_config['vision_layers'],  clip_config['vision_width'], 
                         clip_config['vision_patch_size'], clip_config['context_length'], clip_config['vocab_size'], clip_config['transformer_width'], 
                        clip_config['transformer_heads'], clip_config['transformer_layers'])
        self.CLIP_FROZEN_EXCLUDE = CLIP_FROZEN_EXCLUDE
        self.frcnn_dim = int(frcnn_dim)
        self.gated = bool(gated)
        self.box_proj_dim = hidden_dim*2
        self.class_num = int(class_num)

        self.box_pooler, self.box_head = self.init_visual(clip_config)
        if self.gated:
            self.image_gate = Gate(hidden_dim)
            if self.box_proj_dim != hidden_dim:
                self.gate_shape_trans = nn.Linear(hidden_dim*2, hidden_dim)
            self.box_proj = nn.Linear(hidden_dim, self.class_num)
        else:
            self.box_proj = nn.Linear(hidden_dim*2, self.class_num)
        # load weights
        print(f'clip archi:{clip_arch}')
        clip_weights = torch.jit.load(clip_config['weights'], map_location='cpu')
        self.load_state_dict(clip_weights.state_dict(), strict=False)
        print('Loading from CLIP pretrained weights...')

        self.register_buffer("pixel_mean", torch.tensor(clip_configs['pixel_mean']).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(clip_configs['pixel_std']).view(-1, 1, 1), False)
        self.init_reasoning(reason_module)
        set_backbone_trainable_layers(visual_trainable_layers, 0, self, self.CLIP_FROZEN_EXCLUDE)
        self.criterion = nn.CrossEntropyLoss()

    def preprocess_batch_data(self, batch):
        data = {}
        images = self.preprocess_image(batch)
        data['boxes'] = [x["instances"].to(self.device) for x in batch]
        if self.class_num != 5 and self.class_num != 16:
            data['person_idxs'] = torch.tensor([x['person_idxs'] for x in batch], device=self.device)
        data['clip_features'] = self.visual(images.tensor)
        data['features'] = [data['clip_features']['proj_out']]
        data['image_ids'] = [x['image_id'] for x in batch]
        del images
        return data

    def extract_box_feature(self,data):
        features = data['features']
        boxes = data['boxes']
        box_features = self.box_pooler(features, [x.gt_boxes for x in boxes])
        box_features = self.box_head(box_features)
        box_features = torch.split(box_features, [len(b) for b in boxes], dim=0)
        return box_features

    def reasoning(self,data):
        features = data['features']
        box_features = data['box_features']
        bs = data['bs']
        if self.inter_num:
            # modeling other person in the image
            box_features = [self.inter_transformer(x.unsqueeze(dim=0)).squeeze() for x in box_features]
            # select certain person-pair
        if self.class_num != 5 and self.class_num != 16:
            person_idxs = data['person_idxs']
            box_features = torch.stack([x.index_select(dim=0, index=idxs) for x, idxs in zip(box_features, person_idxs)])
        else:
            box_features = torch.stack(box_features)
        if self.context_num:
            # context modeling
            global_features = features[0].reshape(bs, self.hidden_dim, -1).permute(0, 2, 1)
            box_features = self.context_transformer(box_features, global_features) # [B, 2, visual_dim]
        return box_features

    def compute_logits(self,data):
        box_features = data['box_features']
        global_features = data['clip_features']['whole_feature']
        box_features = box_features.view(-1, self.hidden_dim*2)
        if self.gated:
            box_features = self.gate_shape_trans(box_features)
            box_features = self.image_gate(box_features, global_features)
        logits = self.box_proj(box_features)
        return logits

    def forward(self, batch):
        bs = len(batch)
        labels = torch.tensor([x['relation_gt'] for x in batch], device=self.device)
        data = self.preprocess_batch_data(batch)
        data['bs']=bs
        data['box_features'] = self.extract_box_feature(data)
        data['box_features'] = self.reasoning(data)
        logits = self.compute_logits(data)

        loss = self.criterion(logits, labels)
        if self.training:
            return loss
        else:
            return loss, logits, labels, None

    @property
    def device(self):
        return self.pixel_mean.device

    def _move_to_current_device(self, x):
        return move_device_like(x, self.pixel_mean)

    def preprocess_image(self, batched_inputs):
        """
        Normalize, pad and batch the input images.
        """
        images = [self._move_to_current_device(x["image"]) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images)

        return images

    def init_visual(self, clip_config):
        from src.clip_helper import ModifiedResNetUnpool, VisionTransformerUnpool
        vision_layers, vision_width, embed_dim, image_resolution, vision_width = clip_config['vision_layers'], \
            clip_config['vision_width'], clip_config['embed_dim'], clip_config['image_resolution'], clip_config['vision_width']
        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNetUnpool(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width
            )
        else:
            vision_patch_size = clip_config['vision_patch_size']
            vision_heads = vision_width // 64
            self.visual = VisionTransformerUnpool(
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim
            )
        box_pooler = instantiate(L(ROIPooler)(
            output_size=7,
            scales=(1.0 / 16,),
            sampling_ratio=0,
            pooler_type="ROIAlignV2",
        ))
        box_head = instantiate(L(FastRCNNConvFCHead)(
            input_shape=ShapeSpec(channels=self.hidden_dim, height=7, width=7), # 256 in vitdet
            conv_dims=[256], 
            fc_dims=[self.hidden_dim], # 1024 in vitdet
            conv_norm="LN",
        ))
        return box_pooler, box_head
    
    def init_reasoning(self, reason_module):
        if self.inter_num:
            self.inter_transformer = nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(
                    d_model=self.hidden_dim,
                    nhead=reason_module['nhead'], 
                    batch_first=True
                ),
                num_layers=self.inter_num,
                norm=nn.LayerNorm(self.hidden_dim, eps=1e-5),
            )
        if self.context_num:
            self.context_transformer = nn.TransformerDecoder(
                decoder_layer=nn.TransformerDecoderLayer(
                    d_model=self.hidden_dim, 
                    nhead=reason_module['nhead'],
                    batch_first=True,
                ),
                num_layers=self.context_num,
                norm=nn.LayerNorm(self.hidden_dim, eps=1e-5),
            )

class ClipSocial(ClipSocial_Visual):
    def __init__(self, clip_arch, visual_trainable_layers, reason_module, hidden_dim, 
                 visual_words, text_trainable_layers, CLIP_FROZEN_EXCLUDE,frcnn_dim,visual_words_top,prompt_element,gated,class_num):
        super().__init__(clip_arch, visual_trainable_layers, reason_module, hidden_dim,CLIP_FROZEN_EXCLUDE,frcnn_dim,gated,class_num)
        self.box_proj = nn.Linear(hidden_dim*2, hidden_dim)
        self.visual_words_top = int(visual_words_top)
        print(f'visual_words_top:{self.visual_words_top}')
        print(f'gated:{gated}')

        self.label_num = len(visual_words['cls_names'])
        with open(visual_words['path'], 'r') as f:
            print(visual_words['path'])
            print(prompt_element)
            self.label = build_visual_words_with_labels_prompts(json.load(f), visual_words['cls_names'], top=self.visual_words_top,prompt_element=prompt_element)
        set_backbone_trainable_layers(visual_trainable_layers, text_trainable_layers, self, self.CLIP_FROZEN_EXCLUDE)
        self.tokenize_label()
    
    def tokenize_label(self):
        self.texts = {}
        for image_id, prompts in self.label.items():
            self.texts[image_id] = clip.tokenize(prompts, truncate=True).to(self.device)

    def text_encode(self,data):
        texts = [self.texts[x] for x in data['image_ids']]
        texts = torch.stack(texts,0).to(self.device)
        _,label_num,sentence_len = texts.shape
        texts = texts.reshape(-1,sentence_len)
        text_features = self.encode_text(texts).reshape(data['bs'],label_num,-1)
        return text_features

    def compute_box_logits(self,data):
        box_features = data['box_features']
        box_features = box_features.view(-1, self.hidden_dim*2)
        logits = self.box_proj(box_features)
        return logits

    def compute_logits(self, data):
        box_features = self.compute_box_logits(data)
        global_features = data['clip_features']['whole_feature']
        text_features = self.text_encode(data)
        if self.gated:
            box_features = self.image_gate(box_features, global_features)
        box_features = box_features / box_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * box_features.unsqueeze(dim=1) @ text_features.permute(0, 2, 1)
        logits = logits.squeeze()
        return logits


class ClipSocial_SAN(ClipSocial):
    def __init__(self, clip_arch, visual_trainable_layers, reason_module, hidden_dim, visual_words, text_trainable_layers,clip_resolution,CLIP_FROZEN_EXCLUDE,
                 frcnn_dim,visual_words_top,prompt_element,gated,class_num,
                 vit_version,vit_pretrain,vit_image_size,drop_path_rate,fusion_map,san_fusion_type,input_shape):
        super().__init__(clip_arch, visual_trainable_layers, reason_module, hidden_dim, visual_words, text_trainable_layers,CLIP_FROZEN_EXCLUDE,frcnn_dim,
                         visual_words_top,prompt_element,gated,class_num)
        self.clip_resolution = clip_resolution
        self.box_proj = nn.Linear(hidden_dim*2, hidden_dim)
        self.san = SideAdapterNetwork(vit_version,vit_pretrain,vit_image_size,drop_path_rate,fusion_map,san_fusion_type,input_shape)
        set_backbone_trainable_layers(visual_trainable_layers, text_trainable_layers, self, self.CLIP_FROZEN_EXCLUDE)
    
    def san_image_encode(self,data,features):
        feature = self.san(data,features)
        feature = self.visual.ln_post(feature) @ self.visual.proj
        patch_len = int(np.sqrt(feature.shape[1])) 
        feature = feature.view(feature.shape[0], patch_len, patch_len, -1)
        feature = feature.permute(0,3,1,2)
        return feature

    def preprocess_batch_data(self, batch):
        data = {}
        images = self.preprocess_image(batch)
        data['boxes'] = [x["instances"].to(self.device) for x in batch]
        if self.class_num != 5 and self.class_num != 16:
            data['person_idxs'] = torch.tensor([x['person_idxs'] for x in batch], device=self.device)
        data['clip_features'] = self.visual(images.tensor)
        data['features'] = [self.san_image_encode(
            images.tensor, data['clip_features']['all_hidden']
        )]
        data['image_ids'] = [x['image_id'] for x in batch]
        del images
        return data

    def compute_logits(self, data):
        logits = super().compute_logits(data)
        return logits

class ClipSocial_shared_SAN(ClipSocial_SAN):
    def __init__(self, clip_arch, visual_trainable_layers, reason_module, hidden_dim, visual_words, text_trainable_layers,clip_resolution,CLIP_FROZEN_EXCLUDE,
                 frcnn_dim,visual_words_top,text_fusion_map,text_input_shape,prompt_element,gated,class_num,
                 vit_version,vit_pretrain,vit_image_size,drop_path_rate,fusion_map,san_fusion_type,input_shape):
        super().__init__(clip_arch, visual_trainable_layers, reason_module, hidden_dim, visual_words, text_trainable_layers,clip_resolution,CLIP_FROZEN_EXCLUDE,
                 frcnn_dim,visual_words_top,prompt_element,gated,class_num,
                 vit_version,vit_pretrain,vit_image_size,drop_path_rate,fusion_map,san_fusion_type,input_shape)
        self.san = ShareSideAdapterNetwork(vit_version,vit_pretrain,vit_image_size,drop_path_rate,fusion_map,san_fusion_type,input_shape,text_fusion_map,san_fusion_type,text_input_shape,self.clip_config,self.dtype)
        set_backbone_trainable_layers(visual_trainable_layers, text_trainable_layers, self, self.CLIP_FROZEN_EXCLUDE)
    
    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)

        x = x.permute(1, 0, 2)  # NLD -> LND 
        outputs = TextClipOutput()
        outputs.save(0, x.permute(1,0,2))

        for i, resblock in enumerate(self.transformer.resblocks, start=1):
            x = resblock(x)
            outputs.save(i, x.permute(1,0,2))

        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.san.text_encode(outputs)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        
        return x
