import logging
from functools import partial
from typing import Dict, List, Tuple
from collections import OrderedDict

from timm import create_model
from timm.models.layers import to_2tuple
import fvcore.nn.weight_init as weight_init
from detectron2.layers import CNNBlockBase, Conv2d
from timm.models.vision_transformer import _create_vision_transformer
from timm.models import register_model
import torch
from torch import nn
from torch.nn import functional as F
import re

@register_model
def vit_w12n6d4_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=12, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w30n6d4_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=30, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w60n6d4_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=60, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w60n6d5_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=60, depth=5, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w60n6d6_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=60, depth=6, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w144n6d4_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=144, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w144n6d5_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=144, depth=5, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w144n6d6_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=144, depth=6, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w192n6d4_patch32(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=32, embed_dim=192, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w192n6d4_patch14(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=14, embed_dim=192, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w192n6d4_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=4, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w192n6d5_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=5, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model

@register_model
def vit_w192n6d6_patch16(pretrained=False, **kwargs):
    assert not pretrained
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=6, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        "vit_tiny_patch16_224_in21k", pretrained=pretrained, **model_kwargs
    )
    return model



class PatchEmbed(nn.Module):
    """2D Image to Patch Embedding. Modify the original implementation to allow return the 2D patch size."""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        norm_layer=None,
        flatten=True,
        bias=True,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        h, w = x.shape[-2:]
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x, (h, w)



class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class Gate(nn.Module):
    def __init__(self,dim=None):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.sigmoid = nn.Sigmoid()
        self.temperature=0.1
    
    def forward(self,image_emb,text_emb):
        z = self.sigmoid(self.scale/self.temperature)
        emb = z*image_emb + (1-z)*text_emb
        return emb

class AddFusion(CNNBlockBase):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, 1)
        self.input_proj = nn.Sequential(
            LayerNorm(in_channels),
            Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
            ),
        )
        weight_init.c2_xavier_fill(self.input_proj[-1])
        self.gate = Gate()

    def forward(self, x: torch.Tensor, y: torch.Tensor, spatial_shape: tuple):
        # x: [N,L,C] y: [N,C,H,W]
        y = self.input_proj(y.contiguous()).permute(0,2,3,1).reshape(x.shape)
        x = self.gate(x,y)
        return x

class LayerNorm_Text(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class AddFusionLinear(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.input_proj = nn.Sequential(
            LayerNorm_Text(in_channels),
            nn.Linear(
                in_channels,
                out_channels,
            )
        )
        nn.init.normal_(self.input_proj[-1].weight, std=0.02)
        self.gate = Gate()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        # x: [N,L,C] y: [N,L,D]
        y = self.input_proj(y)
        x = self.gate(x,y)
        return x

def build_fusion_layer(fusion_type: str, in_channels: int, out_channels: int):
    if fusion_type == "add":
        return AddFusion(in_channels, out_channels)
    elif fusion_type =='add_text':
        return AddFusionLinear(in_channels,out_channels)
    else:
        raise ValueError("Unknown fusion type: {}".format(fusion_type))

# timm batch first ; pytorch seq first
class SideAdapterNetwork(nn.Module):
    def __init__(
        self,
        vit_version,
        vit_pretrain,
        vit_image_size,
        drop_path_rate,
        fusion_map,
        san_fusion_type,
        input_shape,
    ):
        super().__init__()
        # remove cls token
        print(vit_version)
        vit_model = create_model(
            vit_version,
            vit_pretrain,
            img_size=vit_image_size,
            drop_path_rate=drop_path_rate,
            fc_norm=False,
            num_classes=0,
            embed_layer=PatchEmbed,
        )
        if vit_model.cls_token is not None:
            vit_model.pos_embed = nn.Parameter(vit_model.pos_embed[:, 1:, ...])
        del vit_model.cls_token
        vit_model.cls_token = None
        # delete out norm
        del vit_model.norm
        vit_model.norm = nn.Identity()
        self.vit_model = vit_model
        self.num_features = vit_model.num_features

        self.fusion_map = {int(j): int(i) for i, j in [x.split("->") for x in fusion_map]}
        # build fusion layers
        self.fusion_type = san_fusion_type
        self.fusion_layers = nn.ModuleDict(
            {
                f"layer_{tgt_idx}": build_fusion_layer(
                    self.fusion_type, input_shape[src_idx], self.num_features
                )
                for tgt_idx, src_idx in self.fusion_map.items()
            }
        )
        if self.num_features!=input_shape[-1]:
            self.image_trans_shape = nn.Linear(self.num_features,input_shape[-1])


    def forward(
        self, image: torch.Tensor, clip_features: List[torch.Tensor]
    ) -> Dict[str, List[torch.Tensor]]:
        features = self.forward_features(image, clip_features)
        return features


    def forward_features(
        self, image: torch.Tensor, clip_features: List[torch.Tensor]
    ) -> List[Dict[str, torch.Tensor]]:
        x, (h, w) = self.vit_model.patch_embed(image)
        L = x.shape[1]  # token length
        pos_embed = self.vit_model.pos_embed
        ori_h, ori_w = self.vit_model.patch_embed.grid_size
        if pos_embed.shape[1] != L:
            pos_embed = (
                F.interpolate(
                    pos_embed.reshape(1, ori_h, ori_w, -1).permute(0, 3, 1, 2),
                    size=[h, w],
                    mode="bicubic",
                    align_corners=False,
                )
                .flatten(2)
                .permute(0, 2, 1)
            )

        x = x + pos_embed
        x = self.vit_model.norm_pre(x)
        x = self.fuse(0, x, clip_features, (h, w))

        for i, blk in enumerate(self.vit_model.blocks, start=1):
            x = blk(x)
            x = self.fuse(i, x, clip_features, (h, w))

        x = self.image_trans_shape(x)
        return x

    def fuse(
        self,
        block_idx: int,
        x: torch.Tensor,
        clip_features: List[torch.Tensor],
        spatial_shape: Tuple[int, int],
    ) -> torch.Tensor:
        if block_idx in self.fusion_map:
            src_idx = self.fusion_map[block_idx]
            L = spatial_shape[0] * spatial_shape[1]
            x = torch.cat(
                [
                    x[:, :-L, ...],
                    self.fusion_layers[f"layer_{block_idx}"](
                        x[:, -L:, ...], clip_features[src_idx], spatial_shape
                    ),
                ],
                dim=1,
            )
        return x

class ShareSideAdapterNetwork(SideAdapterNetwork):
    def __init__(
        self,
        vit_version,
        vit_pretrain,
        vit_image_size,
        drop_path_rate,
        image_fusion_map,
        image_san_fusion_type,
        image_input_shape,
        text_fusion_map,
        text_san_fusion_type,
        text_input_shape,
        text_config,
        dtype,
    ):
        super().__init__(vit_version,
        vit_pretrain,
        vit_image_size,
        drop_path_rate,
        image_fusion_map,
        image_san_fusion_type,
        image_input_shape)
        self.dtype = dtype
        self.vocab_size = text_config['vocab_size']
        self.context_length = text_config['context_length']

        digits = re.findall(r'\d+', vit_version)
        digits = [int(i) for i in digits]
        transformer_width = digits[0]

        self.text_fusion_map = {int(j): int(i) for i, j in [x.split("->") for x in text_fusion_map]}
        self.text_fusion_type = text_san_fusion_type + '_text'

        print(f'text fusion:{self.text_fusion_map}')
        print(f'image fusion:{self.fusion_map}')

        self.text_fusion_layers = nn.ModuleDict(
            {
                f"layer_{tgt_idx}_text": build_fusion_layer(
                    self.text_fusion_type, text_input_shape[src_idx], transformer_width
                )
                for tgt_idx, src_idx in self.text_fusion_map.items()
            }
        )
        
        if transformer_width!=text_input_shape[-1]:
            self.src_trans = nn.Linear(text_input_shape[-1],transformer_width)
            self.trans_shape = nn.Linear(transformer_width,text_input_shape[-1])
    
    def image_encode(self,image,clip_feature):
        features = self.forward_features(image,clip_feature)
        return features

    def fuse_text(
        self,
        block_idx: int,
        x: torch.Tensor,
        clip_features: List[torch.Tensor],
    ) -> torch.Tensor:
        if block_idx in self.text_fusion_map:
            src_idx = self.text_fusion_map[block_idx]
            x = self.text_fusion_layers[f"layer_{block_idx}_text"](x, clip_features[src_idx])
        return x

    def text_encode(self,clip_features):

        x = clip_features[0]
        x = self.src_trans(x)

        for i, blk in enumerate(self.vit_model.blocks, start=1):
            x = blk(x)
            x = self.fuse_text(i, x, clip_features)

        x = self.trans_shape(x)
        return x