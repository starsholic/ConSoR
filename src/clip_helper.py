import numpy as np

import torch
from clip.model import ModifiedResNet, VisionTransformer

from detectron2.modeling.backbone import Backbone


class ModifiedResNetUnpool(Backbone, ModifiedResNet):
    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__(layers, output_dim, heads, input_resolution, width)
        out_feature = 'last_feat'
        self._out_feature_channels = {out_feature: output_dim}
        self._out_features = [out_feature]
    
    def forward(self, ):
        raise NotImplementedError


class ClipOutput(dict):
    def __init__(self, spacial_shape, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spacial_shape = spacial_shape

    def save(self, idx: int, clip_feat: torch.Tensor):
        l, n, c = clip_feat.shape
        self[idx] = (
            clip_feat[1:].permute(1, 2, 0).reshape(n, c, *self.spacial_shape)
        )  # n, c, h, w
        self[f"{idx}_cls_token"] = clip_feat[0:1]  # 1, n, c

class TextClipOutput(dict):
    def save(self, idx: int, clip_feat: torch.Tensor):
        self[idx] = clip_feat

class VisionTransformerUnpool(VisionTransformer, Backbone):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim):
        Backbone.__init__(self, )
        VisionTransformer.__init__(self, input_resolution, patch_size, width, layers, heads, output_dim)

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        _, _, h, w = x.shape
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        
        outputs = ClipOutput(spacial_shape=(h, w))
        outputs.save(0, x)

        for i, resblock in enumerate(self.transformer.resblocks, start=1):
            x = resblock(x)
            outputs.save(i, x)

        x = x.permute(1, 0, 2)  # LND -> NLD

        # x = self.ln_post(x[:, 0, :])
        whole_feature = self.ln_post(x[:, 0, :]) @ self.proj
        x = self.ln_post(x[:, 1:, :])    # skip the first token (class token]

        if self.proj is not None:
            x = x @ self.proj

        # for compatibility with simple feature pyramid in ViTDet
        patch_len = int(np.sqrt(x.shape[1]))
        x = x.view(x.shape[0], patch_len, patch_len, -1)
        rslt = {}
        rslt['proj_out'] = x.permute(0, 3, 1, 2)
        rslt['whole_feature'] = whole_feature
        rslt['all_hidden'] = outputs
        return rslt



# for text

def build_visual_words_with_labels_prompts(all_visual_words, cls_names, prompt_element, top=5):
    out_flag=False
    all_visual_words_dict = {}
    for img_id, visual_words in all_visual_words.items():
        prompt = 'In this photo, the social relation of this person pair is {}. '
        for cat, words in visual_words.items():
            if cat != 'social_relations' and cat in prompt_element:
                if cat =='emotions':
                    words = words[:1]
                words = [i.split(',')[0] for i in words[:top]]
                words = ', '.join(words)
                if cat == 'categories':
                    prompt += f'There are {words} in this photo. '
                elif cat == 'scene_categories':
                    prompt += f'Backgrounds of this photo are {words}. '
                elif cat == 'scene_attributes':
                    prompt += f'This photo shows {words} scenes. '
                elif cat == 'emotions':
                    prompt += f'This photo shows {words} emotions. '
        all_visual_words_dict[img_id] = [prompt.format(cls_name) for cls_name in cls_names]
        if out_flag == False:
            print(all_visual_words_dict[img_id])
            out_flag=True
    return all_visual_words_dict
    