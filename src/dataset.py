import json
from os.path import join

import torch
from torch.utils.data import Dataset

import torchvision
from torchvision.io import read_image
from torchvision.ops import box_convert
from torchvision.transforms.functional import crop
from torchvision.utils import draw_bounding_boxes
from torchvision.io import write_jpeg

from detectron2.structures.boxes import BoxMode


class VitDetDataset(Dataset):
    def __init__(self, root_dir, meta_dir):
        super().__init__()
        self.root_dir = root_dir
        with open(join(root_dir, meta_dir), 'r') as f:
            self.samples = json.load(f)

    def add_anno(self, anno, meta):
        for bbox in meta['bboxes']:
            anno['annotations'].append(dict(
                bbox=bbox,
                bbox_mode=BoxMode.XYXY_ABS,
                iscrowd=0,
                category_id=0,
            ))

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        meta = self.samples[index]        
        anno = dict(
            file_name=join(self.root_dir, 'image', meta['img_id']+'.jpg'),
            height=meta['height'],
            width=meta['width'],
            image_id=meta['img_id'],
            person_idxs=meta['person_idxs'],
            relation_gt=meta['relation_gt'],
            annotations=[],
        )
        # # for visualize
        # image = draw_bounding_boxes(image, target['boxes'], colors='red')
        # write_jpeg(image, 'resize_not_box.jpg')
        self.add_anno(anno, meta)
        return anno
        
    @staticmethod
    def collate_fn(samples):
        return samples

class PipaDataset(VitDetDataset):
    def __init__(self, root_dir, meta_dir):
        super().__init__(root_dir, meta_dir)
    
    def __getitem__(self, index):
        meta = self.samples[index]        
        anno = dict(
            file_name=join(self.root_dir, 'image', meta['img_id']+'.jpg'),
            height=meta['height'],
            width=meta['width'],
            image_id=meta['img_id'],
            relation_gt=meta['relation_gt'],
            annotations=[],
        )
        self.add_anno(anno, meta)
        return anno
    
    def add_anno(self, anno, meta):
        for bbox in meta['person_bboxes']:
            anno['annotations'].append(dict(
                bbox=bbox,
                bbox_mode=BoxMode.XYXY_ABS,
                iscrowd=0,
                category_id=0,
            ))

    