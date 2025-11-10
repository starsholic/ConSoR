from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl
from pytorch_lightning.cli import instantiate_class


from detectron2.data.common import MapDataset


class DataModule(pl.LightningDataModule):
    def __init__(self, batch_size, num_workers, 
        train_mapper, val_mapper, 
        train_dataset: Dataset, val_dataset: Dataset,
    ):
        super().__init__()
        self.save_hyperparameters('batch_size', 'num_workers')
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_mapper = train_mapper
        self.val_mapper = val_mapper
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

    def train_dataloader(self):
        return DataLoader(MapDataset(self.train_dataset, self.train_mapper), batch_size=self.batch_size, collate_fn=self.train_dataset.collate_fn,
            shuffle=True, num_workers=self.num_workers, pin_memory=True, drop_last=True)
    
    def val_dataloader(self):
        return DataLoader(MapDataset(self.val_dataset, self.val_mapper), batch_size=self.batch_size, collate_fn=self.val_dataset.collate_fn,
            shuffle=False, num_workers=self.num_workers, pin_memory=True, drop_last=False)


class Module(pl.LightningModule):
    def __init__(self, network: nn.Module, solver: dict, evaluator):
        super().__init__()
        self.save_hyperparameters(solver)
        self.network = network
        self.solver = solver
        # for eval
        # TODO: rewrite to register_buffer
        self.cls_name = evaluator['cls_name']
        self.val_multiclass_recall = evaluator['recall']
        self.val_multiclass_average_precision = evaluator['average_precision']
        self.val_acc1 = evaluator['accuracy@1']
        self.val_acc3 = evaluator['accuracy@3']
        # for label mapping
        self.label_mapping = {k: v for k, v in enumerate(self.cls_name)}

    def training_step(self, batch, idx):
        batch_size = self.trainer.train_dataloader.loaders.batch_size
        loss = self.network(batch)
        self.log("Training loss", loss, rank_zero_only=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch, idx):
        batch_size = self.trainer.val_dataloaders[0].batch_size
        loss, logits, labels, images = self.network(batch)
        # batch_size = len(logits)
        self.log("Validation loss", loss, sync_dist=True, batch_size=batch_size)
        self.val_multiclass_average_precision(logits, labels)
        self.val_acc1(logits, labels)
        self.val_acc3(logits, labels)
        self.log("Validation mAP", self.val_multiclass_average_precision, on_epoch=True,
                batch_size=batch_size)
        self.log("Validation acc@1", self.val_acc1, on_epoch=True, batch_size=batch_size)
        self.log("Validation acc@3", self.val_acc3, on_epoch=True, batch_size=batch_size)
        self.val_multiclass_recall.update(logits, labels)

        return images, logits.max(dim=1)[1], labels

    def validation_epoch_end(self, outputs):
        batch_size = self.trainer.val_dataloaders[0].batch_size
        # for non-scaler metrics
        for cls, v in zip(self.cls_name, self.val_multiclass_recall.compute()):
            self.log(f"{cls} recall@1", v, sync_dist=True, batch_size=batch_size)
        self.val_multiclass_recall.reset()

    # detectron2 version
    def configure_optimizers(self):
        # from detectron2.modeling.backbone.vit import get_vit_lr_decay_rate
        # from src.optim_utils import get_vit_lr_decay_rate
        from detectron2.solver import get_default_optimizer_params
        print(f"lr:{self.solver['optimizer']['rest_lr']}")
        all_params = []
        if hasattr(self.network, 'backbone'):
            backbone_params = get_default_optimizer_params(
                self.network.backbone,
                base_lr=self.solver['optimizer']['pretrained_lr'],
                weight_decay_norm=0,
                overrides={
                    'pos_embed': {'weight_decay': 0.0},
                    'positional_embedding': {'weight_decay': 0.0},
                },
            )
            all_params.extend(backbone_params)
        if hasattr(self.network, 'transformer'):
            transformer_params = get_default_optimizer_params(
                self.network.transformer,
                base_lr=self.solver['optimizer']['pretrained_lr'],
                weight_decay_norm=0,
                overrides={
                    'pos_embed': {'weight_decay': 0.0},
                    'positional_embedding': {'weight_decay': 0.0},
                },
            )
            all_params.extend(transformer_params)
        other_params = []
        for name, param in self.network.named_parameters():
            if not name.startswith('backbone') and not name.startswith('transformer'):
                other_params.append(param)
        all_params.extend([{'params': other_params, 'lr': self.solver['optimizer']['rest_lr']}])
        
        optimizer = torch.optim.AdamW(all_params, weight_decay=self.solver['optimizer']['weight_decay'])

        lr_scheduler = instantiate_class(optimizer, self.solver['lr_scheduler'])
        return [optimizer], [lr_scheduler]
    