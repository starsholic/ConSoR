import os
from pytorch_lightning.cli import LightningCLI

from .lightning import DataModule, Module


class MyLightningCLI(LightningCLI):
    def before_instantiate_classes(self):
        log_dir = self.config.fit.trainer.logger.init_args.save_dir if hasattr(self.config, 'fit') else self.config.validate.trainer.logger.init_args.save_dir
        if not os.path.exists(os.path.join(log_dir, 'wandb')):
            os.makedirs(os.path.join(log_dir, 'wandb'))

if __name__ == "__main__":
    MyLightningCLI(
        model_class=Module,
        datamodule_class=DataModule,
        save_config_callback=None, # TODO: check
        # subclass_mode_model=True,
        parser_kwargs={"parser_mode": "omegaconf"},
    )