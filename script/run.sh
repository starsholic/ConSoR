#!/bin/bash
cd ..
dims=(192)

for dim in ${dims[@]}; do
  export CUDA_VISIBLE_DEVICES=0,1
  python -m train fit --config train/configs/pipa_domain/base.yaml \
  --config train/configs/pipa_domain/clipsocial_shared_SAN.yaml \
  --model.network.init_args.frcnn_dim ${dim} \
  --model.network.init_args.vit_version vit_w${dim}n6d4_patch16 \
  --trainer.logger.init_args.name clipsocial_pipa_domain
done