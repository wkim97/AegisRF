#!/bin/bash
set -e
OUT=${OUT:-logs/classification}
for SCENE in chair drums ficus hotdog lego materials mic ship; do
    python train_cls.py --scene $SCENE --nerf_ckpt checkpoints/nerf_synthetic/$SCENE.tar --out_dir $OUT/$SCENE
    python eval_cls.py --ckpt $OUT/$SCENE/030000.pt
done
python scripts/summarize.py $OUT/*/030000_eval/metrics.json
