#!/bin/bash
set -e
OUT=${OUT:-logs/localization}
for SCENE in scene0000_00 scene0030_00 scene0246_00 scene0250_00 scene0575_00 \
             scene0621_00 scene0430_00 scene0529_00 scene0593_00 scene0697_00; do
    python train_loc.py --scene $SCENE --out_dir $OUT/$SCENE
    python eval_loc.py --ckpt $OUT/$SCENE/030000.pt
done
python scripts/summarize.py $OUT/*/030000_eval/metrics.json
