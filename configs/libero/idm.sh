# Language-blind wrist Flow-IDM (512 x 4, ~39.5M parameters). Train 3 seeds for the 3-IDM ensemble.
# Inputs: 3 history + current agentview frames, the 8-frame plan, current wrist frame, proprio (eef position + gripper qpos).
#   DATA=... bash scripts/launch.sh configs/libero/idm.sh <seed>
# On the 2D-augmented root the paper also drops the main or the wrist camera (10% each): append -- --cam_drop 0.1,0.1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SEED_IDM=${1:?seed}
MODULE=swiftwam.idm
S1=${S1:-$OUT/wm_stage1/ckpt.pt}     # supplies the data settings and the head-feature normalization
OUT=$OUT/idm_s$SEED_IDM.pt
H5=${H5:-$(dirname "$DATA")/h5}      # the official LIBERO hdf5 files (actions; scripts/data_libero.sh links them next to the roots)
ARGS=(--ih 3 --H 8 --d 512 --depth 4 --fsteps 10
  --wrist 1 --proprio robot0_eef_pos,robot0_gripper_qpos
  --steps 48000 --bs 256 --lr 5e-4 --wd 0.05 --noise 0.1 --bal 0.5 --prefetch
  --wm "$S1" --data "$DATA" --h5 "$H5" --seed $SEED_IDM --out "$OUT")
