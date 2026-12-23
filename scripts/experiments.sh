#!/usr/bin/env bash
# Commands for the experiments of the paper. Usage:
#
#   bash scripts/experiments.sh <experiment> <seed>
#
# <experiment> is one of: vocab_size, training_samples, rules, role_bias, architectures.
# Data, runs and results are written under ./data, ./runs and ./results (override with DATA, RUNS, RESULTS).
# The vocabulary-size (V >= 500) and training-samples runs of the paper additionally used --early_stop, which
# ends training once validation accuracy has been >= 99.9% for five evaluations.
# Every run needs one GPU; unshared_positions needs about 40 GB of GPU memory and is run without --fp16.
set -euo pipefail
EXP=${1:?experiment}; SEED=${2:?seed}
DATA=${DATA:-data}; RUNS=${RUNS:-runs}; RESULTS=${RESULTS:-results}

# optimiser settings shared by all runs
COMMON="--do_train --do_eval --per_device_train_batch_size 24 --per_device_eval_batch_size 24
        --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.1 --report_to none --seed $SEED"
# evaluate every 250 steps; checkpoints every 250 steps until accuracy plateaus, then every 2000
DENSE="--eval_strategy steps --eval_steps 250 --logging_steps 250 --save_strategy no
       --dense_save_steps 250 --sparse_save_steps 2000"

case $EXP in

vocab_size)   # ABA/ABB, 2M prompts, V from 50 to 10000, 200k steps
  for V in 50 100 500 1000 2000 4000 8000 10000; do
    python generate_data.py --vocab_size $V --n_train 2000000 --n_val 2000 --seed 0 --out $DATA/vocab$V
    python train.py --arch transformer --data_dir $DATA/vocab$V --vocab_size $V --output_dir $RUNS/vocab$V/seed$SEED \
        $COMMON $DENSE --fp16 --max_steps 200000
    python flip_rate.py --all_checkpoints $RUNS/vocab$V/seed$SEED --out $RESULTS/vocab${V}_seed$SEED.json
  done ;;

training_samples)   # V = 10000, N distinct training prompts, 30k steps
  for N in 200 1000 5000 20000 50000 100000 200000; do
    python generate_data.py --vocab_size 10000 --n_train $N --n_val 500 --seed 0 --out $DATA/ntrain$N
    python train.py --arch transformer --data_dir $DATA/ntrain$N --vocab_size 10000 --output_dir $RUNS/ntrain$N/seed$SEED \
        $COMMON $DENSE --fp16 --max_steps 30000
    python flip_rate.py --all_checkpoints $RUNS/ntrain$N/seed$SEED --out $RESULTS/ntrain${N}_seed$SEED.json
  done ;;

rules)   # ten length-5 rules at V = 100, one pass over 2M prompts; the flip rate is measured on ABABA vs ABABB
  python generate_data.py --ten_rules --vocab_size 100 --n_train 2000000 --n_val 5000 --seed 0 --out $DATA/rules10
  python train.py --arch transformer --data_dir $DATA/rules10 --vocab_size 100 --output_dir $RUNS/rules10/seed$SEED \
      $COMMON --fp16 --max_steps 83333 --eval_strategy steps --eval_steps 250 --logging_steps 250 \
      --save_strategy no --save_only_model --dense_save_steps 500 --dense_until_step 50000 --sparse_save_steps 2000
  python flip_rate.py --all_checkpoints $RUNS/rules10/seed$SEED --rules ABABA ABABB --out $RESULTS/rules10_seed$SEED.json ;;

role_bias)   # V = 100, a fraction f of the vocabulary is role-exclusive, 5M prompts, 200k steps
  for F in 0.0 0.25 0.5 0.75 1.0; do
    python generate_data.py --vocab_size 100 --bias_frac $F --n_train 5000000 --n_val 5000 --n_test 5000 --seed 0 \
        --out $DATA/bias$F
    python train.py --arch transformer --data_dir $DATA/bias$F --vocab_size 100 --output_dir $RUNS/bias$F/seed$SEED \
        $COMMON $DENSE --fp16 --max_steps 200000
    CKPT=$(ls -d $RUNS/bias$F/seed$SEED/checkpoint-* | sort -t- -k2 -n | tail -1)
    python flip_rate.py --checkpoint $CKPT --bias_frac $F --out $RESULTS/bias${F}_seed$SEED.json
  done ;;

architectures)   # V = 10000, one pass over 5M prompts (208,334 steps)
  python generate_data.py --vocab_size 10000 --n_train 5000000 --n_val 10000 --seed 0 --out $DATA/arch
  SPARSE="--eval_strategy steps --eval_steps 500 --logging_steps 500 --save_strategy steps --save_steps 10000"
  for ARCH in transformer shared_qkv pure_mlp unshared_positions mlp_attention; do
    OUT=$RUNS/arch_$ARCH/seed$SEED
    case $ARCH in
      unshared_positions) EXTRA="" ;;                                 # full precision, see header
      mlp_attention)      EXTRA="--fp16 --learning_rate 3e-4" ;;      # paper: two GPUs via torchrun --nproc_per_node=2
      *)                  EXTRA="--fp16" ;;
    esac
    python train.py --arch $ARCH --data_dir $DATA/arch --vocab_size 10000 --output_dir $OUT \
        $COMMON $SPARSE --num_train_epochs 1 $EXTRA
    CKPT=$(ls -d $OUT/checkpoint-* | sort -t- -k2 -n | tail -1)
    python flip_rate.py --arch $ARCH --checkpoint $CKPT --out $RESULTS/arch_${ARCH}_seed$SEED.json
  done ;;

*) echo "unknown experiment: $EXP"; exit 1 ;;
esac
