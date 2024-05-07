#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --gres=gpu:l40:3          # the number of GPUs requested
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_%x_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_%x_err.txt         # send stderr to errfile
#SBATCH -t 24:00:00           # time requested in hour:minute:second
#SBATCH --mail-user=allisonchen@princeton.edu
#SBATCH --mail-type=ALL
#SBATCH --array=0-8

python run_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--use_val \
--k 3 \
--text_column tags \
--model_name liuhaotian/llava-v1.6-vicuna-13b \
--experiment_id "sensitivity" \
--n_test 250 \
--class_name_column category$((${SLURM_ARRAY_TASK_ID}%3)) \
--random_sample_k_seed 0 \
--shuffle_train_seed 2 \
--shuffle_test_seed 0 \
--shuffle_class_list_seed $((${SLURM_ARRAY_TASK_ID}/3)) \
--mask_label_in_description \
--mask_string [OMIT] \
--query_mode prompt \