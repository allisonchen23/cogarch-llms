#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --gres=gpu:l40:3          # the number of GPUs requested
#SBATCH --mem=150G             # memory
#SBATCH -o slurm_logs/%j_%x_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%j_%x_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second
#SBATCH --mail-user=allisonchen@princeton.edu
#SBATCH --mail-type=ALL
#SBATCH --array=2%2
#SBATCH -w node402

python run_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--use_val \
--k 0 \
--text_column tags \
--model_name lmsys/vicuna-13b-v1.5 \
--experiment_id "full_instructions/match_query/match_response_stem" \
--n_test 50 \
--class_name_column category${SLURM_ARRAY_TASK_ID} \
--shuffle_class_list_seed 0 \
--shuffle_test_seed 0 \
--mask_label_in_description \
--mask_string [OMIT] \
--query_mode probability \
--probability_mode dcpmi \
--fake_label_mode spaces \
--prompt_response 
