#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second
#SBATCH --mail-user=allisonchen@princeton.edu
#SBATCH --mail-type=ALL

conda run -n llm-fsl-env python run_gpt_few_shot_ai_sandbox.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--k 3 \
--text_column tags \
--gpt_model gpt-6-luna \
--reasoning_level xhigh \
--experiment_id "modern_llms/gpt-6-luna/knowledge-ablate/reasoning-xhigh" \
--n_test 2500 \
--class_name_column category3 \
--random_sample_k_seed 0 \
--shuffle_train_seed 0 \
--shuffle_test_seed 0 \
--fake_label_mode fake_gpt \
--fake_label_seed 0 \
--mask_label_in_description \
--mask_string [OMIT]
