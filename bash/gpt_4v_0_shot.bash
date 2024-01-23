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
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
#SBATCH --array=0,1,2,3%1

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--k 0 \
--text_column tags \
--gpt_model gpt-4-vision-preview \
--gpt_4v \
--experiment_id imagenet_captions/clean_filter_lang/hierarchy \
--n_test 2500 \
--n_test_batch 10 \
--class_name_column category${SLURM_ARRAY_TASK_ID} \
--shuffle_class_list_seed 0 \
--random_sample_k_seed 0 \
--shuffle_test_seed 0 \
--mask_label_in_description \
--mask_string [OMIT] \
--region australia-east \



