#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%j_%x_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%j_%x_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second
#SBATCH --mail-user=allisonchen@princeton.edu
#SBATCH --mail-type=ALL

python run_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--k 0 \
--custom_test_path /n/fs/ac-alignment/lang-visual-survey2/resources/l2_test.csv \
--text_column description \
--model_name gpt-4 \
--experiment_id "imagenet_captions/human_survey" \
--class_name_column category2 \
--mask_label_in_description \
--class_subset_path /n/fs/ac-alignment/lang-visual-survey2/copied_files/l2_classes.txt \
--mask_label_in_description \
--mask_string [OMIT] \
--query_mode prompt \
--region australia-east \

