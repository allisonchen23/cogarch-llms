#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --gres=gpu:rtx_3090:2          # the number of GPUs requested
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%j_%x_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%j_%x_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/filter_lang_clean_html/10_coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument.csv \
--text_column description \
--gpt_prompt_mode multi_class \
--gpt_response_type prediction \
--gpt_model gpt-35-allison \
--experiment_id imagenet_captions/coarse \
--n_test 150 \
--mask_class_mode oj ovistshing sloutly reede philitzes matcutious forminsting bithe bumbleaniston wattucturic \

# --mask_class_mode fake \
# --mask_class_seed 0 \
# --gpt_model gpt-35-allison gpt-4 \