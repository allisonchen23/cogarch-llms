#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --gres=gpu:rtx_3090:1          # the number of GPUs requested
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second
#SBATCH --mail-user=allisonchen@princeton.edu
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
#SBATCH --array=3,8,16,32,64,128

python src/baselines/image_model_scratch.py \
--n_train ${SLURM_ARRAY_TASK_ID} \
--train_split 0.95 0.05 \
--lr 1e-2 \
--n_epochs 100 
