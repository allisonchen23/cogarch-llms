#!/bin/bash
jid1=$(sbatch bash/gpt_4/hierarchy_tags_mask_custom.bash)
echo $jid1
# jid2=$(sbatch --dependency=afterany:$jid1 bash/gpt_4/hierarchy_tags_mask_gpt.bash)