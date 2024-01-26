import argparse
import os, sys
import re

import baselines.sentence_embedding_baselines as sentence_embedding_baselines
sys.path.insert(0, 'src')
from utils import gpt_utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--n_train', type=int, default=3,
                        help='Number of training samples for each class')
    
    args = parser.parse_args()
    region = 'australia-east'   
    openai_client = gpt_utils.authenticate(
        azure=True,
        region=region
    )

    text_column = 'tags'
    embedding_model = 'text-embedding-ada-002'
    embedding_cache_path_template = os.path.join('baselines', embedding_model, 'cache', 'category{}_embedding_cache.pickle')
    # descriptions_prompt = 'An image can be described by these tags: '
    descriptions_prompt = None
    debug = False
    return_neighbors = True

    # Modifiable parameters
    labels_prompt = 'This is a(n) '  # Zero shot classification
    # n_train = 5
    select_train_seed = 0
    # K-shot classification
    drop_omit = True
    n_neighbors = 3
    weights = 'uniform'
    distance_metric = 'minkowski'  # ['minkowski', 'cosine']
    shuffle_train_seed = None

    # baseline_mode = 'k-shot' # ['0-shot', 'k-shot']
    # assert baseline_mode in ['0-shot', 'k-shot']
    
    gpt_output_dirs = [
        'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',   
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/'
    ]

    for idx, dir in enumerate(gpt_output_dirs):
        gpt_outputs_csv_path = os.path.join(dir, 'gpt_outputs.csv')
        class_name_column = re.search(r'category\d+', dir).group(0)
        category_idx = int(class_name_column.split('category')[1])
        embedding_cache_path = embedding_cache_path_template.format(category_idx)
        
        # class_name_column = 'category{}'.format(category_idxs[idx])

        # if baseline_mode == '0-shot':
        #     zero_shot_baseline(
        #         gpt_outputs_csv_path=gpt_outputs_csv_path,
        #         openai_client=openai_client,
        #         embedding_model=embedding_model,
        #         descriptions_prompt=descriptions_prompt,
        #         labels_prompt=labels_prompt,
        #         embedding_cache_path=embedding_cache_path,
        #         drop_omit=drop_omit,
        #         debug=debug)
        # elif baseline_mode == 'k-shot':
        try:
            sentence_embedding_baselines.cherry_pick_baseline(
                gpt_outputs_csv_path=gpt_outputs_csv_path,
                class_name_column=class_name_column,
                # Cherry picking parameters
                n_train=args.n_train,
                select_train_seed=select_train_seed,
                openai_client=openai_client,
                text_column=text_column,
                embedding_model=embedding_model,
                descriptions_prompt=descriptions_prompt,
                embedding_cache_path=embedding_cache_path,
                drop_omit=drop_omit,
                shuffle_train_seed=shuffle_train_seed,
                # KNN parameters
                n_neighbors=n_neighbors,
                weights=weights,
                return_neighbors=return_neighbors,
                distance_metric=distance_metric,
                debug=debug)
        except Exception as e:
            print(e) 
            continue