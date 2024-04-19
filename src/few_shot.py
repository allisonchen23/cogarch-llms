# import argparse
from datetime import datetime
from functools import partial
import math
import numpy as np
import os
import pandas as pd
# import pickle
# import re
import string
import sys
import time
from tqdm import tqdm
# import wandb

sys.path.insert(0, 'src')
from utils.utils import ensure_dir, list_to_dict, read_file, read_lists, informal_log, read_pickle, write_file
from utils import gpt_utils, llama_utils
from utils.data_utils import filter_n_tags, get_data_split_dir, get_data_split, get_image_path, mask_label_in_description
from constants import FAKE_CLASS_GPT_PATH, FAKE_CLASS_CUSTOM_PATH, TOKEN_LIMITS, FAMILY_MAP
from prompt_maker import PromptEngineer
from prompter import Prompter


'''
Helpers for k-shot sampling
'''

def seed_string(seed):
    return 'random' if type(seed) == int and seed < 0 else seed

def get_k_samples(df,
                  k,
                  class_name_column,
                  class_subset=None,
                  random_sample_k_seed=None,
                  shuffle_train_labels_seed=None):
    '''
    Given path to training CSV and a value of k, return descriptions and labels for sampled data.

    Arg(s):
        df : pd.DataFrame
        k : int
            Number of samples/class to learn from
        class_name_column : str
            name of column that stores the class name
        class_subset : list[str] or None
            if None, return k samples per class.
            Otherwise return k samples per class in class_subset
        random_sample_k_seed : int or None
            seed for selecting k training samples per class
            Does not abide by conventional seed standard for this file :( (int is seed, None is random)
        shuffle_train_labels_seed : int or None
            seed for shuffling training labels randomly
            None means do not shuffle,
            <0 means random
            >=0 sets the seed

    Returns:
        pd.DataFrame : training samples
    '''
    
    assert type(k) == int

    # Zero shot case
    if k == 0:
        return pd.DataFrame(columns=df.columns)  # return empty dataframe with same columns as df

    samples = []
    if class_subset is not None:
        unique_class_names = class_subset
    else:
        unique_class_names = sorted(list(set(df[class_name_column].to_list())))

    for class_name in unique_class_names:
        class_df = df[df[class_name_column] == class_name]
        class_samples = class_df.sample(n=k, random_state=random_sample_k_seed)
        samples.append(class_samples)
    samples = pd.concat(samples)

    # If desired, shuffle training labels associated with each data point randomly
    if shuffle_train_labels_seed is not None:
        if shuffle_train_labels_seed < 0:
            rng = np.random.RandomState(None)
        else:
            rng = np.random.RandomState(shuffle_train_labels_seed)
        samples[class_name_column] = rng.permutation(samples[class_name_column])

    return samples

def _get_labels(unique_class_names,
                fake_label_mode,
                fake_label_seed=0):
    '''
    Given unique class names and masking strategy, return a list of labels corresponding to each label in unique_class_names

    Arg(s):

    Returns:
        list[str] of same length as unique_class_names
    '''
    if len(fake_label_mode) == 0:
        return unique_class_names

    n_classes = len(unique_class_names)
    if len(fake_label_mode) == 1:
        if fake_label_mode[0] == 'numeric':
            return [str(i) for i in range(n_classes)]
        elif fake_label_mode[0] == 'alpha_lower':
            return list(string.ascii_lowercase)[:n_classes]
        elif fake_label_mode[0] == 'alpha_upper':
            return list(string.ascii_uppercase)[:n_classes]
        elif fake_label_mode[0] == 'spaces':
            return [s.replace('_', ' ') for s in unique_class_names]
        elif 'fake' in fake_label_mode[0]:
            if fake_label_mode[0] == 'fake_gpt':
                class_list = read_file(FAKE_CLASS_GPT_PATH)
            elif fake_label_mode[0] == 'fake_custom':
                class_list = read_file(FAKE_CLASS_CUSTOM_PATH)
            else:
                raise ValueError("Unsupported masking mode '{}'".format(fake_label_mode[0]))
            
            assert len(class_list) >= n_classes, "Have {} classes, but fake class list only contains {} names".format(
                n_classes, len(class_list)
            )
            if type(fake_label_seed) == int:
                if fake_label_seed < 0:
                    rng = np.random.RandomState(None)
                else:
                    rng = np.random.RandomState(fake_label_seed)
                return rng.choice(class_list, size=n_classes, replace=False)
            else: # seed is None, select first n_classes
                return class_list[:n_classes]
        else:
            raise ValueError("Unsupported masking mode '{}'".format(fake_label_mode[0]))
    else:
        assert len(fake_label_mode) == n_classes, "Received invalid number of custom labels {}. Expected {} labels".format(fake_label_mode, n_classes)
        assert len(set(fake_label_mode)) == len(fake_label_mode), "Received duplicates in new classes: {}".format(fake_label_mode)
        return fake_label_mode
        
def shuffle_tags_fn(df,
                 delim=', ',
                 text_column='description',
                 seed=None):
    '''
    Return df with tags shuffled
    '''
    def _shuffle(tag_str):
        tags = np.array(tag_str.split(delim))
        rng = np.random.RandomState(seed)
        rng.shuffle(tags)
        return delim.join(tags)
    df[text_column] = df[text_column].map(_shuffle)
    return df
        
def encode_images(file_names,
                  cache):
    '''
    Given list of image names and the cache, return list of encodings and updated cache

    Arg(s):
        file_names : list[str]
        cache : dict[str : str]

    Returns:
        encodings, paths, cache
    '''
    paths = [get_image_path(file_name) for file_name in file_names]
    encodings = []
    for file_name, path in zip(file_names, paths):
        if file_name in cache:
            encodings.append(cache[file_name])
        else:
            encoding = gpt_utils.encode_image(path)
            cache[file_name] = encoding
            encodings.append(encoding)

    return encodings, paths, cache

def calculate_sleep_buffer(sample_messages,
                           model,
                           max_tokens_per_min,
                           high_image_res):
    '''
    Given sample prompts and the maximum tokens per limit, calculate approximate minimum sleep buffer

    Arg(s):
        sample_prompts : list[list[JSON]]
            list of message payloads
        model : str
            name of model
        max_tokens_per_min : int
            model limit of tokens per minute
    
    Returns:
        float : approximated sleep buffer
    '''

    n_tokens_per_prompt = []
    if 'gpt-35' in model:
        tiktoken_model = 'gpt-35-turbo'
    elif 'claude' in model:
        tiktoken_model = 'gpt-4'
    else:
        tiktoken_model = model

    for message in sample_messages:
        n_tokens = gpt_utils.count_messages_token(
            message=message,
            model=tiktoken_model,
            high_image_res=high_image_res
        )
        n_tokens_per_prompt.append(n_tokens)
    mean_tokens_per_prompt = np.max(n_tokens_per_prompt) * 1.75 # multiply by 1.75 for buffer

    # If Claude model, tends to use more tokens than GPT calculates
    if 'claude' in model:
        mean_tokens_per_prompt *= 1.145  # Calculated by seeing the ratio of Claude:GPT tokens for same input

    sleep_buffer = max(
        0.1,  # Minimum sleep buffer of 0.1 seconds
        mean_tokens_per_prompt / max_tokens_per_min * 60) # Multiply by 60 for 60 seconds / min
    return sleep_buffer

def k_shot_prompting(model_name,
                     csv_path,
                     split_percents,
                     use_val,
                     custom_test_path,
                     class_name_column,
                     class_name_extraction_fn,
                     class_subset,
                     text_column,
                     k,
                     # minimum tag filtering
                     min_n_tags,
                     subset_n_tags,
                     subset_n_tags_seed,
                     # Random sampling training samples
                     random_sample_k_mode,
                     random_sample_k_seed,
                     dataset_id,
                    #  gpt_prompt_mode,
                    #  gpt_response_type,
                     prompt_none,
                     # Fake labels and masking strings
                     do_mask_label_in_description,
                     mask_string,
                     fake_label_mode,
                     fake_label_seed,
                     prompt_response, # whether or not to prompt the response in the ASSISTANT
                     # Seeds for shuffling (None means no shuffle)
                     shuffle_class_list_seed,
                     shuffle_tags_seed,
                     shuffle_train_seed,
                     shuffle_train_labels_seed,
                     #  shuffle_test_mode,
                     shuffle_test_seed,
                     # Querying parameters
                     n_test,
                     n_test_batch,
                     query_mode,
                     probability_mode,
                     # GPT parameters
                     azure,
                     region,
                     sleep_buffer,
                     temperature,
                     log_frequency,
                     save_frequency,
                     seed=0,
                     n_attempts=3,
                     flag_filtered_content=True,
                     # GPT-4V parameters
                     use_images=False,
                     high_image_res=False,
                     experiment_id='',
                     overwrite=False,
                     debug=False,
                     no_model=False):
    '''
    Arg(s):
        csv_path : str
            path to raw data CSV
        split_percents : list[float]
            3 element list for percent of data in train/val/test
        class_name_column : str
            Name in CSV that contains class names
        class_name_extraction_fn : method
            function to extract cleaned class name from class_name_column.
            If None, no processing done
        k : int
            number of samples per class
        random_sample_k : bool
            whether to randomly sample the k-shot examples (use seed or not)
        azure : bool
            whether to use Azure authentication or not
        mask_label_in_description : bool
            if True, mask all instances of the label in each description for k-shot training and testing
        fake_label_mode : list[str]
            If empty, use stored class labels
        shuffle_train : bool
            whether to shuffle training prompts or not
        shuffle_test_mode : str or None
            how to shuffle test data ['random', 'seed', None]
        # description_mode : str
        #     'combined' or 'separate'. Whether the descriptions are single captions or combined for a single stimulus
        model_name : str
            model type
        sleep_buffer : int
            number of second between each GPT request (to avoid rate limit errors)
        temperature : float
            temperature for GPT
        log_frequency : int
            Number of test samples to print progress for
        save_frequency : int
            number of test samples before saving outputs
        n_test : int or None
            number of test samples to run. If None, do all
        debug : bool
            if True, do not send requests to OpenAI API, return 0.0

    '''
    func_params = locals().copy()

    # Obtain data splits
    train_df, val_df, test_df, unique_class_names = get_data_split(
        csv_path=csv_path,
        dataset_id=dataset_id,
        split_percents=split_percents,
        class_name_column=class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        seed=seed,
        overwrite=False)
    
    # Validation set or custom_test_path
    if use_val:
        assert custom_test_path is None, "Cannot set use_val=True and pass a custom_test_path"
        test_df = val_df
    # Overwrite test set
    elif custom_test_path is not None:
        test_df = read_file(custom_test_path)

    n_classes = len(unique_class_names)

    # Assert class_subset in unique_class_names
    if class_subset is not None:
        set_class_subset = set(class_subset)
        assert set_class_subset.intersection(set(unique_class_names)) == set_class_subset, "intersection: {} subset: {}".format(
            set_class_subset.intersection(set(unique_class_names)),
            set_class_subset
        )
    
    # Get list of bad test and train idxs (e.g. GPT rejects description, masking at some level results in no tags left)
    data_split_dir = get_data_split_dir(
        csv_path=csv_path,
        dataset_id=dataset_id
    )
    if use_val:
        omit_test_idxs_path = os.path.join(data_split_dir, 'omit_val_idxs.txt')
    else:
        omit_test_idxs_path = os.path.join(data_split_dir, 'omit_test_idxs.txt')
    
    if os.path.exists(omit_test_idxs_path):
        omit_test_idxs = read_file(omit_test_idxs_path)
        # Convert values from str -> int and make into a set
        omit_test_idxs = set([int(i) for i in omit_test_idxs]) 
    else:
        omit_test_idxs = set()

    omit_train_idxs_path = os.path.join(data_split_dir, 'omit_train_idxs.txt')
    if os.path.exists(omit_train_idxs_path):
        omit_train_idxs = read_file(omit_train_idxs_path)
        omit_train_idxs = set([int(i) for i in omit_train_idxs])
    else:    
        omit_train_idxs = set()

    # Drop elements from train_df that should be omitted
    train_df = train_df.drop(omit_train_idxs, axis=0)    

    '''
    Make save directory
    '''
    # String for masking labels
    if len(fake_label_mode) == 0:
        fake_label_str = 'fake_label_None'
    elif len(fake_label_mode) == 1:
        fake_label_str = 'fake_label_{}'.format(fake_label_mode[0])
        if 'fake' in fake_label_mode[0]:
            fake_label_str += '_{}'.format(fake_label_seed)
    else:
        fake_label_str = 'fake_label_custom'

    # String for train/val/test splits
    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    # if no_model:
    #     experiment_id = os.path.join(experiment_id, 'no_model')
    
    assert model_name in FAMILY_MAP.keys(), "Model {} not yet supported".format(model_name)
    family_name = FAMILY_MAP[model_name]
    model_str = os.path.join(family_name, model_name.replace('/', '-'))
    if use_images:
        model_str += '/use_images'
        if 'gpt' in model_name:
            model_str += '_{}_res'.format('high' if high_image_res else 'low')
    if prompt_response and family_name == 'llama':
        model_str += '-prompt_response'

    save_dir = os.path.join(
        'saved' if not use_val else 'saved_val',
        '{}'.format('no_model' if no_model else ''),
        '{}_shot'.format(k),
        experiment_id,  # user defined additional strings
        dataset_id,  # name of CSV file
        'custom_test' if custom_test_path is not None else '',
        '{}_column'.format(text_column),
        '{}_classes'.format(n_classes),
        'class_col_{}'.format(class_name_column),
        'subset_{}'.format('-'.join(class_subset) if class_subset is not None else 'all'),
        'prompt_none' if prompt_none else 'no_none',
        'n_test_batch_{}'.format(n_test_batch),
        'min_tags_{}'.format(min_n_tags),
        'subset_n_tags_{}_seed_{}'.format(subset_n_tags, seed_string(subset_n_tags_seed)),
        fake_label_str,  # mask_none, mask_numeric, mask_upper, mask_lower, mask_custom
        'mask_label_{}'.format(mask_string if do_mask_label_in_description else None),
        model_str, # gpt-35-allison, gpt-35-instruct-allison, gpt-4, or 
        'query_{}'.format(query_mode if query_mode != 'probability' else '{}_{}'.format(query_mode, probability_mode)),
        'sample_k_{}'.format('{}_{}'.format(random_sample_k_mode, random_sample_k_seed) if random_sample_k_mode == 'seed' else random_sample_k_mode),
        'shuffle_train_seed_{}'.format(seed_string(shuffle_train_seed)),
        'shuffle_train_labels_seed_{}'.format(seed_string(shuffle_train_labels_seed)),
        'shuffle_class_list_{}'.format(seed_string(shuffle_class_list_seed)),
        'shuffle_tags_{}'.format(seed_string(shuffle_tags_seed)),
        'shuffle_test_seed_{}'.format(seed_string(shuffle_test_seed)),
        split_str,  # train_val_test
        )  

    if debug:
        save_dir = os.path.join('debug', save_dir)
    
    
    # Check if post-processing has already been done
    if os.path.exists(os.path.join(save_dir, 'metrics.json')):
        raise ValueError("Looks like directory {} has already been post-processed. If you wish to overwrite results, remove file 'metrics.json'. Otherwise provide new save directory.".format(
            save_dir
        ))
    # Create save directory and log file
    ensure_dir(save_dir)
    log_dir = os.path.join(save_dir, 'logs')
    ensure_dir(log_dir)

    # Save function parameters
    params_save_path = os.path.join(log_dir, 'parameters.json')
    write_file(func_params, params_save_path)
    if debug:
        log_path = os.path.join(log_dir, '{}_debug.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    else:
        log_path = os.path.join(log_dir, '{}.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    informal_log("Created save directory at {}".format(save_dir), log_path)
    informal_log("Data CSV path: {}".format(csv_path), log_path)

    # Save unique classes in save_dir
    unique_classes_save_path = os.path.join(save_dir, 'classes.txt')
    if class_subset is not None:
        write_file(class_subset, unique_classes_save_path, overwrite=True)    
    else:
        write_file(unique_class_names, unique_classes_save_path, overwrite=True)
    
    # Filter samples based on minimum number of tags and select subset of tags
    if min_n_tags is not None and min_n_tags > 0:
        train_df = filter_n_tags(
            df=train_df,
            min_n_tags=min_n_tags,
            subset_n_tags=subset_n_tags,
            subset_n_tags_seed=subset_n_tags_seed,
            keep_tag_order=True,
            text_column=text_column,
            delim=', '
        )

        test_df = filter_n_tags(
            df=test_df,
            min_n_tags=min_n_tags,
            subset_n_tags=subset_n_tags,
            subset_n_tags_seed=subset_n_tags_seed,
            keep_tag_order=True,
            text_column=text_column,
            delim=', '
        )

    # If desired, mask the class name from the training data and the test data
    if do_mask_label_in_description:
        if k > 0:
            # Mask descriptions
            train_df = mask_label_in_description(
                sample_df=train_df,
                class_name_column=class_name_column,
                text_column=text_column,
                mask_string=mask_string
            )
        test_df = mask_label_in_description(
            sample_df=test_df,
            class_name_column=class_name_column,
            text_column=text_column,
            mask_string=mask_string,
        )

    # Make dictionary for original class names -> masked class names
    masked_labels = _get_labels(
        unique_class_names=unique_class_names if class_subset is None else class_subset,
        fake_label_mode=fake_label_mode,
        fake_label_seed=fake_label_seed)
    label_dictionary = {}
    reverse_label_dictionary = {}
    if class_subset is None:
        for class_name, masked_label in zip(unique_class_names, masked_labels):
            label_dictionary[class_name] = masked_label
            reverse_label_dictionary[masked_label] = class_name
    else:
        for class_name, masked_label in zip(class_subset, masked_labels):
            label_dictionary[class_name] = masked_label
            reverse_label_dictionary[masked_label] = class_name
    # Save dictionary from masked_label -> original class name
    label_dictionary_save_path = os.path.join(save_dir, 'label_dictionary.json')
    write_file(reverse_label_dictionary, label_dictionary_save_path)

    # Obtain k-samples per class from training
    if random_sample_k_mode == 'seed':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            class_name_column=class_name_column,
            random_sample_k_seed=random_sample_k_seed,
            class_subset=class_subset,
            shuffle_train_labels_seed=shuffle_train_labels_seed)
    elif random_sample_k_mode == 'random':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            class_name_column=class_name_column,
            random_sample_k_seed=None,
            class_subset=class_subset,
            shuffle_train_labels_seed=shuffle_train_labels_seed)
    else:
        raise ValueError("Unsupported value '{}' for random_sample_k_mode. Expected 'seed' or 'random'".forma(
            random_sample_k_mode
        ))

    # Shuffle tags in training and testing
    if shuffle_tags_seed is None:
        pass
    elif shuffle_tags_seed >= 0:
        if k > 0:
            k_shot_train_df = shuffle_tags_fn(
                df=k_shot_train_df,
                text_column=text_column,
                seed=shuffle_tags_seed)
        test_df = shuffle_tags_fn(
            df=test_df,
            text_column=text_column,
            seed=shuffle_tags_seed)
    elif shuffle_tags_seed < 0:  # no seed
        if k > 0:
            k_shot_train_df = shuffle_tags_fn(
                df=k_shot_train_df,
                text_column=text_column,
                seed=None)
        test_df = shuffle_tags_fn(
            df=test_df,
            text_column=text_column,
            seed=None)
    
    # Shuffle order of training samples
    if type(shuffle_train_seed) == int:
        if shuffle_train_seed >=0 and k > 0:
            k_shot_train_df = k_shot_train_df.sample(n=len(k_shot_train_df), replace=False, random_state=shuffle_train_seed)
        elif shuffle_train_seed < 0 and k > 0:
            k_shot_train_df = k_shot_train_df.sample(n=len(k_shot_train_df), replace=False, random_state=None)


    # Save train_df, test_df, and k_shot_train_df
    csv_save_dir = os.path.join(save_dir, 'csvs')
    ensure_dir(csv_save_dir)
    write_file(train_df, os.path.join(csv_save_dir, 'train_split.csv'))
    if use_val:
        write_file(test_df, os.path.join(csv_save_dir, 'val_split.csv'))
    else:
        write_file(test_df, os.path.join(csv_save_dir, 'test_split.csv'))
    write_file(k_shot_train_df, os.path.join(csv_save_dir, '{}_shot_train_df.csv'.format(k)))

    if custom_test_path is None:
        index_col_name = 'index'
        # test_idxs = test_df['index'].to_list()
    else:
        index_col_name = 'test_split_idx'
        # test_idxs = test_df['test_split_idx'].to_list()
        # test_df = test_df.set_index('test_split_idx', drop=False)
    test_idxs = test_df[index_col_name].to_list()


    # Shuffle test samples
    if type(shuffle_test_seed) == int:
        if shuffle_test_seed >= 0:
            rng = np.random.RandomState(shuffle_test_seed)
        else:
            rng = np.random.RandomState(None)
        rng.shuffle(test_idxs)
        if custom_test_path is None:
            test_df = test_df.loc[test_idxs]
        else:
            test_df = test_df[test_df[index_col_name].isin(test_idxs)]

    # Drop omit_test_idxs from test_idxs. Only doing this after shuffling in order to maintain the test sample selection so that N=50 is a subset of N=100
    # Only drop if there are indices to drop
    if len(set(test_df[index_col_name]).intersection(set(omit_test_idxs))) > 0:
        informal_log("There are {} rows to drop: {}".format(
            len(set(test_df[index_col_name]).intersection(set(omit_test_idxs))),
            set(test_df[index_col_name]).intersection(set(omit_test_idxs))), log_path)
        test_idxs = list(filter(lambda x: x not in omit_test_idxs, test_idxs))
        test_df = test_df[~test_df[index_col_name].isin(omit_test_idxs)]
        # test_df = test_df.drop(omit_test_idxs, axis=0)

    # Make GPT prompts for testing data
    # TODO: verify we want to load if it exists
    test_prompts_save_path = os.path.join(save_dir, 'test_prompts.pickle')

    prompt_engineer = PromptEngineer(
        model_name=model_name,
        use_images=use_images,
        k=k,
        shuffle_class_list_seed=shuffle_class_list_seed,
        n_test=n_test,
        n_test_batch=n_test_batch
    )
    
    test_prompts, test_roles, test_sample_idxss = prompt_engineer.make_prompts(
        label_dictionary=label_dictionary,
        train_samples_df=k_shot_train_df,
        test_samples_df=test_df,
        class_name_column=class_name_column,
        text_column=text_column,
        do_mask_label_in_description=do_mask_label_in_description,
        query_mode=query_mode,
        index_col_name=index_col_name,
        prompt_response=prompt_response
    )

    # Save prompts and sample prompt
    if test_roles is not None:
        assert len(test_prompts) == len(test_roles)
        prompts = {
            'prompts': test_prompts,
            'roles': test_roles,
            'sample_idxs': test_sample_idxss
        }
        write_file(prompts, test_prompts_save_path, overwrite=True)
        informal_log("Created and saved test prompts to {}".format(test_prompts_save_path), log_path)
        sample_prompt = {
            'prompt': test_prompts[0],
            'roles': test_roles[0]
        }
        sample_test_prompt_path = os.path.join(save_dir, 'sample_test_prompt.json')
        write_file(sample_prompt, sample_test_prompt_path, overwrite=True)
    else:
        assert len(test_prompts) == len(test_sample_idxss)
        prompts = {
            'prompts': test_prompts,
            'sample_idxs': test_sample_idxss
        }
        write_file(prompts, test_prompts_save_path, overwrite=True)
        informal_log("Created and saved test prompts to {}".format(test_prompts_save_path), log_path)
        sample_prompt = {
            'prompt': test_prompts[0],
        }
        sample_test_prompt_path = os.path.join(save_dir, 'sample_test_prompt.json')
        write_file(sample_prompt, sample_test_prompt_path, overwrite=True)
    
    # Get max number of tokens for response
    if model_name == 'gpt-4-vision-preview' or family_name == 'mistral':
        if n_test_batch is None:
            max_tokens_response = 10
        else:
            max_tokens_response = 10 * n_test_batch
    elif family_name == 'llama':
        max_tokens_response = 50
    elif family_name == 'claude' and n_test_batch is not None:
        max_tokens_response = 10 * n_test_batch
    else:
        max_tokens_response = None

    # Load dictionary to keep track of outputs
    if n_test is None:
        n_test = len(test_prompts)
    outputs_save_path = os.path.join(save_dir, '{}_outputs.pickle'.format(family_name))
    if os.path.exists(outputs_save_path):
        outputs_dictionary = read_pickle(outputs_save_path)

        n_tested = len(outputs_dictionary)
        informal_log("Loaded {} saved outputs from {}".format(n_tested, outputs_save_path), log_path)
        
        if n_tested >= n_test:
            print("Already have {} outputs, only requested to test {} samples. Aborting".format(n_tested, n_test))
            return outputs_save_path
    else:
        outputs_dictionary = {}
        n_tested = 0

    '''
    Load Image Caches
    '''
    if use_images and family_name == 'gpt':
        encoding_cache_dir = os.path.join(data_split_dir, 'base64_caches')
        ensure_dir(encoding_cache_dir)
        train_encoding_cache_path = os.path.join(encoding_cache_dir, 'train_cache.pickle')

        if use_val:
            test_encoding_cache_path = os.path.join(encoding_cache_dir, 'val_cache.pickle')
        else:
            test_encoding_cache_path = os.path.join(encoding_cache_dir, 'test_cache.pickle') 

        # Load caches or start from scratch
        if os.path.exists(train_encoding_cache_path):
            train_encoding_cache = read_file(train_encoding_cache_path)
        else:
            train_encoding_cache = {}
        # Only select element from train encoding from k_shot_train_df
        train_encoding_cache_subset = {}
        train_filenames = k_shot_train_df['filename'].to_list()
        updated_train_cache = False
        # Verify train files are in cache 
        for filename in train_filenames:
            if filename in train_encoding_cache:
                train_encoding_cache_subset[filename] = train_encoding_cache[filename]
            else:
                path = get_image_path(filename)
                encoding = gpt_utils.encode_image(path)
                train_encoding_cache[filename] = encoding
                train_encoding_cache_subset[filename] = encoding
                updated_train_cache = True
        # Save updates to disk
        if updated_train_cache:
            write_file(train_encoding_cache, train_encoding_cache_path, overwrite=True)

        # For this experiment, we only care about a subset of the training data
        train_encoding_cache = train_encoding_cache_subset
        
        
        if os.path.exists(test_encoding_cache_path):
            test_encoding_cache = read_file(test_encoding_cache_path)
        else:
            test_encoding_cache = {}
        # Ensure test filenames are in cache
        test_filenames = test_df['filename'].to_list()
        updated_test_cache = False
        for filename in test_filenames:
            if filename not in test_encoding_cache:
                path = get_image_path(filename)
                encoding = gpt_utils.encode_image(path)
                test_encoding_cache[filename] = encoding
                updated_test_cache = True
        if updated_test_cache:
            write_file(test_encoding_cache, test_encoding_cache_path, overwrite=True)
        

        # Merge caches
        image_encoding_cache = train_encoding_cache | test_encoding_cache
    elif use_images and family_name == 'llama':
        
        cache_size = int(n_test * 1.1)
        informal_log("Loading {} images into LLaVA image cache".format(cache_size))
        image_encoding_cache = llama_utils.load_cache(
            df=test_df,
            start_row_idx=0,
            n_rows=cache_size)
        
        n_cached_images = cache_size
    else:
        image_encoding_cache = None
    
    # if debug and n_test > 20:
    #     n_test = 20

    # If sleep_buffer is None, calculate it automatically based on limits and token lengths of first 5 prompts
    if (family_name == 'gpt' or family_name == 'claude') and (sleep_buffer is None or sleep_buffer < 0):
        sample_prompts = test_prompts[:10] 
        sample_roles = test_roles[:10]  

        # Convert first 10 prompts -> messages
        if use_images:
            sample_messages = [gpt_utils.build_messages_4v(
                contents=test_sample_prompt,
                roles=test_role_list,
                high_image_res=high_image_res,
                encoding_cache=image_encoding_cache
            ) for test_sample_prompt, test_role_list in zip(sample_prompts, sample_roles)]
        else:
            sample_messages = [gpt_utils.build_messages(
                strings=test_sample_prompt,
                roles=test_role_list,
                gpt_model=model_name)
                for test_sample_prompt, test_role_list in zip(sample_prompts, sample_roles)]
        
        sleep_buffer = calculate_sleep_buffer(
            sample_messages=sample_messages,
            model=model_name,
            max_tokens_per_min=TOKEN_LIMITS[model_name],
            high_image_res=high_image_res
        )
        informal_log("Calculated sleep buffer: {}".format(sleep_buffer), log_path)
    elif family_name == 'llama':  # LLaMA is local-doesn't need sleep buffer
        sleep_buffer = None

    # if n_test_batch is not None:
        # raw_responses = []
    raw_responses_save_path = os.path.join(save_dir, 'raw_responses.pickle')
    if os.path.exists(raw_responses_save_path):
        raw_responses = read_file(raw_responses_save_path)
    else:
        raw_responses = []

    # Set up prompter
    model_prompter = Prompter(
        model_name=model_name,
        k=k,
        n_test=n_test,
        n_test_batch=n_test_batch,
        class_name_column=class_name_column,
        class_subset=class_subset,
        use_images=use_images,
        max_tokens_response=max_tokens_response,
        query_mode=query_mode,
        probability_mode=probability_mode,
        no_model=no_model,
        # Store outputs
        raw_responses=raw_responses,
        outputs_dictionary=outputs_dictionary,
        save_dir=save_dir,
        log_path=log_path,
        log_frequency=log_frequency
    )

    # Perform initialization: Authenticate API key or load model
    if family_name == 'gpt':
        model_prompter.gpt_authenticate(
            azure=azure,
            region=region
        )
    elif family_name == 'claude':
        model_prompter.claude_authenticate()
    elif family_name == 'llama' or family_name == 'mistral':
        model_prompter.get_model()
        # if probability_mode == 'DMPCI':
        #     test_sample_prompt = sample_prompts[0]
        #     response_stem = test_sample_prompt[-1]
        #     model_prompter.precompute_conditional(
        #         response_stem=response_stem,
        #         class_list=list(sorted(label_dictionary.values()))
        #     )

    for step_idx in range(len(test_prompts)):
        test_sample_prompt = test_prompts[step_idx]
        test_role_list = test_roles[step_idx]
        sample_idx = test_sample_idxss[step_idx]  # if n_test_batch is None, this is an int. Otherwise list[int]
        
        if n_test_batch is None:
            test_description = test_df[text_column].iloc[step_idx]
            true_test_label = test_df[class_name_column].iloc[step_idx]
            
            if (sample_idx, test_description) in model_prompter.outputs_dictionary:
                informal_log("Sample {} ({}/{}) already tested".format(
                    sample_idx, step_idx + 1, n_test), log_path)
                continue
            if family_name == 'gpt':
                # test_role_list = test_roles[step_idx]
                sample_omit_idxs = model_prompter.gpt_prompt_single_sample(
                    step_idx=step_idx,
                    sample_idx=sample_idx,
                    # Building message related
                    test_sample_prompt=test_sample_prompt,
                    test_role_list=test_role_list,
                    test_description=test_description,
                    high_image_res=high_image_res,
                    base64_encoding_cache=image_encoding_cache,
                    # Label related
                    true_test_label=true_test_label,
                    label_dictionary=label_dictionary,
                    # Subset related
                    class_subset=class_subset,
                    # OpenAI params
                    # no_model=no_model,
                    n_attempts=n_attempts,
                    temperature=temperature,
                    sleep_buffer=sleep_buffer)
            elif family_name == 'claude':
                sample_omit_idxs = model_prompter.claude_prompt_single_sample(
                    step_idx=step_idx,
                    sample_idx=sample_idx,
                    # Building message related
                    test_sample_prompt=test_sample_prompt,
                    test_role_list=test_role_list,
                    test_description=test_description,
                    # use_images=use_images,
                    base64_encoding_cache=image_encoding_cache,
                    # Label related
                    true_test_label=true_test_label,
                    label_dictionary=label_dictionary,
                    # Subset related
                    class_subset=class_subset,
                    # ANthropic params
                    n_attempts=n_attempts,
                    temperature=temperature,
                    sleep_buffer=sleep_buffer
                )
            elif family_name == 'llama' or family_name == 'mistral':
                # test_role_list = test_roles[step_idx]
                try:
                    sample_omit_idxs = model_prompter.llama_prompt_single_sample(
                        step_idx=step_idx,
                        sample_idx=sample_idx,
                        test_sample_prompt=test_sample_prompt,
                        test_role_list=test_role_list,
                        test_description=test_description,
                        image_encoding_cache=image_encoding_cache,
                        true_test_label=true_test_label,
                        label_dictionary=label_dictionary,
                        class_subset=class_subset,
                    )
                except Exception as e:
                    informal_log(e, log_path)
                    raise Exception(e)
            else:
                raise ValueError("batched prompting for model family {} not yet supported".format(family_name))
            
        else:  # batched
            # Check if the full batch is already tested
            if (step_idx + 1) * n_test_batch <= model_prompter.counter:
                informal_log("Batch {}/{} already tested".format(step_idx + 1, model_prompter.n_batches))
                continue
            sample_idxs = sample_idx # Re-naming

            # Obtain description and labels for this batch
            start_idx = step_idx * n_test_batch
            end_idx = (step_idx + 1) * n_test_batch
            test_descriptions = test_df[text_column].iloc[start_idx : end_idx]
            true_test_labels = test_df[class_name_column].iloc[start_idx : end_idx]
            
            # May need to cut the last batch short
            n_batch = min(n_test_batch, n_test - model_prompter.counter)
            sample_idxs = sample_idxs[:n_batch]
            test_descriptions = test_descriptions[:n_batch]
            true_test_labels = true_test_labels[:n_batch]
            assert (true_test_labels.index == test_descriptions.index).all()
            
            if family_name == 'gpt':
                sample_omit_idxs = model_prompter.gpt_prompt_batched_samples(
                    step_idx=step_idx,
                    sample_idxs=sample_idxs,
                    # Building message related
                    test_sample_prompt=test_sample_prompt,
                    test_role_list=test_role_list,
                    high_image_res=high_image_res,
                    base64_encoding_cache=image_encoding_cache,
                    test_descriptions=test_descriptions,
                    # Label related
                    true_test_labels=true_test_labels,
                    label_dictionary=label_dictionary,
                    # OpenAI params
                    n_attempts=n_attempts,
                    temperature=temperature,
                    sleep_buffer=sleep_buffer,
                    flag_filtered_content=flag_filtered_content)
            elif family_name == 'claude':
                sample_omit_idxs = model_prompter.claude_prompt_batched_samples(
                    step_idx=step_idx,
                    sample_idxs=sample_idxs,
                    # Building message related
                    test_sample_prompt=test_sample_prompt,
                    test_role_list=test_role_list,
                    high_image_res=high_image_res,
                    base64_encoding_cache=image_encoding_cache,
                    test_descriptions=test_descriptions,
                    # Label related
                    true_test_labels=true_test_labels,
                    label_dictionary=label_dictionary,
                    # Anthropic params
                    n_attempts=n_attempts,
                    temperature=temperature,
                    sleep_buffer=sleep_buffer,
                    flag_filtered_content=flag_filtered_content,
                    max_tokens=max_tokens_response
                )

            else:
                raise ValueError("Family {} not supported for batched prompting".format(family_name))
        # None means didn't even run the sample because already tested
        if sample_omit_idxs is None:
            continue
        # Update the omit_test_idxs if this sample couldn't be tested
        if len(sample_omit_idxs) > 0:
            omit_test_idxs.update(sample_omit_idxs)
            write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)
            continue

        # Periodically save outputs and blacklisted test idxs
        if step_idx % save_frequency == 0:
            write_file(model_prompter.outputs_dictionary, outputs_save_path, overwrite=True)
            write_file(model_prompter.raw_responses, raw_responses_save_path, overwrite=True)

        # Stopping condition
        if model_prompter.counter >= n_test:
            break

    # When finished, save again
    write_file(outputs_dictionary, outputs_save_path, overwrite=True)
    write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)
    write_file(raw_responses, raw_responses_save_path, overwrite=True)
    informal_log("Completed {} prompting for {} test samples. Saved outputs to {}".format(model_name, n_test, outputs_save_path), log_path)
    
    prompt_size_save_path = os.path.join(log_dir, 'prompt_sizes.json')
    # Update prompt size info if it already exists, otherwise create from scratch
    if os.path.exists(prompt_size_save_path):
        prompt_size_info = read_file(prompt_size_save_path)
        prompt_size_info['total'] += np.sum(model_prompter.prompt_sizes)
        prompt_size_info['n_prompts'] += len(model_prompter.prompt_sizes)
        prompt_size_info['average'] = prompt_size_info['total'] / prompt_size_info['n_prompts']
    else:
        prompt_size_info = {
            'average': float(np.mean(model_prompter.prompt_sizes)),
            'total': float(np.sum(model_prompter.prompt_sizes)),
            'n_prompts': len(model_prompter.prompt_sizes)
        }

    informal_log("Average prompt_size: {}".format(prompt_size_info['average']), log_path)
    informal_log("Number of requests: {}".format(prompt_size_info['n_prompts']), log_path)
    informal_log("Total number of tokens: {}".format(prompt_size_info['total']), log_path)
    # prompt_size_save_path = os.path.join(log_dir, 'prompt_sizes.json')
    write_file(prompt_size_info, prompt_size_save_path, overwrite=True)

    # If Claude, also log the total cost
    if model_prompter.costs is not None:
        informal_log("Claude experiment cost: ${:4f}".format(np.sum(model_prompter.costs)), log_path)
    
    return outputs_save_path
