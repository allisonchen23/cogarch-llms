# import argparse
from datetime import datetime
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
from utils import gpt_utils
from utils.data_utils import get_class_names

# Constants
FAKE_CLASS_LIST_PATH = os.path.join('data', 'fake_classes.txt')
'''
Train/val/test split functions
'''

def split_csvs(csv_path,
               split_percents,
               class_name_column,
               class_name_extraction_fn=None,
               seed=0):
    '''
    Split CSVs into train/val/test stratified by class
    '''

    # Special case to build up categories split from classes split
    if 'categories' in csv_path and 'various' in csv_path:
        # ensure_dir(dst_dir)
        src_dir = 'data/data_splits/various/combined/classes/50_10_40'
        if not os.path.exists(src_dir):
            raise ValueError("Run get_data_splits() on {} first".format(os.path.dirname(src_dir)))
        # class_mappings = {
        #     'animal face': 'animal',
        #     'animal body': 'animal',
        #     'human face': 'human',
        #     'human body': 'human',
        #     'artificial object': 'object',
        #     'natural object': 'object'
        # }
        filenames = ['train_split.csv', 'val_split.csv', 'test_split.csv']
        dfs = []
        for filename in filenames:
            src_path = os.path.join(src_dir, filename)
            if os.path.isdir(src_path):
                continue
            df = read_file(src_path)
            # df = df.replace({'class_name': class_mappings})
            dfs.append(df)
        return dfs  # train, val, test
    # Assert has valid values for train/val/splits
    assert len(split_percents) == 3
    assert np.sum(split_percents) == 1.0
    df = pd.read_csv(csv_path)
    class_names = get_class_names(
        df=df,
        column_name=class_name_column,
        extraction_fn=class_name_extraction_fn)

    unique_class_names = sorted(list(set(class_names)))
    df['class_name'] = class_names

    # Empty lists to hold the rows for dataframe
    train_dfs = []
    val_dfs = []
    test_dfs = []

    # Iterate through classes and extract same % of samples from each class
    for class_name in unique_class_names:
        class_df = df[df['class_name'] == class_name]
        # shuffle rows
        class_df = class_df.sample(frac=1, random_state=seed)

        # Calculate number of samples per split
        n_rows = len(class_df)
        n_train = math.floor(n_rows * split_percents[0])
        n_val = math.floor(n_rows * split_percents[1])
        n_test = n_rows - n_train - n_val

        # Add to each split's dataframe
        train_dfs.append(class_df[:n_train])
        val_dfs.append(class_df[n_train:n_train + n_val])
        test_dfs.append(class_df[n_train + n_val:])


    # Concatenate dfs
    train_df = pd.concat(train_dfs)
    val_df = pd.concat(val_dfs)
    test_df = pd.concat(test_dfs)

    train_df.insert(0, 'index', [i for i in range(len(train_df))])
    val_df.insert(0, 'index', [i for i in range(len(val_df))])
    test_df.insert(0, 'index', [i for i in range(len(test_df))])

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    if 'master_index' in df.columns:
        assert len(set(train_df['master_index']).intersection(set(val_df['master_index']))) == 0
        assert len(set(train_df['master_index']).intersection(set(test_df['master_index']))) == 0
        assert len(set(val_df['master_index']).intersection(set(test_df['master_index']))) == 0

    return train_df, val_df, test_df, unique_class_names

def get_data_split_dir(csv_path, dataset_id):
    '''
    Given path to original CSV, return path to directory where CSVs per split are found

    '''
    if 'data_splits' in csv_path:
        restore_dir = os.path.dirname(csv_path)
    elif 'data/' in csv_path: # if in 'data' directory, copy subdirectory
        relative_path = csv_path.split('data/', maxsplit=1)[1]
        restore_dir = os.path.join('data', 'data_splits', relative_path.split('.')[0])
    else:
        restore_dir = os.path.join('data', 'data_splits', dataset_id)
    return restore_dir

def get_data_split(csv_path,
                   split_percents,
                   class_name_column,
                   dataset_id=None,
                   class_name_extraction_fn=None,
                   seed=0,
                   overwrite=False):
    '''
    Return the stored data split if it exists, otherwise make and save the data

    Arg(s):
        csv_path : str
            path to full CSVs
    '''
    # if 'data_splits' in csv_path:
    #     restore_dir = os.path.dirname(csv_path)
    # elif 'data/' in csv_path: # if in 'data' directory, copy subdirectory
    #     relative_path = csv_path.split('data/', maxsplit=1)[1]
    #     restore_dir = os.path.join('data', 'data_splits', relative_path.split('.')[0])
    # else:
    #     restore_dir = os.path.join('data', 'data_splits', dataset_id)
    restore_dir = get_data_split_dir(
        csv_path=csv_path,
        dataset_id=dataset_id
    )
    ensure_dir(restore_dir)

    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    
    train_save_path = os.path.join(restore_dir, split_str, 'train_split.csv')
    val_save_path = os.path.join(restore_dir, split_str, 'val_split.csv')
    test_save_path = os.path.join(restore_dir, split_str, 'test_split.csv')
    classes_save_path = os.path.join(restore_dir, 'classes.txt')

    if not overwrite and os.path.exists(train_save_path) and \
        os.path.exists(val_save_path) and \
        os.path.exists(test_save_path) and \
        os.path.exists(classes_save_path):

        train_df = pd.read_csv(train_save_path)
        val_df = pd.read_csv(val_save_path)
        test_df = pd.read_csv(test_save_path)
        unique_class_names = read_file(classes_save_path)

        print("Restored CSVs for train/val/test from {}".format(os.path.dirname(train_save_path)))

    else:
        ensure_dir(os.path.join(restore_dir, split_str))

        train_df, val_df, test_df, unique_class_names = split_csvs(
            csv_path=csv_path,
            split_percents=split_percents,
            class_name_column=class_name_column,
            class_name_extraction_fn=class_name_extraction_fn,
            seed=seed)

        # Save CSVs
        write_file(train_df, train_save_path, overwrite=True)
        write_file(val_df, val_save_path, overwrite=True)
        write_file(test_df, test_save_path, overwrite=True)
        write_file(unique_class_names, classes_save_path, overwrite=True)
        print("Saved CSVs for train/val/test to {}".format(os.path.dirname(train_save_path)))

    # Write classes.txt file
    
    # if not os.path.exists(classes_save_path):
    #     class_names = sorted(train_df[class_name_column].unique().tolist())
    #     write_file(class_names, classes_save_path)
    return train_df, val_df, test_df, unique_class_names

'''
Helpers for k-shot sampling
'''
def get_k_samples(df,
                  k,
                  class_name=None,
                  seed=None):
    '''
    Given path to training CSV and a value of k, return descriptions and labels for sampled data.

    Arg(s):
        df : pd.DataFrame
        k : int
            Number of samples/class to learn from
        class_name : str or None
            if None, return k samples per class
    '''
    assert type(k) == int and k > 0

    if class_name is not None:
        df = df[df['class_name'] == class_name]
        samples = df.sample(n=k, random_state=seed)
        return samples

    samples = []
    unique_class_names = sorted(list(set(df['class_name'].to_list())))
    for class_name in unique_class_names:
        class_df = df[df['class_name'] == class_name]

        class_samples = class_df.sample(n=k, random_state=seed)
        samples.append(class_samples)
    samples = pd.concat(samples)

    return samples

'''
Functions for converting train and test DataFrames into GPT prompts
'''
# def _make_single_class_train_prompt(k_samples_df,
#                                     text_column='description'):
#     '''
#     Given training samples for a specific class, craft a prompt for GPT

#     Arg(s):
#         k_samples_df : pd.DataFrame
#             k samples for training in single class

#     Returns:
#         str : prompt for training
#     '''
#     class_names = k_samples_df['class_name']
#     assert len(set(class_names)) == 1
#     class_name = np.unique(class_names)[0]

#     prompt = "Here are a few text descriptions of images of the {} class. ".format(class_name)
#     prompt += "Given a new text description, you will estimate the probability it is part of the {} class rounded to 3 decimal places.\n\n".format(class_name)

#     for idx,(_, sample) in enumerate(k_samples_df.iterrows()):
#         prompt += "Description {}: {}\n\n".format(idx+1, sample[text_column])

#     return prompt

# def _make_single_class_prompt(train_samples_df,
#                               test_samples_df,
#                               text_column='description'):
#     '''
#     Given the training and testing samples, return a 2D array of prompts
#     The outer dimension corresponds to each test sample
#     The inner dimension corresponds with each classes k-shot training prompts

#     Arg(s):
#         train_samples_df : pd.DataFrame
#         test_samples_df : pd.DataFrame

#     Returns:
#         list[list[str]]
#     '''

#     train_prompts = []
#     unique_class_names = sorted(list(set(train_samples_df['class_name'])))

#     for class_name in unique_class_names:
#         train_prompt = _make_single_class_train_prompt(
#             train_samples_df[train_samples_df['class_name'] == class_name],
#             text_column=text_column)
#         train_prompts.append(train_prompt)
#     test_prompts = []
#     for _, test_sample in test_samples_df.iterrows():

#         test_description = test_sample['description']
#         cur_test_prompts = [train_prompt + "Here is a new description: {}\nProbability: ".format(test_description) for train_prompt in train_prompts]

#         test_prompts.append(cur_test_prompts)

#     return test_prompts

def _make_multi_class_train_prompt(train_samples_df, 
                                   label_dictionary,
                                   response_type,
                                   text_column='description'):
    '''
    Given a DataFrame of k training samples for each class, craft a training prompt for LLM

    Arg(s):
        train_samples_df : pd.DataFrame
            training samples for each class
        unique_class_names : list[str]
            Sorted list of unique classes
        response_type : str
            Either 'prediction' or 'probability array' depending on type of GPT response requested.
        mask_class_mode : list[str]
            If empty, use stored class labels

    Returns:
        prompt : str
            Training prompt utilizing all the samples for in-context prompting
    '''
    n_classes = len(label_dictionary)
    k = len(train_samples_df) / n_classes
    # Assert same number of samples per class
    for class_name in label_dictionary.keys():
        n_rows = len(train_samples_df[train_samples_df['class_name'] == class_name])
        if n_rows != k:
            raise AssertionError("Class {} has {} rows. Expected {}".format(class_name, n_rows, k))

    strings = []
    roles = []
    # Build instructions
    
    instructions = 'You will be shown text descriptions and correct class labels corresponding to images in one of the following {} classes: {}. '.format(
        n_classes, list(label_dictionary.values()) + ['None'])
    
    if response_type == 'prediction':
        instructions += 'When presented with a new image description, predict the most probable class label. '
        instructions += "If you are unsure, output the word'None'."
    elif response_type == 'probability_array':
        raise ValueError("Response type {} no longer supported".format(response_type))
        # instructions += 'When presented with a new image description, return a probability array with the likelihood that the new description belongs to each class.'
    # Append instructions
    strings.append(instructions)
    roles.append('system')

    # Add examples
    for original_class_name, masked_class_name in label_dictionary.items():
        class_rows = train_samples_df[train_samples_df['class_name'] == original_class_name]
        for _, row in class_rows.iterrows():
            description = 'Description: {}'.format(row[text_column])
            strings.append(description)
            roles.append('user')
            # Add the class label
            strings.append(masked_class_name)
            roles.append('assistant')

    return strings, roles

def _make_multi_class_prompt(train_samples_df,
                             test_samples_df,
                            #  unique_class_names,
                             label_dictionary,
                             response_type='prediction',
                             text_column='description'):
                            #  mask_class_mode=False):
    '''
    Given training and test samples, return list of strings for prompts for each test sample

    Arg(s):
        train_samples_df : pd.DataFrame
            DataFrame with all the samples used for training
        test_samples_df : pd.DataFrame
            DataFrame with test samples to evaluate LLM on
        unique_class_names : list[str]
            Sorted list of unique classes
        response_type : str
            choose from 'prediction' or 'probability_array'
        mask_class_mode : list[str]
            If empty, use stored class labels

    Returns:
        test_prompts, test_roless : list[list[str]], list[list[str]]
            Outer lists correspond with each test sample, inner lists correspond with prompts for each test sample
    '''
    train_strings, train_roles = _make_multi_class_train_prompt(
        train_samples_df, 
        # unique_class_names=unique_class_names,
        label_dictionary=label_dictionary,
        response_type=response_type,
        text_column=text_column)
        # mask_class_mode=mask_class_mode)
    
    test_role = 'user'

    test_prompts = []
    test_roless = []
    for test_idx, test_sample in test_samples_df.iterrows():
        test_prompt = train_strings + ['Description: {}'.format(test_sample[text_column])]
        test_roles = train_roles + [test_role]
        test_prompts.append(test_prompt)
        test_roless.append(test_roles)

    return test_prompts, test_roless

def make_gpt_prompts(train_samples_df,
                     test_samples_df,
                    #  unique_class_names,
                     label_dictionary,
                     prompt_mode,
                     response_type='prediction',
                     text_column='description'):
    '''
    Given all the train and test samples, return array of prompts or single prompt for each test sample.

    If prompt_mode == 'single_class', return array of prompts for each test sample, each corresponding with training samples for a single class
    If prompt_mode == 'multi_class', return 1 prompt for each test sample, training samples are across all classes

    Arg(s):
        train_samples_df : pd.DataFrame
        test_samples_df : pd.DataFrame
        unique_class_names : list[str]
            Sorted list of unique classes
        prompt_mode : str
        response_type : str
            Denotes if asking GPT for predicted class or a probability array. Only applicable for multi_class prompt_mode

    Returns:
        list :
            same length as test_samples_df
    '''
    assert prompt_mode in ['single_class', 'multi_class']

    if prompt_mode == 'single_class':
        # prompts = _make_single_class_prompt(train_samples_df, test_samples_df)
        # return prompts
        raise ValueError('single_class prompts no longer supported')
    elif prompt_mode == 'multi_class':
        test_prompts, test_roles = _make_multi_class_prompt(
            train_samples_df,
            test_samples_df,
            label_dictionary=label_dictionary,
            response_type=response_type,
            text_column=text_column)
        return test_prompts, test_roles
    else:
        raise ValueError("Prompt mode {} not yet supported".format(prompt_mode))

def _get_labels(unique_class_names,
                mask_class_mode,
                mask_class_seed=0):
    '''
    Given unique class names and masking strategy, return a list of labels corresponding to each label in unique_class_names

    Arg(s):

    Returns:
        list[str] of same length as unique_class_names
    '''
    if len(mask_class_mode) == 0:
        return unique_class_names

    n_classes = len(unique_class_names)
    if len(mask_class_mode) == 1:
        if mask_class_mode[0] == 'numeric':
            return [str(i) for i in range(n_classes)]
        elif mask_class_mode[0] == 'alpha_lower':
            return list(string.ascii_lowercase)[:n_classes]
        elif mask_class_mode[0] == 'alpha_upper':
            return list(string.ascii_uppercase)[:n_classes]
        elif mask_class_mode[0] == 'fake':
            class_list = read_file(FAKE_CLASS_LIST_PATH)
            rng = np.random.RandomState(mask_class_seed)
            return rng.choice(class_list, size=n_classes, replace=False)

        else:
            raise ValueError("Unsupported masking mode '{}'".format(mask_class_mode[0]))
    else:
        assert len(mask_class_mode) == n_classes, "Received invalid number of custom labels {}. Expected {} labels".format(mask_class_mode, n_classes)
        assert len(set(mask_class_mode)) == len(mask_class_mode), "Received duplicates in new classes: {}".format(mask_class_mode)
        return mask_class_mode
        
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
        
        
def k_shot_gpt_prompting(csv_path,
                         split_percents,
                         class_name_column,
                         class_name_extraction_fn,
                         text_column,
                         k,
                         random_sample_k_mode,
                         azure,
                         dataset_id,
                         gpt_prompt_mode,
                         gpt_response_type,
                         mask_class_mode,
                         mask_class_seed,
                         shuffle_tags_mode,
                         shuffle_train_mode,
                         shuffle_test_mode,
                         # GPT parameters
                         gpt_model,
                         sleep_buffer,
                         temperature,
                         log_frequency,
                         save_frequency,
                         n_test=None,
                         seed=0,
                         n_attempts=3,
                         experiment_id='',
                         overwrite=False,
                         debug=False,
                         no_gpt=False):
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
        mask_class_mode : list[str]
            If empty, use stored class labels
        shuffle_train : bool
            whether to shuffle training prompts or not
        shuffle_test_mode : str or None
            how to shuffle test data ['random', 'seed', None]
        gpt_prompt_mode : str
            Choose from 'single_class' or 'multi_class' referring to how many classes consist appear in train part of prompt
        # description_mode : str
        #     'combined' or 'separate'. Whether the descriptions are single captions or combined for a single stimulus
        gpt_response_type : str
            Type of response to get if multi_class gpt_prompt_mode. Choose from 'prediction' and 'probability_array'
        gpt_model : str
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

    # Create a save directory
    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    # Obtain data splits
    train_df, val_df, test_df, unique_class_names = get_data_split(
        csv_path=csv_path,
        dataset_id=dataset_id,
        split_percents=split_percents,
        class_name_column=class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        seed=seed,
        overwrite=False)

    # Get list of bad test idxs
    data_split_dir = get_data_split_dir(
        csv_path=csv_path,
        dataset_id=dataset_id
    )
    omit_test_idxs_path = os.path.join(data_split_dir, 'omit_test_idxs.txt')
    if os.path.exists(omit_test_idxs_path):
        omit_test_idxs = read_file(omit_test_idxs_path)
        # Convert values from str -> int and make into a set
        omit_test_idxs = set([int(i) for i in omit_test_idxs]) 
    else:
        omit_test_idxs = set()

    # Make dictionary of unique classes to index
    class_idx_dict = list_to_dict(unique_class_names)
    n_classes = len(unique_class_names)
    

    # Make save directory
    if len(mask_class_mode) == 0:
        mask_str = 'mask_none'
    elif len(mask_class_mode) == 1:
        mask_str = 'mask_{}'.format(mask_class_mode[0])
        if mask_class_mode[0] == 'fake':
            mask_str += '_{}'.format(mask_class_seed)
    else:
        # mask_str = '_'.join(mask_class_mode)
        # mask_str = 'mask_{}'.format(mask_str)
        mask_str = 'mask_custom'
    save_dir = os.path.join(
        'saved',
        '{}_shot'.format(k),
        'use_system',
        experiment_id,  # user defined additional strings
        dataset_id,  # e.g. various, fruit,
        '{}_column'.format(text_column),
        '{}_classes'.format(n_classes),
        mask_str,  # mask_none, mask_numeric, mask_upper, mask_lower, mask_custom
        gpt_model, # gpt-35-allison, gpt-35-instruct-allison, gpt-4
        gpt_prompt_mode,  # single_class, multi_class
        # description_mode,  # 'combined', 'separate'
        gpt_response_type,  # prediction, probability_array
        split_str,  # train_val_test
        )  
    if debug:
        save_dir = os.path.join('debug', save_dir)
    
    # Check if post-processing has already been done
    if os.path.exists(os.path.join(save_dir, 'cmat.png')):
        raise ValueError("Looks like directory {} has already been post-processed. If you wish to overwrite results, remove file 'cmat.png'. Otherwise provide new save directory.".format(
            save_dir
        ))
    # Create save directory and log file
    ensure_dir(save_dir)
    log_dir = os.path.join(save_dir, 'logs')
    ensure_dir(log_dir)
    if debug:
        log_path = os.path.join(log_dir, '{}_debug.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    else:
        log_path = os.path.join(log_dir, '{}.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    informal_log("Created save directory at {}".format(save_dir), log_path)

    # Save unique classes in save_dir
    unique_classes_save_path = os.path.join(save_dir, 'classes.txt')
    write_file(unique_class_names, unique_classes_save_path, overwrite=True)
    
    # Obtain k-samples per class from training
    if random_sample_k_mode == 'seed':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            seed=seed,
            class_name=None)
    elif random_sample_k_mode == 'random':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            seed=None,
            class_name=None)
    else:
        raise ValueError("Unsupported value '{}' for random_sample_k_mode. Expected 'seed' or 'random'".forma(
            random_sample_k_mode
        ))


    # Make dictionary for original class names -> masked class names
    masked_labels = _get_labels(
        unique_class_names=unique_class_names,
        mask_class_mode=mask_class_mode,
        mask_class_seed=mask_class_seed)
    label_dictionary = {}
    reverse_label_dictionary = {}
    for class_name, masked_label in zip(unique_class_names, masked_labels):
        label_dictionary[class_name] = masked_label
        reverse_label_dictionary[masked_label] = class_name

    # Save dictionary from masked_label -> original class name
    label_dictionary_save_path = os.path.join(save_dir, 'label_dictionary.json')
    write_file(reverse_label_dictionary, label_dictionary_save_path)

    # Shuffle tags
    if shuffle_tags_mode == 'random':
        k_shot_train_df = shuffle_tags_fn(
            df=k_shot_train_df,
            text_column=text_column,
            seed=None)
        test_df = shuffle_tags_fn(
            df=test_df,
            text_column=text_column,
            seed=None)
    elif shuffle_tags_mode == 'seed':
        k_shot_train_df = shuffle_tags_fn(
            df=k_shot_train_df,
            text_column=text_column,
            seed=seed)
        test_df = shuffle_tags_fn(
            df=test_df,
            text_column=text_column,
            seed=seed)
    
    # Shuffle order of training samples
    if shuffle_train_mode == 'seed':  # shuffle order of training samples
        k_shot_train_df = k_shot_train_df.sample(n=len(k_shot_train_df), replace=False, random_state=seed)
    elif shuffle_train_mode == 'random':
        k_shot_train_df = k_shot_train_df.sample(n=len(k_shot_train_df), replace=False, random_state=None)

    # Save train_df, test_df, and k_shot_train_df
    csv_save_dir = os.path.join(save_dir, 'csvs')
    ensure_dir(csv_save_dir)
    write_file(train_df, os.path.join(csv_save_dir, 'train_split.csv'))
    write_file(test_df, os.path.join(csv_save_dir, 'test_split.csv'))
    write_file(k_shot_train_df, os.path.join(csv_save_dir, '{}_shot_train_df.csv'.format(k)))

    # Make GPT prompts for testing data
    # TODO: verify we want to load if it exists
    test_prompts_save_path = os.path.join(save_dir, 'test_prompts.pickle')
    if os.path.exists(test_prompts_save_path) and not overwrite:
        prompts = read_pickle(test_prompts_save_path)
        test_prompts = prompts['prompts']
        test_roles = prompts['roles']
        informal_log("Loaded test prompts from {}".format(test_prompts_save_path), log_path)
    else:
        test_prompts, test_roles = make_gpt_prompts(
            train_samples_df=k_shot_train_df,
            test_samples_df=test_df,
            label_dictionary=label_dictionary,
            prompt_mode=gpt_prompt_mode,
            response_type=gpt_response_type,
            text_column=text_column)
        assert len(test_prompts) == len(test_roles)
        prompts = {
            'prompts': test_prompts,
            'roles': test_roles
        }
        write_file(prompts, test_prompts_save_path, overwrite=True)
        informal_log("Created and saved test prompts to {}".format(test_prompts_save_path), log_path)

    # Load dictionary to keep track of outputs
    outputs_save_path = os.path.join(save_dir, 'gpt_outputs.pickle')
    if os.path.exists(outputs_save_path):
        outputs_dictionary = read_pickle(outputs_save_path)
        # with open(outputs_save_path, 'rb') as f:
            # outputs_dictionary = pickle.load(f)
        n_tested = len(outputs_dictionary)
        informal_log("Loaded {} saved outputs from {}".format(n_tested, outputs_save_path), log_path)
        
        if n_tested >= n_test:
            print("Already have {} outputs, only requested to test {} samples. Aborting".format(n_tested, n_test))
            return outputs_save_path
    else:
        outputs_dictionary = {}
        n_tested = 0

    # Update n_test to be requested - number we already have
    # n_test -= n_tested

    if n_test is None or n_test > len(test_prompts):
        n_test = len(test_prompts)

    test_idxs = test_df['index'].to_list()

    if shuffle_test_mode == 'seed':
        rng = np.random.RandomState(seed)
        rng.shuffle(test_idxs)
    elif shuffle_test_mode == 'random':  
        np.random.shuffle(test_idxs)

    # Authenticate API key
    gpt_utils.authenticate(azure=azure)

    counter = n_tested  # keep track of number of samples tested
    for trial_idx, sample_idx in enumerate(test_idxs):  # stopping condition at bottom of loop
        # Index prompt, test description, and label
        test_sample_prompt = test_prompts[sample_idx]
        test_role_list = test_roles[sample_idx]
        # test_description = test_df['description'].iloc[sample_idx]
        test_description = test_df[text_column].iloc[sample_idx]
        test_label = label_dictionary[test_df['class_name'].iloc[sample_idx]]
        # if mask_class_mode:
        #     test_label = str(class_idx_dict[test_label])

        # Skip if we already have the output saved or it is blacklisted
        if (sample_idx, test_description) in outputs_dictionary:
            informal_log("Sample {} already tested".format(sample_idx), log_path)
            continue
        elif sample_idx in omit_test_idxs:
            informal_log("Sample {} omitted".format(sample_idx))
            continue
        # Update counter
        counter += 1
        # Log
        if trial_idx % log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({}): {}'.format(counter, n_test, sample_idx, test_label, test_description), log_path)
        
        if gpt_prompt_mode == 'single_class':
            raise ValueError("{} gpt prompt mode no longer supported".format(gpt_prompt_mode))
            # sample_probability_array = []
            # for prompt in tqdm(test_sample_prompt):
            #     message = gpt_utils.build_messages(
            #         strings=[prompt],
            #         gpt_model=gpt_model)
            #     if debug:
            #         probability = 0.0
            #     else:
            #         # If unsucessful request (probably rate limit), wait and try again
            #         try:
            #             response = gpt_utils.submit_request_multi_tries(
            #                 n_attempts=n_attempts,
            #                 sleep_buffer=sleep_buffer,
            #                 azure=azure,
            #                 messages=message,
            #                 model=gpt_model,
            #                 temperature=temperature,
            #                 log_path=log_path
            #             )
            #         except Exception as e:
            #             informal_log("{} See log for details".format(e), log_path)
            #             return

            #         time.sleep(sleep_buffer)
            #         probability = gpt_utils.get_response_strings(
            #             response,
            #             gpt_model=gpt_model)[0]
            #         try:
            #             probability = float(probability)
            #         except:
            #             pass
            #         sample_probability_array.append(probability)
            # if len(sample_probability_array) == n_classes:
            #     outputs_dictionary[(sample_idx, test_description)] = {
            #         'idx': sample_idx,
            #         'label': test_label,
            #         'logits': sample_probability_array
            #     }
            # else:
            #     informal_log("Sample {} has incomplete probability array ({} elements).".format(sample_idx, len(sample_probability_array)), log_path)
        elif gpt_prompt_mode == 'multi_class':
            # Each test_sample_prompt is a string
            assert type(test_sample_prompt) == list
            message = gpt_utils.build_messages(
                    strings=test_sample_prompt,
                    roles=test_role_list,
                    gpt_model=gpt_model)
            # message = gpt_utils.build_messages(strings=[test_sample_prompt])

            if no_gpt:
                prediction = 'N/A'
            else:
                try:
                    response = gpt_utils.submit_request_multi_tries(
                        n_attempts=n_attempts,
                        sleep_buffer=sleep_buffer,
                        messages=message,
                        model=gpt_model,
                        temperature=temperature,
                        log_path=log_path
                    )
                except Exception as e:
                    # Prompt filtering error
                    if 'filter' in str(e) and 'modify' in str(e):
                        print("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                            sample_idx, test_sample_prompt)
                        )
                        counter -=1 # decrement counter 
                        omit_test_idxs.add(sample_idx)  # add to blacklisted test idxs
                        continue
                    # Reaching here means a different type of error
                    informal_log('{} See log for details.'.format(e), log_path)
                    return

                time.sleep(sleep_buffer)
                prediction = gpt_utils.get_response_strings(
                    response,
                    gpt_model=gpt_model)[0]

            if not no_gpt:
                if gpt_response_type == 'prediction':
                    outputs_dictionary[(sample_idx, test_description)] = {
                        'idx': sample_idx,
                        'label': test_label,
                        'prediction': prediction
                    }
                elif gpt_response_type == 'probability_array':
                    # outputs_dictionary[test_description] = {
                    #     'idx': sample_idx,
                    #     'label': test_label,
                    #     'logits': prediction
                    # }
                    raise ValueError("gpt_response_type {} no longer supported".format(gpt_response_type))
        else:
            raise ValueError("Prompt mode {} not supported.".format(gpt_prompt_mode))

        # Periodically save outputs and blacklisted test idxs
        if trial_idx % save_frequency == 0:
            write_file(outputs_dictionary, outputs_save_path, overwrite=True)
            write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)

        # Stopping condition
        if counter >= n_test:
            break
    # When finished, save again
    write_file(outputs_dictionary, outputs_save_path, overwrite=True)
    write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)
    informal_log("Completed GPT prompting for {} test samples. Saved outputs to {}".format(n_test, outputs_save_path))

    return outputs_save_path
