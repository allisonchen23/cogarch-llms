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
from utils import gpt_utils
from utils.data_utils import filter_n_tags, get_data_split_dir, get_data_split, get_image_path, mask_label_in_description

# Constants
FAKE_CLASS_GPT_PATH = os.path.join('data', 'fake_words_gpt.txt')
FAKE_CLASS_CUSTOM_PATH = os.path.join('data', 'fake_words_custom.txt')
TOKEN_LIMITS = {
    'gpt-4': 20000,
    'gpt-4-32k': 60000,
    # 'gpt-35-allison': 49000,
    'gpt-35-turbo': 49000,
    # 'gpt-35-16k-allison': 240000,
    'gpt-4-vision-preview': 10000,
    'gpt-4-1106-preview': 80000
}


'''
Helpers for k-shot sampling
'''

def seed_string(seed):
    return 'random' if type(seed) == int and seed < 0 else seed

def get_k_samples(df,
                  k,
                  class_name_column,
                  class_subset=None,
                  seed=None):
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
        class_samples = class_df.sample(n=k, random_state=seed)
        samples.append(class_samples)
    samples = pd.concat(samples)
    return samples
    # df = df[df[class_name_column] == class_name]
    # samples = df.sample(n=k, random_state=seed)
    # return samples

    # else:
        
    #     # unique_class_names = sorted(list(set(df[class_name_column].to_list())))
    #     for class_name in unique_class_names:
    #         class_df = df[df[class_name_column] == class_name]

    #         class_samples = class_df.sample(n=k, random_state=seed)
    #         samples.append(class_samples)
    #     samples = pd.concat(samples)

    #     return samples



'''
Functions for converting train and test DataFrames into GPT prompts
'''

def make_instructions(gpt_4v,
                      k,
                      class_list,
                      train_samples_df,
                      class_name_column,
                      label_dictionary,
                      n_test_batch,
                      response_type,
                      do_mask_label_in_description,
                      prompt_none):
    n_classes = len(class_list)

    if k == 0:
        if gpt_4v:
            instructions = 'You will be shown images from one of the following {} categories: {}. '.format(
                n_classes, class_list)
            if n_test_batch is not None:
                instructions += "When given new images, respond with the most probable class label for each image exactly as it appeared in the list above. Each image will be numbered and your response should be formatted by the image's number, followed by a colon and space, then your response. Answer in order of the images provided and separate responses by a new line. "
            else:
                instructions += "When given an image, respond with the most probable category label exactly as it appeared in the list above. "
        else:
            instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
                n_classes, class_list)
            if n_test_batch is not None:
                instructions += "When given new descriptions, respond with the most probable class label for each description exactly as it appeared in the list above. Each description will be numbered and your response should be formatted by the description's number, followed by a colon and space, then your response. Answer in order of the descriptions provided and separate responses by a new line. "
            else:
                instructions += "When given a description, respond with the most probable category label exactly as it appeared in the list above. "
        
        instructions += "If you are unsure, output the word 'None'."
        
        strings = [instructions]
        roles = ['system']
    
    elif k > 0:
        # Assert same number of samples per class
        for class_name in label_dictionary.keys():
            n_rows = len(train_samples_df[train_samples_df[class_name_column] == class_name])
            if n_rows != k:
                raise AssertionError("Class {} has {} rows. Expected {}".format(class_name, n_rows, k))

        strings = []
        roles = []
        # Build instructions
        if gpt_4v:
            instructions = 'You will be shown images and their correct class labels in one of the following {} categories: {}. '.format(
                n_classes, class_list) 
            # if do_mask_label_in_description:
            #     instructions += "Instances of the true class name in the description will be replaced with the word '[OMIT]'. "
            if n_test_batch is None:
                if response_type == 'prediction':
                    instructions += 'When presented with a new image, predict the most probable category label exactly as it appeared in the list above. '
                elif response_type == 'probability_array':
                    raise ValueError("Response type {} no longer supported".format(response_type))
            else:
                instructions += "Images will be numbered and separated by new lines. When given a set of new images, respond with the most probable class label for each image, numbering the responses and separating them by a new line. Write the appropriate class label exactly how it appears in the list above. "
        else:
            instructions = 'You will be shown text descriptions and correct class labels corresponding to images in one of the following {} categories: {}. '.format(
                n_classes, class_list) 
            if do_mask_label_in_description:
                instructions += "Instances of the true class name in the description will be replaced with the word '[OMIT]'. "
            if n_test_batch is None:
                if response_type == 'prediction':
                    instructions += 'When presented with a new image description, predict the most probable category label exactly as it appeared in the list above. '
                elif response_type == 'probability_array':
                    raise ValueError("Response type {} no longer supported".format(response_type))
            else:
                instructions += "Descriptions will be numbered and separated by new lines. When given a set of new descriptions, respond with the most probable class label for each description, numbering the responses and separating them by a new line. Write the appropriate class label exactly how it appears in the list above. "
            
        if prompt_none:
            instructions += "If you are unsure, output the word 'None' in place of the category name."
        # Append instructions
        strings.append(instructions)
        roles.append('system')

    return strings, roles
    
def _make_multi_class_train_prompt(train_samples_df, 
                                   label_dictionary,
                                   gpt_4v,
                                   response_type,
                                   class_name_column,
                                   n_test_batch=None,
                                   prompt_none=True,
                                   text_column='description',
                                   shuffle_class_list_seed=None,
                                   do_mask_label_in_description=False):
    '''
    Given a DataFrame of k training samples for each class, craft a training prompt for LLM

    Arg(s):
        train_samples_df : pd.DataFrame
            training samples for each class
        label_dictionary : dict[str : str]
            mapping between true and masked label
        response_type : str
            'prediction' or 'probability_array' (latter not supported)
        class_name_column : str
            name of column containing class names
        n_test_batch : int or None
            batch size of testing samples
        prompt_none : bool
            whether to tell GPT to output 'None' if not sure
        text_column : str
            name of column to find text/tags
        shuffle_class_list_seed : None or int
            seed for shuffling order of classes presented. None means no shuffle, alpha order
        do_mask_label_in_description : bool
            whether or not to mask occurrences of the label in the description

    Returns:
        (strings, roles) : (list[str], list[str])
            List of each texts and roles making up the training prompt
    '''
    n_classes = len(label_dictionary)
    n_train_samples = len(train_samples_df)
    k = n_train_samples / n_classes

    # Shuffle list of classes if desired
    class_list = list(label_dictionary.values())
    if type(shuffle_class_list_seed) == int:
        if shuffle_class_list_seed < 0:
            rng = np.random.RandomState(None)
        else:
            rng = np.random.RandomState(shuffle_class_list_seed)
        rng.shuffle(class_list)

    strings, roles = make_instructions(
        gpt_4v=gpt_4v,
        k=k,
        class_list=class_list,
        train_samples_df=train_samples_df,
        class_name_column=class_name_column,
        label_dictionary=label_dictionary,
        n_test_batch=n_test_batch,
        response_type=response_type,
        do_mask_label_in_description=do_mask_label_in_description,
        prompt_none=prompt_none
    )

    if k > 0:
        # Add training samples (in order that they are in train_samples_df). If shuffling desired, done outside this function
        if n_test_batch is None:
            '''
            Add each sample and label in training as separate texts
            '''
            if gpt_4v:
                for _, row in train_samples_df.iterrows():
                    filename = row['filename']
                    class_name = row[class_name_column]
                    description = [
                        'Image: ',
                        filename
                    ]
                    strings.append(description)
                    roles.append('user')

                    strings.append(label_dictionary[class_name])
                    roles.append('assistant')
            else:
                for _, row in train_samples_df.iterrows():
                    description = 'Description: {}'.format(row[text_column])
                    class_name = row[class_name_column]
                    strings.append(description)
                    roles.append('user')
                    # Add the (masked) class label
                    strings.append(label_dictionary[class_name])
                    roles.append('assistant')
        else:
            '''
            Put all descriptions in one string and all labels in one string
            '''
            if gpt_4v:
                train_descriptions = [] # list[str]
                train_labels_string = ''
                for sample_count, (_, row) in enumerate(train_samples_df.iterrows()):
                    filename = row['filename']
                    description = [
                        '{}: '.format(sample_count + 1),
                        filename
                    ]
                    # description = '{}: {}'.format(sample_count + 1, row[text_column])
                    class_name = '{}: {}'.format(
                        sample_count + 1,
                        row[class_name_column])

                    # train_descriptions_string += description
                    train_descriptions += description
                    train_labels_string += class_name 
                    # If not the last sample, separate entries by new lines
                    if sample_count < n_train_samples - 1:
                        # train_descriptions_string += '\n'
                        train_labels_string += '\n'
                strings += [train_descriptions, train_labels_string]
                roles += ['user', 'assistant']
            else:
                train_descriptions_string = ''
                train_labels_string = ''
                # sample_count = 1
                for sample_count, (row_idx, row) in enumerate(train_samples_df.iterrows()):
                    description = '{}: {}'.format(sample_count + 1, row[text_column])
                    class_name = '{}: {}'.format(
                        sample_count + 1,
                        row[class_name_column])

                    train_descriptions_string += description
                    train_labels_string += class_name 
                    # If not the last sample, separate entries by new lines
                    if sample_count < n_train_samples - 1:
                        train_descriptions_string += '\n'
                        train_labels_string += '\n'
                strings += [train_descriptions_string, train_labels_string]
                roles += ['user', 'assistant']
        
    return strings, roles
    
def _make_multi_class_test_prompts(train_strings, 
                                   train_roles,
                                   train_samples_df,
                                   test_samples_df,
                                   text_column,
                                   gpt_4v,
                                   n_test,
                                   n_test_batch,
                                   ):
    test_role = 'user'

    test_prompts = []
    test_roless = []
    test_sample_idxss = []
    if n_test_batch is None:
        for _, test_sample in test_samples_df.iterrows():

            if gpt_4v:
                filename = test_sample['filename']
                test_prompt = train_strings + [[
                    'Image: ', filename
                ]]
                # test_roles = train_roles + [test_role]

                # test_prompts.append(test_prompt)
                # test_roless.append(test_roles)
            else:
            # for _, test_sample in test_samples_df.iterrows():
                test_prompt = train_strings + ['Description: {}'.format(test_sample[text_column])]
            
            test_roles = train_roles + [test_role]
            # Append to list of prompts per test sample
            test_prompts.append(test_prompt)
            test_roless.append(test_roles)
            test_sample_idxss.append(test_sample['index'])
    else:
        # Calculate number of batches
        n_training = len(train_samples_df)
        # n_test = len(test_samples_df)
        n_batches = n_test // n_test_batch
        if n_test % n_test_batch != 0:
            n_batches += 1

        for batch_idx in range(n_batches):
            start_idx = batch_idx * n_test_batch
            end_idx = start_idx + n_test_batch
            batch_rows = test_samples_df.iloc[start_idx:end_idx]
            # Get descriptions, prepend the testing number to the front in same format as training

            if gpt_4v:
                test_filenames = batch_rows['filename'].to_list()
                test_string = []
                for i, filename in enumerate(test_filenames):
                    test_string.append('{}: '.format(n_training + i + 1))
                    # test_string.append('{}: '.format(i + 1))
                    test_string.append(filename)
                # batch_prompt = train_strings + [test_strings]
                # test_strings = ['{}: '.format(n_training + i + 1),]
            else:
                test_strings = batch_rows[text_column].to_list()
                test_strings = ['{}: {}'.format(n_training + i + 1, string) for i, string in enumerate(test_strings)]
                # test_strings = ['{}: {}'.format(i + 1, string) for i, string in enumerate(test_strings)]

                # Concatenate using new lines
                test_string = '\n'.join(test_strings)
            
            batch_prompt = train_strings + [test_string]
            test_prompts.append(batch_prompt)

            # Get roles
            batch_roles = train_roles + [test_role]
            test_roless.append(batch_roles)

            # Get sample idxs
            batch_sample_idxs = batch_rows['index'].to_list()
            test_sample_idxss.append(batch_sample_idxs)
    return test_prompts, test_roless, test_sample_idxss

# def _make_multi_class_train_prompt(train_samples_df, 
#                                    label_dictionary,
#                                    gpt_4v,
#                                    response_type,
#                                    class_name_column,
#                                    n_test_batch=None,
#                                    prompt_none=True,
#                                    text_column='description',
#                                    shuffle_class_list_seed=None,
#                                    do_mask_label_in_description=False):
#     '''
#     Given a DataFrame of k training samples for each class, craft a training prompt for LLM

#     Arg(s):
#         train_samples_df : pd.DataFrame
#             training samples for each class
#         label_dictionary : dict[str : str]
#             mapping between true and masked label
#         response_type : str
#             'prediction' or 'probability_array' (latter not supported)
#         class_name_column : str
#             name of column containing class names
#         n_test_batch : int or None
#             batch size of testing samples
#         prompt_none : bool
#             whether to tell GPT to output 'None' if not sure
#         text_column : str
#             name of column to find text/tags
#         shuffle_class_list_seed : None or int
#             seed for shuffling order of classes presented. None means no shuffle, alpha order
#         do_mask_label_in_description : bool
#             whether or not to mask occurrences of the label in the description

#     Returns:
#         (strings, roles) : (list[str], list[str])
#             List of each texts and roles making up the training prompt
#     '''
#     n_classes = len(label_dictionary)
#     n_train_samples = len(train_samples_df)
#     k = n_train_samples / n_classes

#     # Shuffle list of classes if desired
#     class_list = list(label_dictionary.values())
#     if type(shuffle_class_list_seed) == int:
#         if shuffle_class_list_seed < 0:
#             rng = np.random.RandomState(None)
#         else:
#             rng = np.random.RandomState(shuffle_class_list_seed)
#         rng.shuffle(class_list)

#     if k == 0:
#         if gpt_4v:
#             instructions = 'You will be shown images from one of the following {} categories: {}. '.format(
#                 n_classes, class_list)
#             instructions += "When given an image, respond with the most probable category label exactly as it appeared in the list above. "
#         else:
#             instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
#                 n_classes, class_list)
#             instructions += "When given a description, respond with the most probable category label exactly as it appeared in the list above. "
        
#         instructions += "If you are unsure, output the word 'None'."
        
#         strings = [instructions]
#         roles = ['system']
    
#     elif k > 0:
#         # Assert same number of samples per class
#         for class_name in label_dictionary.keys():
#             n_rows = len(train_samples_df[train_samples_df[class_name_column] == class_name])
#             if n_rows != k:
#                 raise AssertionError("Class {} has {} rows. Expected {}".format(class_name, n_rows, k))

#         strings = []
#         roles = []
#         # Build instructions
#         if gpt_4v:
#             instructions = 'You will be shown images and their correct class labels in one of the following {} categories: {}. '.format(
#                 n_classes, class_list) 
#             # if do_mask_label_in_description:
#             #     instructions += "Instances of the true class name in the description will be replaced with the word '[OMIT]'. "
#             if n_test_batch is None:
#                 if response_type == 'prediction':
#                     instructions += 'When presented with a new image, predict the most probable category label exactly as it appeared in the list above. '
#                 elif response_type == 'probability_array':
#                     raise ValueError("Response type {} no longer supported".format(response_type))
#             else:
#                 instructions += "Images will be numbered and separated by new lines. When given a set of new images, respond with the most probable class label for each image, numbering the responses and separating them by a new line. Write the appropriate class label exactly how it appears in the list above. "
#         else:
#             instructions = 'You will be shown text descriptions and correct class labels corresponding to images in one of the following {} categories: {}. '.format(
#                 n_classes, class_list) 
#             if do_mask_label_in_description:
#                 instructions += "Instances of the true class name in the description will be replaced with the word '[OMIT]'. "
#             if n_test_batch is None:
#                 if response_type == 'prediction':
#                     instructions += 'When presented with a new image description, predict the most probable category label exactly as it appeared in the list above. '
#                 elif response_type == 'probability_array':
#                     raise ValueError("Response type {} no longer supported".format(response_type))
#             else:
#                 instructions += "Descriptions will be numbered and separated by new lines. When given a set of new descriptions, respond with the most probable class label for each description, numbering the responses and separating them by a new line. Write the appropriate class label exactly how it appears in the list above. "
            
#         if prompt_none:
#             instructions += "If you are unsure, output the word 'None' in place of the category name."
#         # Append instructions
#         strings.append(instructions)
#         roles.append('system')

#         # Add training samples (in order that they are in train_samples_df). If shuffling desired, done outside this function
#         if n_test_batch is None:
#             '''
#             Add each sample and label in training as separate texts
#             '''
#             # if gpt_4v:
#             # else:

#             for _, row in train_samples_df.iterrows():
#                 description = 'Description: {}'.format(row[text_column])
#                 class_name = row[class_name_column]
#                 strings.append(description)
#                 roles.append('user')
#                 # Add the (masked) class label
#                 strings.append(label_dictionary[class_name])
#                 roles.append('assistant')
#         else:
#             '''
#             Put all descriptions in one string and all labels in one string
#             '''
#             train_descriptions_string = ''
#             train_labels_string = ''
#             # sample_count = 1
#             for sample_count, (row_idx, row) in enumerate(train_samples_df.iterrows()):
#                 description = '{}: {}'.format(sample_count + 1, row[text_column])
#                 class_name = '{}: {}'.format(
#                     sample_count + 1,
#                     row[class_name_column])

#                 train_descriptions_string += description
#                 train_labels_string += class_name 
#                 # If not the last sample, separate entries by new lines
#                 if sample_count < n_train_samples - 1:
#                     train_descriptions_string += '\n'
#                     train_labels_string += '\n'
#             strings += [train_descriptions_string, train_labels_string]
#             roles += ['user', 'assistant']
        
#     return strings, roles

def _make_multi_class_prompt(train_samples_df,
                             test_samples_df,
                             gpt_4v,
                             label_dictionary,
                             class_name_column,
                             n_test,
                             n_test_batch=None,
                             response_type='prediction',
                             text_column='description',
                             prompt_none=True,
                             shuffle_class_list_seed=None,
                             do_mask_label_in_description=False):
    '''
    Given training and test samples, return list of strings for prompts for each test sample

    Arg(s):
        train_samples_df : pd.DataFrame
            DataFrame with all the samples used for training
        test_samples_df : pd.DataFrame
            DataFrame with test samples to evaluate LLM on
        gpt_4v : bool
            Whether or not we use GPT-4V with images
        class_name_column : str
            name of column with class names
        response_type : str
            choose from 'prediction' or 'probability_array'
        fake_label_mode : list[str]
            If empty, use stored class labels

    Returns:
        test_prompts, test_roless : list[list[str]], list[list[str]]
            Outer lists correspond with each test sample, inner lists correspond with prompts for each test sample
    '''
    train_strings, train_roles = _make_multi_class_train_prompt(
        train_samples_df, 
        label_dictionary=label_dictionary,
        gpt_4v=gpt_4v,
        response_type=response_type,
        class_name_column=class_name_column,
        n_test_batch=n_test_batch,
        text_column=text_column,
        prompt_none=prompt_none,
        shuffle_class_list_seed=shuffle_class_list_seed,
        do_mask_label_in_description=do_mask_label_in_description)
    
    test_prompts, test_roless, test_sample_idxss = _make_multi_class_test_prompts(
        train_strings=train_strings, 
        train_roles=train_roles,
        train_samples_df=train_samples_df,
        test_samples_df=test_samples_df,
        text_column=text_column,
        gpt_4v=gpt_4v,
        n_test=n_test,
        n_test_batch=n_test_batch)
    # test_role = 'user'

    # test_prompts = []
    # test_roless = []
    # test_sample_idxss = []
    # if n_test_batch is None:
    #     for test_idx, test_sample in test_samples_df.iterrows():
    #         test_prompt = train_strings + ['Description: {}'.format(test_sample[text_column])]
    #         test_roles = train_roles + [test_role]
    #         test_prompts.append(test_prompt)
    #         test_roless.append(test_roles)
    #         test_sample_idxss.append(test_sample['index'])
    # else:
    #     # Calculate number of batches
    #     n_training = len(train_samples_df)
    #     # n_test = len(test_samples_df)
    #     n_batches = n_test // n_test_batch
    #     if n_test % n_test_batch != 0:
    #         n_batches += 1

    #     for batch_idx in range(n_batches):
    #         start_idx = batch_idx * n_test_batch
    #         end_idx = start_idx + n_test_batch
    #         batch_rows = test_samples_df.iloc[start_idx:end_idx]
    #         # Get descriptions, prepend the testing number to the front in same format as training
    #         test_strings = batch_rows[text_column].to_list()
    #         test_strings = ['{}: {}'.format(n_training + i + 1, string) for i, string in enumerate(test_strings)]
    #         # Concatenate using new lines
    #         test_string = '\n'.join(test_strings)
    #         batch_prompt = train_strings + [test_string]
    #         test_prompts.append(batch_prompt)

    #         # Get roles
    #         batch_roles = train_roles + [test_role]
    #         test_roless.append(batch_roles)

    #         # Get sample idxs
    #         batch_sample_idxs = batch_rows['index'].to_list()
    #         test_sample_idxss.append(batch_sample_idxs)

    return test_prompts, test_roless, test_sample_idxss

def make_gpt_prompts(train_samples_df,
                     test_samples_df,
                     label_dictionary,
                     gpt_4v,
                     prompt_mode,
                     class_name_column,
                     n_test,
                     n_test_batch,
                     response_type='prediction',
                     text_column='description',
                     shuffle_class_list_seed=None,
                     prompt_none=True):
    '''
    Given all the train and test samples, return array of prompts or single prompt for each test sample.

    If prompt_mode == 'single_class', return array of prompts for each test sample, each corresponding with training samples for a single class
    If prompt_mode == 'multi_class', return 1 prompt for each test sample, training samples are across all classes

    Arg(s):
        train_samples_df : pd.DataFrame
        test_samples_df : pd.DataFrame
        class_name_column : str
            name of column with class names
        prompt_mode : str
        response_type : str
            Denotes if asking GPT for predicted class or a probability array. Only applicable for multi_class prompt_mode

    Returns:
        test_prompts : list[list[str]] or list[list[list[str]]] if gpt_4v is True
        test_roles : list[list[str]]
        test_sample_idxss : list[int]
        list :
            same length as test_samples_df
    '''
    assert prompt_mode in ['single_class', 'multi_class']

    if prompt_mode == 'single_class':
        # prompts = _make_single_class_prompt(train_samples_df, test_samples_df)
        # return prompts
        raise ValueError('single_class prompts no longer supported')
    elif prompt_mode == 'multi_class':
        test_prompts, test_roles, test_sample_idxss = _make_multi_class_prompt(
            train_samples_df,
            test_samples_df,
            gpt_4v=gpt_4v,
            label_dictionary=label_dictionary,
            class_name_column=class_name_column,
            n_test=n_test,
            n_test_batch=n_test_batch,
            response_type=response_type,
            text_column=text_column,
            shuffle_class_list_seed=shuffle_class_list_seed,
            prompt_none=prompt_none)
        return test_prompts, test_roles, test_sample_idxss
    else:
        raise ValueError("Prompt mode {} not yet supported".format(prompt_mode))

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
    for message in sample_messages:
        n_tokens = gpt_utils.count_messages_token(
            message=message,
            model='gpt-35-turbo-' if 'gpt-35' in model else model,
            high_image_res=high_image_res
        )
        n_tokens_per_prompt.append(n_tokens)
    mean_tokens_per_prompt = np.max(n_tokens_per_prompt) * 1.75 # multiply by 1.75 for buffer

    sleep_buffer = max(0.1, mean_tokens_per_prompt / max_tokens_per_min) # Minimum sleep buffer of 0.1 seconds
    return sleep_buffer

def run_single_sample(test_sample_prompt,
                      message,
                      test_role_list,
                      test_description,
                      sample_idx,
                      test_df,
                      step_idx,
                      counter,
                      n_test,
                    #   # GPT-4V,
                    #   gpt_4v,
                    #   high_image_res,
                    #   base64_encoding_cache,
                      # Label related
                      class_name_column,
                      label_dictionary,
                      class_subset,
                      gpt_prompt_mode,
                      gpt_response_type,
                      # OpenAI parameters
                      no_gpt,
                      gpt_model,
                      n_attempts,
                      openai_client,
                      temperature,
                      max_tokens_response,
                      sleep_buffer,
                      # Logging
                      save_dir,
                      log_path,
                      log_frequency):
    '''
    
    Returns
        dict, list[int] or None
            dict : with 1 entry for this sample's output
            list[int] : with 1 entry for this sample's sample_idx if it should be omitted
    '''
    # Make sure test_description is not empty
    if test_description == '':
        raise ValueError("Encountered empty description, this should've been taken care of in class_hierarchy.ipynb")
        # omit_test_idxs.add(sample_idx)
    # Skip if we already have the output saved or it is blacklisted (only check for non-batching case)
    # if (sample_idx, test_description) in outputs_dictionary:
    #     informal_log("Sample {} already tested".format(sample_idx), log_path)
    #     return None, None
        # continue
    # elif sample_idx in omit_test_idxs:
    #     informal_log("Sample {} omitted".format(sample_idx))
    #     continue

    # Get labels (true and masked)
    true_test_label = test_df[class_name_column].iloc[step_idx]
    try:
        masked_test_label = label_dictionary[true_test_label]
    except:
        masked_test_label = None
    

    # Update counter
    # counter += 1
    
    # Log
    # if trial_idx % log_frequency == 0:
    if step_idx % log_frequency == 0:
        informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(counter + 1, n_test, sample_idx, true_test_label, masked_test_label, test_description), log_path)
    
    # Check if current test samples if part of class_subset; continue if not
    if class_subset is not None and masked_test_label is None:
        informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), log_path)
        # Stopping condition
        # if counter >= n_test:
        #     break
        # continue
    else: # Valid test example
        if gpt_prompt_mode == 'single_class':
            raise ValueError("{} gpt prompt mode no longer supported".format(gpt_prompt_mode))
        elif gpt_prompt_mode == 'multi_class':
            # Each test_sample_prompt is a string
            # assert type(test_sample_prompt) == list
            # if gpt_4v:
            #     message = gpt_utils.build_messages_4v(
            #         contents=test_sample_prompt,
            #         roles=test_role_list,
            #         encoding_cache=base64_encoding_cache
            #     )
            # else:
            #     message = gpt_utils.build_messages(
            #             strings=test_sample_prompt,
            #             roles=test_role_list,
            #             gpt_model=gpt_model)
            # # Save sample_prompt's corresponding message to disk
            # if step_idx == 0:
            #     sample_message_save_path = os.path.join(save_dir, 'sample_test_payload.json')
            #     write_file(message, sample_message_save_path)
            if no_gpt:
                prediction = 'N/A'
            else:
                try:
                    response = gpt_utils.submit_request_multi_tries(
                        n_attempts=n_attempts,
                        # sleep_buffer=sleep_buffer,
                        messages=message,
                        client=openai_client,
                        model=gpt_model,
                        temperature=temperature,
                        max_tokens=max_tokens_response,
                        retry_timeout=30,
                        log_path=log_path
                    )
                except Exception as e:
                    # Prompt filtering error
                    if 'filter' in str(e) and 'modify' in str(e):
                        print("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                            sample_idx, test_sample_prompt)
                        )
                        # counter -=1 # decrement counter 
                        # omit_test_idxs.add(sample_idx)  # add to blacklisted test idxs
                        outputs_dictionary = None
                        omit_idxs = [sample_idx]
                    # Reaching here means a different type of error
                    informal_log('{} See log for details.'.format(e), log_path)
                    return e

                time.sleep(sleep_buffer)
                prediction = gpt_utils.get_response_strings(
                    response,
                    gpt_model=gpt_model)[0]

            if gpt_response_type == 'prediction':
                outputs_dictionary = {}
                outputs_dictionary[(sample_idx, test_description)] = {
                    'idx': sample_idx,
                    'label': masked_test_label,
                    'prediction': prediction
                }
                omit_idxs = None
            elif gpt_response_type == 'probability_array':
                raise ValueError("gpt_response_type {} no longer supported".format(gpt_response_type))
        else:
            raise ValueError("Prompt mode {} not supported.".format(gpt_prompt_mode))
    return outputs_dictionary, omit_idxs

def extract_batched_predictions(response_string,
                                # gpt_model,
                                prompt):
    '''

    Arg(s):
        response : openai.ChatCompletion
        gpt_model : str
        prompt : list[str]

    Returns:
        list[str]
    '''
    # Extract just the test descriptions and convert to list
    if type(prompt[-1]) == str:
        descriptions = prompt[-1].split('\n')

    # In the case of using images, not text
    elif type(prompt[-1]) == list:
        nums = prompt[-1][::2]
        filenames = prompt[-1][1::2]
        descriptions = [num + filename for num, filename in zip(nums, filenames)]



    # predictions = gpt_utils.get_response_strings(
    #     response=response,
    #     gpt_model=gpt_model)[0]
    # Make sure all are lowercase
    response_string.lower()
    # Split by new lines
    responses = response_string.split('\n')

    # Remove the numbering in front and turn any spaces -> _
    predictions_dictionary = {}
    for idx, response in enumerate(responses):
        try:
            num, prediction = response.split(': ')
        except: # Bad formatting from GPT
            # Check if the number of predictions corresponds with the number of descriptions.
            # If so, manually correct the numbering, otherwise, not much we can do
            if len(responses) == len(descriptions):
                corresponding_description = descriptions[idx]
                num = corresponding_description.split(': ')[0]
            else:
                continue
            # raise ValueError('Prediction of incorrect format: {}'.format(prediction))
        prediction = prediction.replace(' ', '_')
        predictions_dictionary[num] = prediction

    
    # Match predictions to the corresponding prompts
    processed_predictions = []
    for description in descriptions:
        description = description.split(': ')
        num = description[0]
        if num in predictions_dictionary:
            processed_predictions.append(predictions_dictionary[num])
        else:
            processed_predictions.append(response_string)  # Append the whole darn response?
            # processed_predictions.append('None')
    return processed_predictions

def run_batched_samples(test_sample_prompt,
                        message,
                        test_role_list,
                        test_descriptions,
                        sample_idxs,  # A list of integers corresponding to sample idxs of the saved test_split.csv file
                        n_test_batch,
                        test_df,  # Shuffled
                        step_idx,
                        counter,
                        n_test,
                        # GPT-4V,
                        # gpt_4v,
                        # high_image_res,
                        # base64_encoding_cache,
                        # Label related
                        class_name_column,
                        label_dictionary,
                        class_subset,
                        gpt_prompt_mode,
                        gpt_response_type,
                        # OpenAI parameters
                        no_gpt,
                        gpt_model,
                        n_attempts,
                        openai_client,
                        temperature,
                        sleep_buffer,
                        max_tokens_response,
                        flag_filtered_content,
                        # Logging
                        save_dir,
                        log_path,
                        log_frequency):
    # Get true test labels for batch and check indices are same as descriptions
    start_idx = step_idx * n_test_batch
    end_idx = start_idx + len(sample_idxs)
    true_test_labels = test_df[class_name_column].iloc[start_idx:end_idx]
    assert len(true_test_labels) == len(test_descriptions)
    assert (true_test_labels.index == test_descriptions.index).all()
    
    true_test_labels = true_test_labels.to_list()
    masked_test_labels = []
    for true_label in true_test_labels:
        try:
            masked_test_labels.append(label_dictionary[true_label])
        except:
            masked_test_labels.append(None)
    
    # Calculate number of batches
    n_batches = n_test // n_test_batch
    if n_test % n_test_batch != 0:
        n_batches += 1
    # Log the sample indices
    if step_idx % log_frequency == 0:
        informal_log("Step {}/{}: Testing sample idxs {}".format(
            step_idx + 1,
            n_batches,
            sample_idxs
        ), log_path)
        # for i in range(n_test_batch):
        for sample_idx, true_label, masked_label, description in zip(
            sample_idxs, true_test_labels, masked_test_labels, test_descriptions
        ):
            informal_log("Index {} ({} ({})) {}".format(
                sample_idx,
                true_label,
                masked_label,
                description
            ), log_path)

        # This print statement is here for easier looking at the batching outputs
        informal_log("Recap Step {}/{}: Testing sample idxs {}".format(
            step_idx + 1,
            n_batches,
            sample_idxs
        ), log_path)

    if gpt_prompt_mode == 'multi_class':
        if no_gpt:
            predictions = ['N/A' for _ in range(len(sample_idxs))]
            response_string = None
        else:
            assert type(test_sample_prompt) == list

            # Convert prompt and roles lists -> message payload
            # if gpt_4v:
            #     message = gpt_utils.build_message_4v(
            #         contents=test_sample_prompt,
            #         roles=test_role_list,
            #         encoding_cache=base64_encoding_cache
            #     )
            # else:
            #     message = gpt_utils.build_messages(
            #         strings=test_sample_prompt,
            #         roles=test_role_list,
            #         gpt_model=gpt_model)
            
            # if step_idx == 0:
            #     sample_message_save_path = os.path.join(save_dir, 'sample_test_payload.json')
            #     write_file(message, sample_message_save_path)
            
            try:
                response = gpt_utils.submit_request_multi_tries(
                    n_attempts=n_attempts,
                        messages=message,
                        client=openai_client,
                        model=gpt_model,
                        temperature=temperature,
                        max_tokens=max_tokens_response,
                        retry_timeout=30,
                        log_path=log_path
                    )
            except Exception as e:
                # Prompt filtering error
                if 'filter' in str(e) and 'modify' in str(e):
                    informal_log("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                        sample_idx, test_sample_prompt), log_path
                    )
                    # counter -=1 # decrement counter 
                    # If flag filtered content, don't let it cause an exception
                    if flag_filtered_content:
                        outputs_dictionary = {}
                        for sample_idx, description, masked_label in zip(sample_idxs, test_descriptions, masked_test_labels):
                            outputs_dictionary[(sample_idx, description)] = {
                                'idx': sample_idx,
                                'label': masked_label,
                                'prediction': 'content_filtered'
                            }
                        omit_idxs = None
                        return outputs_dictionary, omit_idxs, str(e)

                    # omit_test_idxs.add(sample_idx)  # add to blacklisted test idxs
                    outputs_dictionary = None
                    omit_idxs = None # TODO: Not sure how to handle this yet
                # Reaching here means a different type of error
                informal_log('{} See log for details.'.format(e), log_path)
                return e
            time.sleep(sleep_buffer)

            response_string = gpt_utils.get_response_strings(
                response=response,
                gpt_model=gpt_model)[0]
            
            predictions = extract_batched_predictions(
                response_string=response_string,
                # gpt_model=gpt_model,
                prompt=test_sample_prompt)
            # assert len(predictions) == len(sample_idxs)

        if gpt_response_type == 'prediction':
            # Create outputs dictionary
            outputs_dictionary = {}
            # If last batch has less samples than n_test_batch, this will only select first n_batch samples as listed in sample_idxs
            for sample_idx, description, masked_label, prediction in zip(sample_idxs, test_descriptions, masked_test_labels, predictions):
                outputs_dictionary[(sample_idx, description)] = {
                    'idx': sample_idx,
                    'label': masked_label,
                    'prediction': prediction
                }
            omit_idxs = None
        else: 
            raise ValueError("gpt_response_type {} not supported".format(gpt_response_type))
        
    else:
        raise ValueError("{} gpt prompt mode not supported".format(gpt_prompt_mode))
    
    return outputs_dictionary, omit_idxs, response_string

def k_shot_gpt_prompting(csv_path,
                         split_percents,
                         use_val,
                         class_name_column,
                         class_name_extraction_fn,
                         class_subset,
                         text_column,
                         k,
                         n_test_batch,
                         # minimum tag filtering
                         min_n_tags,
                         subset_n_tags,
                         subset_n_tags_seed,
                         # Random sampling training samples
                         random_sample_k_mode,
                         random_sample_k_seed,
                         dataset_id,
                         gpt_prompt_mode,
                         gpt_response_type,
                         prompt_none,
                         # Fake labels and masking strings
                         do_mask_label_in_description,
                         mask_string,
                         fake_label_mode,
                         fake_label_seed,
                         # Seeds for shuffling (None means no shuffle)
                         shuffle_class_list_seed,
                         shuffle_tags_seed,
                         shuffle_train_seed,
                        #  shuffle_test_mode,
                         shuffle_test_seed,
                         # GPT parameters
                         azure,
                         region,
                         gpt_model,
                         sleep_buffer,
                         temperature,
                         log_frequency,
                         save_frequency,
                         n_test=None,
                         seed=0,
                         n_attempts=3,
                         flag_filtered_content=True,
                         # GPT-4V parameters
                         gpt_4v=False,
                         high_image_res=False,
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
        mask_label_in_description : bool
            if True, mask all instances of the label in each description for k-shot training and testing
        fake_label_mode : list[str]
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
    func_params = locals().copy()

    # split_str = ''
    # for percent in split_percents:
    #     split_str +='{}_'.format(int(percent * 100))
    # split_str = split_str[:-1]

    # Obtain data splits
    train_df, val_df, test_df, unique_class_names = get_data_split(
        csv_path=csv_path,
        dataset_id=dataset_id,
        split_percents=split_percents,
        class_name_column=class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        seed=seed,
        overwrite=False)
    
    # Validation set
    if use_val:
        test_df = val_df

    n_classes = len(unique_class_names)

    # Assert class_subset in unique_class_names
    if class_subset is not None:
        set_class_subset = set(class_subset)
        assert set_class_subset.intersection(set(unique_class_names)) == set_class_subset
    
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

    # Create separate omit_test_idx paths if filtering tags
    # if min_n_tags is not None and min_n_tags > 0:
    #     omit_test_idxs_path = os.path.join(data_split_dir, 'omit_test_idxs_min_n_tags_{}.txt'.format(min_n_tags))
    #     omit_train_idxs_path = os.path.join(data_split_dir, 'omit_train_idxs_min_n_tags_{}.txt'.format(min_n_tags))
        
    # Drop elements from train_df that should be omitted
    # train_df = train_df[~train_df['index'].isin(list(omit_train_idxs))]
    train_df = train_df.drop(omit_train_idxs, axis=0)    


    # Make save directory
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

    # if no_gpt:
    #     experiment_id = os.path.join(experiment_id, 'no_gpt')
    
    if gpt_4v:
        model_str = 'gpt-4v_{}_res'.format('high' if high_image_res else 'low')
    else:
        model_str = gpt_model

    save_dir = os.path.join(
        'saved' if not use_val else 'saved_val',
        '{}'.format('no_gpt' if no_gpt else ''),
        '{}_shot'.format(k),
        # 'use_system',
        experiment_id,  # user defined additional strings
        dataset_id,  # name of CSV file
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
        'sample_k_{}'.format('{}_{}'.format(random_sample_k_mode, random_sample_k_seed) if random_sample_k_mode == 'seed' else random_sample_k_mode),
        'shuffle_train_seed_{}'.format(seed_string(shuffle_train_seed)),
        'shuffle_class_list_{}'.format(seed_string(shuffle_class_list_seed)),
        'shuffle_tags_{}'.format(seed_string(shuffle_tags_seed)),
        'shuffle_test_seed_{}'.format(seed_string(shuffle_test_seed)),
        # gpt_prompt_mode,  # single_class, multi_class
        # description_mode,  # 'combined', 'separate'
        # gpt_response_type,  # prediction, probability_array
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
            # Get rows where description is now empty and add indices to omit_train_idxs
            # This should be taken care of in class_hierarchy.ipynb
            # empty_text_idxs = train_df[train_df[text_column] == '']['index'].to_list()
            # if len(empty_text_idxs) > 0:
            #     omit_train_idxs.update(empty_text_idxs)
            #     # Drop rows that are in omit_train_idxs
            #     train_df = train_df[~train_df['index'].isin(list(omit_train_idxs))]
            #     # Write omit_train_idxs
            #     write_file(list(omit_train_idxs), omit_train_idxs_path, overwrite=True)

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
            seed=random_sample_k_seed,
            class_subset=class_subset)
    elif random_sample_k_mode == 'random':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            class_name_column=class_name_column,
            seed=None,
            class_subset=class_subset)
    else:
        raise ValueError("Unsupported value '{}' for random_sample_k_mode. Expected 'seed' or 'random'".forma(
            random_sample_k_mode
        ))

    # Shuffle tags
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

    '''
    Load GPT-4V Encoding Caches
    '''
    if gpt_4v:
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
        base64_encoding_cache = train_encoding_cache | test_encoding_cache
    else:
        base64_encoding_cache = None
    # If GPT-4V, get encodings for k_shot_train_df and test_df images
    # if gpt_4v:
    #     # Obtain encodings for train images
    #     train_file_names = k_shot_train_df['filename'].to_list()
    #     len_train_cache = len(train_encoding_cache)
    #     train_encodings, train_image_paths, train_encoding_cache = encode_images(
    #         file_names=train_file_names,
    #         cache=train_encoding_cache
    #     )

    #     assert len(train_encodings) == len(k_shot_train_df)
    #     k_shot_train_df['image_path'] = train_image_paths

    #     # Obtain encodings for test images
    #     test_file_names = test_df['filename'].to_list()
    #     len_test_cache = len(test_encoding_cache)
    #     test_encodings, test_image_paths, test_encoding_cache = encode_images(
    #         file_names=test_file_names,
    #         cache=test_encoding_cache
    #     )
    #     assert len(test_encodings) == len(test_df)
    #     test_df['image_path'] = test_image_paths

    #     # Update caches on disk if cache was updated
    #     if len(train_encoding_cache) > len_train_cache:
    #         write_file(train_encoding_cache, train_encoding_cache_path, overwrite=True)
    #     if len(test_encoding_cache) > len_test_cache: # This will be test or val cache
    #         write_file(test_encoding_cache, test_encoding_cache_path, overwrite=True)


    # Save train_df, test_df, and k_shot_train_df
    csv_save_dir = os.path.join(save_dir, 'csvs')
    ensure_dir(csv_save_dir)
    write_file(train_df, os.path.join(csv_save_dir, 'train_split.csv'))
    if use_val:
        write_file(test_df, os.path.join(csv_save_dir, 'val_split.csv'))
    else:
        write_file(test_df, os.path.join(csv_save_dir, 'test_split.csv'))
    write_file(k_shot_train_df, os.path.join(csv_save_dir, '{}_shot_train_df.csv'.format(k)))

    test_idxs = test_df['index'].to_list()
    # test_idxs = test_sample_idxs
    # Create a dictionary mapping the test set idx -> location in test prompts
    # This must go before shuffling the indices
    # idx_location_dict = dict(zip(test_idxs, [i for i in range(len(test_idxs))]))

    # Shuffle test samples
    if type(shuffle_test_seed) == int:
        if shuffle_test_seed >= 0:
            rng = np.random.RandomState(shuffle_test_seed)
        else:
            rng = np.random.RandomState(None)
        rng.shuffle(test_idxs)
    # if shuffle_test_mode == 'seed':
    #     rng = np.random.RandomState(shuffle_test_seed)
    #     rng.shuffle(test_idxs)
    #     # rng = np.random.RandomState(seed)
    #     # test_df = test_df.sample(n=len(test_df), replace=False, random_state=rng)
    # elif shuffle_test_mode == 'random':  
    #     np.random.shuffle(test_idxs)
    test_df = test_df.loc[test_idxs]
        # test_df = test_df.sample(n=len(test_df), replace=False)

    # Drop omit_test_idxs from test_idxs. Only doing this after shuffling in order to maintain the test sample selection
    test_idxs = list(filter(lambda x: x not in omit_test_idxs, test_idxs))
    test_df = test_df.drop(omit_test_idxs, axis=0)


    # Make GPT prompts for testing data
    # TODO: verify we want to load if it exists
    test_prompts_save_path = os.path.join(save_dir, 'test_prompts.pickle')
    # if os.path.exists(test_prompts_save_path) and not overwrite:
    #     prompts = read_file(test_prompts_save_path)
    #     test_prompts = prompts['prompts']
    #     test_roles = prompts['roles']
    #     test_sample_idxss = prompts['sample_idxs']
    #     informal_log("Loaded test prompts from {}".format(test_prompts_save_path), log_path)
    # else:
    test_prompts, test_roles, test_sample_idxss = make_gpt_prompts(
        train_samples_df=k_shot_train_df,
        test_samples_df=test_df,
        gpt_4v=gpt_4v,
        label_dictionary=label_dictionary,
        class_name_column=class_name_column,
        n_test=n_test,
        n_test_batch=n_test_batch,
        prompt_mode=gpt_prompt_mode,
        response_type=gpt_response_type,
        text_column=text_column,
        shuffle_class_list_seed=shuffle_class_list_seed,
        prompt_none=prompt_none)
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
    
    # Get max number of tokens for response
    if gpt_model == 'gpt-4-vision-preview':
        if n_test_batch is None:
            max_tokens_response = 10
        else:
            max_tokens_response = 10 * n_test_batch
    else:
        max_tokens_response = None

    # Load dictionary to keep track of outputs
    outputs_save_path = os.path.join(save_dir, 'gpt_outputs.pickle')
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

    if n_test is None:
        n_test = len(test_prompts)
    
    if debug and n_test > 10:
        n_test = 10

    # If sleep_buffer is None, calculate it automatically based on limits and token lengths of first 5 prompts
    if sleep_buffer is None or sleep_buffer < 0:
        sample_prompts = test_prompts[:10] # [test_prompts[i] for i in test_idxs[:10]]
        sample_roles = test_roles[:10]  # [test_roles[i] for i in test_idxs[:10]]

        # Convert first 10 prompts -> messages
        if gpt_4v:
            sample_messages = [gpt_utils.build_messages_4v(
                contents=test_sample_prompt,
                roles=test_role_list,
                high_image_res=high_image_res,
                encoding_cache=base64_encoding_cache
            ) for test_sample_prompt, test_role_list in zip(sample_prompts, sample_roles)]
        else:
            sample_messages = [gpt_utils.build_messages(
                strings=test_sample_prompt,
                roles=test_role_list,
                gpt_model=gpt_model)
                for test_sample_prompt, test_role_list in zip(sample_prompts, sample_roles)]
        
        sleep_buffer = calculate_sleep_buffer(
            sample_messages=sample_messages,
            model=gpt_model,
            max_tokens_per_min=TOKEN_LIMITS[gpt_model],
            high_image_res=high_image_res
        )
        informal_log("Calculated sleep buffer: {}".format(sleep_buffer), log_path)

    # Authenticate API key
    openai_client = gpt_utils.authenticate(
        azure=azure,
        region=region)

    counter = n_tested  # keep track of number of samples tested
    prompt_sizes = []
    # for trial_idx, sample_idx in enumerate(test_idxs):  # stopping condition at bottom of loop
    if n_test_batch is not None:
        raw_responses = []
        raw_responses_save_path = os.path.join(save_dir, 'raw_responses.pickle')

    for step_idx in range(len(test_prompts)):
        # Index prompt, test description, and label
        # test_prompts_idx = idx_location_dict[sample_idx]
        # test_prompts_idx = sample_idx
        test_sample_prompt = test_prompts[step_idx]
        test_role_list = test_roles[step_idx]

        sample_idx = test_sample_idxss[step_idx]  # if n_test_batch is None, this is an int. Otherwise list[int]

        # Convert prompt to message
        assert type(test_sample_prompt) == list
        if gpt_4v:
            message = gpt_utils.build_messages_4v(
                contents=test_sample_prompt,
                roles=test_role_list,
                high_image_res=high_image_res,
                encoding_cache=base64_encoding_cache
            )
        else:
            message = gpt_utils.build_messages(
                strings=test_sample_prompt,
                roles=test_role_list,
                gpt_model=gpt_model)
        
        if step_idx == 0:
            sample_message_save_path = os.path.join(save_dir, 'sample_test_payload.json')
            write_file(message, sample_message_save_path)

        # Calculate prompt size
        # prompt_size = gpt_utils.count_prompts_tokens(
        #     contents=test_sample_prompt,
        #     model='gpt-35-turbo-' if 'gpt-35' in gpt_model else gpt_model
        # )
        prompt_size = gpt_utils.count_messages_token(
            message=message,
            model=gpt_model,
            high_image_res=high_image_res
        )
        prompt_sizes.append(prompt_size)

        if n_test_batch is None:
            test_description = test_df[text_column].iloc[step_idx]
            if (sample_idx, test_description) in outputs_dictionary:
                informal_log("Sample {} ({}/{}) already tested".format(
                    sample_idx, counter + 1, n_test), log_path)
                # counter += 1 already counted for by using n_tested
                continue
            
            sample_output_dictionary, sample_omit_idxs = run_single_sample(
                test_sample_prompt=test_sample_prompt,
                message=message,
                test_role_list=test_role_list,
                test_description=test_description,
                sample_idx=sample_idx,
                test_df=test_df,
                step_idx=step_idx,
                counter=counter,
                n_test=n_test,
                # GPT-4V,
                # gpt_4v=gpt_4v,
                # high_image_res=high_image_res,
                # base64_encoding_cache=base64_encoding_cache,
                # Label related
                class_name_column=class_name_column,
                label_dictionary=label_dictionary,
                class_subset=class_subset,
                gpt_prompt_mode=gpt_prompt_mode,
                gpt_response_type=gpt_response_type,
                # OpenAI Parameters
                no_gpt=no_gpt,
                gpt_model=gpt_model,
                n_attempts=n_attempts,
                openai_client=openai_client,
                temperature=temperature,
                sleep_buffer=sleep_buffer,
                max_tokens_response=max_tokens_response,
                # Logging
                save_dir=save_dir,
                log_path=log_path,
                log_frequency=log_frequency,
                # prompt_sizes=prompt_sizes
            )
            counter += 1
            
            
        else:
            if step_idx * n_test_batch < counter:
                continue
            sample_idxs = sample_idx # Re-naming
            test_descriptions = test_df[text_column].iloc[step_idx * n_test_batch: (step_idx + 1) * n_test_batch]
            # if counter + n_test_batch > n_test:
            #     n_batch = n_test - counter
                
            # else:
            #     n_batch = n_test_batch

            # May need to cut the last batch short
            n_batch = min(n_test_batch, n_test - counter)
            sample_idxs = sample_idxs[:n_batch]
            test_descriptions = test_descriptions[:n_batch]
            
            sample_output_dictionary, sample_omit_idxs, raw_response = run_batched_samples(
                test_sample_prompt=test_sample_prompt,
                message=message,
                test_role_list=test_role_list,
                test_descriptions=test_descriptions,
                sample_idxs=sample_idxs,
                n_test_batch=n_test_batch, # 
                test_df=test_df,  
                step_idx=step_idx,
                counter=counter,
                n_test=n_test,
                # GPT-4V,
                # gpt_4v=gpt_4v,
                # high_image_res=high_image_res,
                # base64_encoding_cache=base64_encoding_cache,
                # Label related
                class_name_column=class_name_column,
                label_dictionary=label_dictionary,
                # Various experimental conditions
                class_subset=class_subset,
                gpt_prompt_mode=gpt_prompt_mode,
                gpt_response_type=gpt_response_type,
                # OpenAI parameters
                no_gpt=no_gpt,
                gpt_model=gpt_model,
                n_attempts=n_attempts,
                openai_client=openai_client,
                temperature=temperature,
                sleep_buffer=sleep_buffer,
                max_tokens_response=max_tokens_response,
                flag_filtered_content=flag_filtered_content,
                # Logging
                save_dir=save_dir,
                log_path=log_path,
                log_frequency=log_frequency)
            
            counter += len(test_descriptions) # typically this equals n_test_batch unless at the end of the test set
            raw_responses.append(raw_response)
        # # Make sure test_description is not empty
        # if test_description == '':
        #     raise ValueError("Encountered empty description, this should've been taken care of in class_hierarchy.ipynb")
        #     # omit_test_idxs.add(sample_idx)
        # # Skip if we already have the output saved or it is blacklisted (only check for non-batching case)
        # if n_test_batch is None and (sample_idx, test_description) in outputs_dictionary:
        #     informal_log("Sample {} already tested".format(sample_idx), log_path)
        #     continue
        # # elif sample_idx in omit_test_idxs:
        # #     informal_log("Sample {} omitted".format(sample_idx))
        # #     continue

        # # Get labels (true and masked)
        # true_test_label = test_df[class_name_column].iloc[step_idx]
        # try:
        #     masked_test_label = label_dictionary[true_test_label]
        # except:
        #     masked_test_label = None
        

        # # Update counter
        # counter += 1
        
        # # Log
        # # if trial_idx % log_frequency == 0:
        # if step_idx % log_frequency == 0:
        #     informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(counter, n_test, sample_idx, true_test_label, masked_test_label, test_description), log_path)
        
        # # Calculate prompt size
        # prompt_size = gpt_utils.count_messages_tokens(
        #     contents=test_sample_prompt,
        #     model='gpt-35-turbo-' if 'gpt-35' in gpt_model else gpt_model
        # )
        # prompt_sizes.append(prompt_size)
        # # Check if current test samples if part of class_subset; continue if not
        # if class_subset is not None and masked_test_label is None:
        #     informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), log_path)
        #     # Stopping condition
        #     # if counter >= n_test:
        #     #     break
        #     # continue
        # else: # Valid test example
        #     if gpt_prompt_mode == 'single_class':
        #         raise ValueError("{} gpt prompt mode no longer supported".format(gpt_prompt_mode))
        #     elif gpt_prompt_mode == 'multi_class':
        #         # Each test_sample_prompt is a string
        #         assert type(test_sample_prompt) == list
        #         message = gpt_utils.build_messages(
        #                 strings=test_sample_prompt,
        #                 roles=test_role_list,
        #                 gpt_model=gpt_model)

        #         if no_gpt:
        #             prediction = 'N/A'
        #         else:
        #             try:
        #                 response = gpt_utils.submit_request_multi_tries(
        #                     n_attempts=n_attempts,
        #                     # sleep_buffer=sleep_buffer,
        #                     messages=message,
        #                     client=openai_client,
        #                     model=gpt_model,
        #                     temperature=temperature,
        #                     retry_timeout=30,
        #                     log_path=log_path
        #                 )
        #             except Exception as e:
        #                 # Prompt filtering error
        #                 if 'filter' in str(e) and 'modify' in str(e):
        #                     print("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
        #                         sample_idx, test_sample_prompt)
        #                     )
        #                     counter -=1 # decrement counter 
        #                     omit_test_idxs.add(sample_idx)  # add to blacklisted test idxs
        #                     continue
        #                 # Reaching here means a different type of error
        #                 informal_log('{} See log for details.'.format(e), log_path)
        #                 return e

        #             time.sleep(sleep_buffer)
        #             prediction = gpt_utils.get_response_strings(
        #                 response,
        #                 gpt_model=gpt_model)[0]

        #         if not no_gpt:
        #             if gpt_response_type == 'prediction':
        #                 outputs_dictionary[(sample_idx, test_description)] = {
        #                     'idx': sample_idx,
        #                     'label': masked_test_label,
        #                     'prediction': prediction
        #                 }
        #             elif gpt_response_type == 'probability_array':
        #                 raise ValueError("gpt_response_type {} no longer supported".format(gpt_response_type))
        #     else:
        #         raise ValueError("Prompt mode {} not supported.".format(gpt_prompt_mode))
        # Update the omit_test_idxs if this sample couldn't be tested
        if sample_output_dictionary is None and sample_omit_idxs is not None:  # Had to omit this index, update omit_test_idxs and write to file
            assert type(sample_omit_idxs) == list
            omit_test_idxs += sample_omit_idxs
            write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)
            continue
        # Otherwise update outputs_dictionary
        else:
            outputs_dictionary.update(sample_output_dictionary)
            # counter += 1

        # Periodically save outputs and blacklisted test idxs
        if step_idx % save_frequency == 0:
            write_file(outputs_dictionary, outputs_save_path, overwrite=True)
            if n_test_batch is not None:
                write_file(raw_responses, raw_responses_save_path, overwrite=True)
            # write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)

        # Stopping condition
        if counter >= n_test:
            break
    # When finished, save again
    write_file(outputs_dictionary, outputs_save_path, overwrite=True)
    write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)
    if n_test_batch is not None:
        write_file(raw_responses, raw_responses_save_path, overwrite=True)

    informal_log("Completed GPT prompting for {} test samples. Saved outputs to {}".format(n_test, outputs_save_path), log_path)
    informal_log("Average prompt_size: {}".format(np.mean(prompt_sizes)), log_path)
    informal_log("Number of requests: {}".format(len(prompt_sizes)), log_path)
    informal_log("Total number of tokens: {}".format(np.sum(prompt_sizes)), log_path)
    prompt_size_info = {
        'average': float(np.mean(prompt_sizes)),
        'total': float(np.sum(prompt_sizes)),
        'n_prompts': len(prompt_sizes)
    }
    prompt_size_save_path = os.path.join(log_dir, 'prompt_sizes.json')
    write_file(prompt_size_info, prompt_size_save_path)
    
    return outputs_save_path
