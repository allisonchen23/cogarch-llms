from datetime import datetime
# import math
import json
import numpy as np
import os, sys
# import pandas as pd
# import pickle
# import re
# import sys
# import time
# from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import sklearn.metrics as metrics


sys.path.insert(0, 'src')
from utils.utils import read_file, write_file, list_to_dict, informal_log

def _string_to_probability_array(string, n_classes):
    '''
    Given a string, try to clean it to convert to probability array

    If able to, return the string, otherwise return None
    '''
    delimeters = ['\n', ',']
    success = False
    for delimeter in delimeters:
        try:
            # Try splitting the string based on common delimeters and see if we get correct number of classes
            temp_string = string.split(delimeter)
            if len(temp_string) != n_classes:
                continue
        except:
            continue

def _make_output_df(outputs_path,
                    save_path=None):
    outputs = read_file(outputs_path)
    df_data = []
    for (sample_idx, description), metadata in outputs.items():
        metadata['description'] = description
        metadata['test_split_idx'] = sample_idx
        df_data.append(metadata)
    
    df = pd.DataFrame(df_data)
    if save_path is not None:
        write_file(df, save_path, overwrite=True)
    return df

def _effectively_none(output):
    output = output.lower()
    if "it is not possible" in output:
        return True
    elif "this description is not" in output:
        return True
    elif "it's unclear" in output:
        return True
    elif "it is difficult" in output:
        return True
    elif 'none' in output:
        return True
    return False

def patch_dirty_outputs(output_df,
                        class_set,
                        patches_path):
                        # gpt_response_type='prediction'):
    '''
    Given the outputs from GPT, flag any predictions that are not clean in the patches dict for manual correction

    '''
    # outputs = read_file(outputs_path)
    # class_idx_dict = list_to_dict(read_file(class_list_path))
    # labels_set = set(read_file(class_list_path))
    # labels_set = set(output_df['label'].to_list())
    if os.path.exists(patches_path):
        patches = read_file(patches_path)
    else:
        patches = {'None': 'None'}
    output_df['raw_prediction'] = output_df['prediction']
    n_patches_added = 0
    # output_df['patched_prediction'] = output_df['prediction']
    # if gpt_response_type == 'prediction':
    for prediction in output_df['prediction'].to_list():
        need_manual_input = False
        if prediction not in class_set:
            # Replace all the 'It is not possible' and similars with 'None'
            if _effectively_none(prediction):
                output_df['prediction'] = output_df['prediction'].replace(
                    to_replace=prediction,
                    value='None'
                )
                
            # Check if lowercase version is in class set or if we can manually fix it
            elif prediction.lower() in class_set:
                patches[prediction] = prediction.lower()
            elif ':' in prediction: # Account for GPT output of 'Category: X'
                split_pred = prediction.split(': ')[-1].lower()
                if split_pred in class_set:
                    patches[prediction] = split_pred
                elif split_pred[-1] == '.' and split_pred[:-1] in class_set:
                    patches[prediction] = split_pred[:-1]
                else:
                    need_manual_input = True
            elif prediction[-1] == '.':  # Account for output ending in '.'
                if prediction[:-1].lower() in class_set:
                    patches[prediction] = prediction[:-1].lower()
                else:
                    need_manual_input = True
            elif prediction.replace("'", "").lower() in class_set:
                patches[prediction] = prediction.replace("'", "").lower()
            else:
                need_manual_input = True
            # elif prediction.split(': ')[-1].lower() in class_set: # Account for GPT output of 'Category: X'
            #     patches[prediction] = prediction.split(': ')[-1].lower()
            if need_manual_input and prediction not in patches:
                patches[prediction] = ""
                n_patches_added += 1
                # add_patch = True
                # patches[prediction] = ""
                # n_patches_added += 1
        # if need_manual_input:
        #     if prediction in patches:
        #     patches[prediction] = ""
        #     n_patches_added += 1
    # If there are empty values in patches, alert user
    if '' in patches.values():
        write_file(patches, patches_path, overwrite=True)
        raise Exception("patches contains unmapped keys. User input required".format(n_patches_added))
    # If no empty values, go ahead and replace them
    else:
        for to_replace, value in patches.items():
            output_df['prediction'] = output_df['prediction'].replace(
                to_replace=to_replace,
                value=value)
    # else:
    #     raise ValueError("Prompt mode '{}' not supported".format(gpt_response_type))
    # Write patches to file
    write_file(patches, patches_path, overwrite=True)

    return output_df

def map_labels(output_df,
               label_dictionary):
    '''
    Given output dataframe from _make_output_df() and the mapping of masked -> true labels,
        add columns for true label and true predictions
    '''
    def _get_label(masked_label):
        if masked_label in label_dictionary:
            return label_dictionary[masked_label]
        else:
            return 'None'
    true_labels = output_df['label'].map(lambda x: _get_label(x))
    true_predictions = output_df['prediction'].map(lambda x: _get_label(x))
    output_df['real_label'] = true_labels
    output_df['real_prediction'] = true_predictions
    return output_df

def get_output_arrays(output_df,
                      class_set,
                      patches_path,
                    #   gpt_response_type='prediction',
                      allow_none=False):
    '''
    Given the outputs and patches needed, create arrays of labels and predictions from GPT

    Arg(s):
        outputs_path : str
            path to GPT outputs (can be .pickle or .json)
        class_list_path : str
            list to text file where classes are listed
        patches_path : str
            list to where patches are stored. Assumes `patch_dirty_outputs()` was called and corrections made manually
        gpt_response_type : str
            how GPT was prompted (single_class (not yet supported) or prediction)

    Returns:
        (descriptions, labels, predictions)
            descriptions : list[str]
                list of each test description
            labels : np.array[int]
                1D array of labels
            predictions : np.array[int]
                1D array of predictions

    '''
    assert os.path.exists(patches_path)
    # outputs = read_file(outputs_path)
    class_list = sorted(list(class_set))
    class_idx_dict = list_to_dict(class_list)
    class_idx_dict['None'] = -1
    patches = read_file(patches_path)

    # if gpt_response_type == 'prediction':
    descriptions = output_df['description'].to_list()
    labels = output_df['label'].to_list()
    # labels_set = set(class_list)
    # labels_set.add('None')
    predictions = []
    for prediction in output_df['prediction'].to_list():
        if prediction in class_set:
            predictions.append(prediction)
        elif prediction in patches:
            predictions.append(patches[prediction])
        else:
            raise ValueError("Prediction '{}' not valid label and not in patches".format(prediction))
    return descriptions, labels, predictions, None
    # else:
    #     raise ValueError("Prompt mode '{}' not supported".format(gpt_response_type))



def calculate_metrics(labels,
                      predictions,
                      class_list,
                      metric_names=['accuracy', 'precision', 'recall'],
                      metrics_save_path=None):
    '''
    Given outputs and predictions, calculate metrics and save
    '''
    metric_dict = {}
    metric_dict['n_samples'] = len(labels)
    
    if 'accuracy' in metric_names:
        accuracy = metrics.accuracy_score(labels, predictions)
        metric_dict['accuracy'] = accuracy
    if 'precision' in metric_names:
        precision = metrics.precision_score(labels, predictions, labels=class_list, average='weighted', zero_division=np.nan)
        metric_dict['precision'] = precision
    if 'recall' in metric_names:
        recall = metrics.recall_score(labels, predictions, labels=class_list, average='weighted', zero_division=np.nan)
        metric_dict['recall'] = recall

    if metrics_save_path is not None:
        write_file(metric_dict, metrics_save_path, overwrite=True)
    return metric_dict

def word_is_in(word, description):
    # Make both lowercase
    word = word.lower()
    description = description.lower()
    
    # If entire word in description, return True
    if word in description:
        return True
    
    if '_' in word:
        words = word.split('_')
        # If words separated by spaces occurs in string, return True
        if ' '.join(words) in description:
            return True
        # If part of the word in description, return True
        for word in words:
            if word in description:
                return True
    
    # Everything failed, return False
    return False

def add_hierarchy_labels(output_df,
                         test_split_df,
                         column_names):
    '''
    Given the test_split dataframe, extract labels from different hierarchy levels and add as columns to output_df

    Arg(s):
        output_df : pd.DataFrame
        test_split_df : pd.DataFrame
        column_names : list[str]

    '''
    for column_name in column_names:
        assert column_name in test_split_df.columns, "Column '{}' not found in test_split_df.columns".format(column_name)

        # Add labels from each column to the output_df
        if column_name not in output_df.columns:
            test_set_ids = output_df['test_split_idx']
            test_set_level_labels = test_split_df.iloc[test_set_ids][column_name]
            output_df = output_df.merge(test_set_level_labels, left_on='test_split_idx', right_index=True)

    return output_df
    
def contamination_analysis(output_df,
                           word=None,
                           log_path=None):
    results = {}
    # Add column for whether class name appears in description
    if word == None: # Default is use class label
        try:
            output_df['class_in_description'] = output_df.apply(lambda x: word_is_in(x['label'], x['description']), axis=1)
        except:
            output_df['class_in_description'] = output_df.apply(lambda x: word_is_in(x['real_label'], x['description']), axis=1)
    else:
        output_df['class_in_description'] = output_df.apply(lambda x: word_is_in(word, x['description']), axis=1)
    # How many of correct contain class label in description?
    try:
        correct_df = output_df[output_df['label'] == output_df['prediction']]
    except:
        correct_df = output_df[output_df['real_label'] == output_df['real_prediction']]
    num = len(correct_df[correct_df['class_in_description'] == True])
    denom = len(correct_df)
    informal_log("{:.2f}% ({}/{}) of correctly classified descriptions have class label in description".format(
        100 * num / denom if denom != 0 else 0, num, denom), log_path)

    # Add numbers to results
    results['n_samples'] = len(output_df)
    results['n_correct'] = denom
    results['n_correct_class_in_description'] = num
    results['n_class_in_description'] = len(output_df[output_df['class_in_description'] == True])

    # How many of incorrectly classified contain class label in description?
    try:
        incorrect_df = output_df[output_df['label'] != output_df['prediction']]
    except:
        incorrect_df = output_df[output_df['real_label'] != output_df['real_prediction']]
    num = len(incorrect_df[incorrect_df['class_in_description'] == True]) 
    denom = len(incorrect_df)
    informal_log("{:.2f}% ({}/{}) of incorrectly classified descriptions have class label in description".format(
        100 * num / denom if denom != 0 else 0, num, denom), log_path)
    results['n_incorrect'] = denom
    results['n_incorrect_class_in_description'] = num

    return results

def process(pickle_outputs_path,
            data_dir=None):
    # if '/classes/' in pickle_outputs_path or '6_classes' in pickle_outputs_path:
    #     class_mode = 'classes'
    # elif '/categories/' in pickle_outputs_path or '3_classes' in pickle_outputs_path:
    #     class_mode = 'categories'
    # else:
    #     pass
        # raise ValueError("Could not determine class_mode from {}".format(pickle_outputs_path))
    
    output_dir = os.path.dirname(pickle_outputs_path)
    log_path = os.path.join(output_dir, 'logs', '{}_post_processing.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    # outputs_path_json = os.path.join(output_dir, 'gpt_outputs.json')
    patches_path = os.path.join(output_dir, 'patches.json')
    label_dictionary_path = os.path.join(output_dir, 'label_dictionary.json')
    class_list_path = os.path.join(output_dir, 'classes.txt')

    if os.path.exists(label_dictionary_path):
        label_dictionary = read_file(label_dictionary_path)

    class_set = set(read_file(class_list_path))
    class_list = sorted(list(class_set))
    if not os.path.exists(class_list_path):
        assert data_dir is not None, "No file found at {} and no data_dir passed in".format(class_list_path)
        class_list_path = os.path.join(data_dir, 'classes.txt')

    informal_log("Results from outputs saved to {}".format(pickle_outputs_path), log_path)
    # Create output DF
    output_df_save_path = pickle_outputs_path.replace('.pickle', '.csv')
    output_df = _make_output_df(
        outputs_path=pickle_outputs_path,
        save_path=output_df_save_path)
    
    # Patch outputs using patches.json
    output_df = patch_dirty_outputs(
        output_df=output_df,
        class_set=set(label_dictionary.keys()),
        patches_path=patches_path)
        # gpt_response_type=gpt_response_type)

    # Add true labels and predictions to output_df
    output_df = map_labels(
        output_df=output_df,
        label_dictionary=label_dictionary
    )
    
    # Add labels from varying hierarchies
    test_split_csv_path = os.path.join(output_dir, 'csvs', 'test_split.csv')
    test_split_df = read_file(test_split_csv_path)
    column_names = ['category{}'.format(i) for i in range(4)]
    output_df = add_hierarchy_labels(
        output_df=output_df,
        test_split_df=test_split_df,
        column_names=column_names
    )

    descriptions, labels, predictions, logits = get_output_arrays(
        output_df=output_df,
        class_set=set(label_dictionary.keys()),
        patches_path=patches_path)
        # gpt_response_type=gpt_response_type)
    
    # Map labels and predictions from masked -> true classes
    if os.path.exists(label_dictionary_path):
        # label_dictionary = read_file(label_dictionary_path)
        labels = [label_dictionary[label] for label in labels]
        predictions = [pred if pred not in label_dictionary else label_dictionary[pred] for pred in predictions]

    
    n_samples = len(labels)

    # Confusion matrix
    cmat_labels = class_list
    cmat_predictions = sorted(list(set(predictions)))
    # if len(cmat_predictions) != len(cmat_labels):
    if 'None' in set(cmat_predictions):
        cmat_labels.append('None')
    cmat = metrics.confusion_matrix(labels, predictions, labels=cmat_labels)

    n_cmat = np.sum(cmat)
    assert n_cmat == n_samples, "{}/{} samples accounted for in confusion matrix. Check patches.json".format(n_cmat, n_samples)
    
    # Calculate metrics
    metrics_save_path = os.path.join(output_dir, 'metrics.json')
    metric_dict = calculate_metrics(
        labels=labels,
        predictions=predictions,
        class_list=class_list
        # metrics_save_path=metrics_save_path
    )

    # Calculate contamination
    if '[OMIT]' in pickle_outputs_path:
        contamination_word = '[OMIT]'
    else:
        contamination_word = None
    metric_dict.update(contamination_analysis(
        output_df=output_df,
        word=contamination_word,
        log_path=log_path
    ))
    # Write metrics to file
    write_file(metric_dict, metrics_save_path, overwrite=True)

    # Print metrics
    informal_log("Total samples: {}".format(n_samples), log_path)
    for metric, value in metric_dict.items():
        informal_log("{}: {:.3f}".format(metric, value), log_path)
    # Read class list for labels, if any 'None's, add to class list
    
    # if len(np.unique(labels)) != len(class_list) or len(np.unique(predictions)) != len(class_list):
    #     class_list.append('None')

    try:
        disp = metrics.ConfusionMatrixDisplay(
            cmat, 
            display_labels=cmat_labels)
        if len(cmat_labels) > 20:
            h = len(cmat_labels) * 4.8 / 20
            w = len(cmat_labels) * 6.4 / 20
        else:
            h = 4.8
            w = 6.4

        fig, ax = plt.subplots(figsize=(w, h))
        disp.plot(ax=ax, xticks_rotation=80)
        plt.tight_layout()
        cmat_save_path = os.path.join(os.path.dirname(pickle_outputs_path), 'cmat.png')
        plt.savefig(cmat_save_path)
    except Exception as e:
        informal_log("Unable to make confusion matrix: {}".format(e), log_path)

    write_file(output_df, output_df_save_path, overwrite=True)


if __name__ == "__main__":
    data_dir = None 
    pickle_outputs_paths = [
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_2/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_1/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_1/shuffle_train_seed_1/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_1/shuffle_train_seed_2/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_2/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_2/shuffle_train_seed_1/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_2/shuffle_train_seed_2/shuffle_class_list_None/shuffle_tags_None/50_10_40/gpt_outputs.pickle',
        ]   

    for path in pickle_outputs_paths:
        process(
            pickle_outputs_path=path,
            data_dir=data_dir
        )