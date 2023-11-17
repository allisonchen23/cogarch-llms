# from datetime import datetime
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
from utils.utils import read_file, write_file, list_to_dict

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
                        patches_path,
                        gpt_response_type='prediction'):
    '''
    Given the outputs from GPT, flag any predictions that are not clean in the patches dict for manual correction

    '''
    # outputs = read_file(outputs_path)
    # class_idx_dict = list_to_dict(read_file(class_list_path))
    labels_set = set(output_df['label'].to_list())
    if os.path.exists(patches_path):
        patches = read_file(patches_path)
    else:
        patches = {'None': 'None'}
    output_df['raw_prediction'] = output_df['prediction']
    n_patches_added = 0
    # output_df['patched_prediction'] = output_df['prediction']
    if gpt_response_type == 'prediction':
        for prediction in output_df['prediction'].to_list():
            
            if prediction not in labels_set:
                # Replace all the 'It is not possible' and similars with 'None'
                if _effectively_none(prediction):
                    output_df['prediction'] = output_df['prediction'].replace(
                        to_replace=prediction,
                        value='None'
                    )
                    
                elif prediction not in patches:
                    patches[prediction] = ""
                    n_patches_added += 1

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
    else:
        raise ValueError("Prompt mode '{}' not supported".format(gpt_response_type))
    # Write patches to file
    write_file(patches, patches_path, overwrite=True)

    return output_df

def get_output_arrays(output_df,
                      class_list_path,
                      patches_path,
                      gpt_response_type='prediction',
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
    class_idx_dict = list_to_dict(read_file(class_list_path))
    class_idx_dict['None'] = -1
    patches = read_file(patches_path)

    if gpt_response_type == 'prediction':
        descriptions = output_df['description'].to_list()
        labels = output_df['label'].to_list()
        labels_set = set(labels)
        # labels_set.add('None')
        predictions = []
        for prediction in output_df['prediction'].to_list():
            if prediction in labels_set:
                predictions.append(prediction)
            elif prediction in patches:
                predictions.append(patches[prediction])
            else:
                raise ValueError("Prediction '{}' not valid label and not in patches".format(prediction))
        return descriptions, labels, predictions, None
    else:
        raise ValueError("Prompt mode '{}' not supported".format(gpt_response_type))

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
    output_df['orig_label'] = true_labels
    output_df['orig_prediction'] = true_predictions
    return output_df

def calculate_metrics(labels,
                      predictions,
                      class_list,
                      metric_names=['accuracy', 'precision', 'recall'],
                      metrics_save_path=None):
    '''
    Given outputs and predictions, calculate metrics and save
    '''
    metric_dict = {}
    if 'accuracy' in metric_names:
        accuracy = metrics.accuracy_score(labels, predictions)
        metric_dict['accuracy'] = accuracy
    if 'precision' in metric_names:
        precision = metrics.precision_score(labels, predictions, labels=class_list, average='macro', zero_division=np.nan)
        metric_dict['precision'] = precision
    if 'recall' in metric_names:
        recall = metrics.recall_score(labels, predictions, labels=class_list, average='macro', zero_division=np.nan)
        metric_dict['recall'] = recall

    if metrics_save_path is not None:
        write_file(metric_dict, metrics_save_path, overwrite=True)
    return metric_dict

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
    outputs_path_json = os.path.join(output_dir, 'gpt_outputs.json')
    patches_path = os.path.join(output_dir, 'patches.json')
    label_dictionary_path = os.path.join(output_dir, 'label_dictionary.json')
    class_list_path = os.path.join(output_dir, 'classes.txt')
    if not os.path.exists(class_list_path):
        assert data_dir is not None, "No file found at {} and no data_dir passed in".format(class_list_path)
        class_list_path = os.path.join(data_dir, 'classes.txt')

    # class_list = read_file(class_list_path)
    # allow_none = True
    # Get gpt response type
    if 'prediction' in pickle_outputs_path:
        gpt_response_type = 'prediction'
    elif 'probability_array' in pickle_outputs_path:
        gpt_response_type = 'probability_array'

    print("Results from outputs saved to {}".format(pickle_outputs_path))
    # print("Class mode: {}".format(class_mode))
    # if allow_none:
    #     class_list.insert(-1, 'None')
    output_df_save_path = pickle_outputs_path.replace('.pickle', '.csv')
    output_df = _make_output_df(
        outputs_path=pickle_outputs_path,
        save_path=output_df_save_path)
    output_df = patch_dirty_outputs(
        output_df=output_df,
        # class_list_path=class_list_path,
        patches_path=patches_path,
        gpt_response_type=gpt_response_type)

    descriptions, labels, predictions, logits = get_output_arrays(
        output_df=output_df,
        class_list_path=class_list_path,
        patches_path=patches_path,
        gpt_response_type=gpt_response_type)
    
    # Map labels and predictions from masked -> true classes
    if os.path.exists(label_dictionary_path):
        label_dictionary = read_file(label_dictionary_path)
        labels = [label_dictionary[label] for label in labels]
        predictions = [pred if pred not in label_dictionary else label_dictionary[pred] for pred in predictions]

    class_list = sorted(list(set(labels)))
    n_samples = len(labels)
    metrics_save_path = os.path.join(output_dir, 'metrics.json')
    metric_dict = calculate_metrics(
        labels=labels,
        predictions=predictions,
        class_list=class_list,
        metrics_save_path=metrics_save_path
    )
    # Print metrics
    print("Total samples: {}".format(n_samples))
    for metric, value in metric_dict.items():
        print("{}: {:.3f}".format(metric, value))

    # Confusion matrix
    cmat_labels = class_list
    
    cmat_predictions = sorted(list(set(predictions)))
    # if len(cmat_predictions) != len(cmat_labels):
    if 'None' in set(cmat_predictions):
        cmat_labels.append('None')
    cmat = metrics.confusion_matrix(labels, predictions, labels=cmat_labels)

    n_cmat = np.sum(cmat)
    assert n_cmat == n_samples, "{}/{} samples accounted for in confusion matrix. Check patches.json".format(n_cmat, n_samples)
    
    # Read class list for labels, if any 'None's, add to class list
    
    # if len(np.unique(labels)) != len(class_list) or len(np.unique(predictions)) != len(class_list):
    #     class_list.append('None')

    try:
        disp = metrics.ConfusionMatrixDisplay(
            cmat, 
            display_labels=cmat_labels)
        disp.plot(xticks_rotation=80)
        plt.tight_layout()
        cmat_save_path = os.path.join(os.path.dirname(pickle_outputs_path), 'cmat.png')
        plt.savefig(cmat_save_path)
    except Exception as e:
        print("Unable to make confusion matrix: {}".format(e))

    # Add true labels and predictions to output_df
    output_df = map_labels(
        output_df=output_df,
        label_dictionary=label_dictionary
    )
    write_file(output_df, output_df_save_path, overwrite=True)


if __name__ == "__main__":
    data_dir = None #'data/data_splits/imagenet_captions/filter_lang_clean_html/10_birds/10_birds_imagenet_captions_all'  # Necessary for list of classes
    pickle_outputs_paths = [
        'saved/3_shot/use_system/imagenet_captions/coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument/description_column/10_classes/mask_fake_0/gpt-35-allison/multi_class/prediction/50_10_40/gpt_outputs.pickle',
        'saved/3_shot/use_system/imagenet_captions/coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument/description_column/10_classes/mask_fake_1/gpt-35-allison/multi_class/prediction/50_10_40/gpt_outputs.pickle',
        'saved/3_shot/use_system/imagenet_captions/coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument/description_column/10_classes/mask_fake_2/gpt-35-allison/multi_class/prediction/50_10_40/gpt_outputs.pickle',
        'saved/3_shot/use_system/imagenet_captions/coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument/description_column/10_classes/mask_fake_3/gpt-35-allison/multi_class/prediction/50_10_40/gpt_outputs.pickle',
        'saved/3_shot/use_system/imagenet_captions/coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument/description_column/10_classes/mask_fake_4/gpt-35-allison/multi_class/prediction/50_10_40/gpt_outputs.pickle',
    ]

    for path in pickle_outputs_paths:
        process(
            pickle_outputs_path=path,
            data_dir=data_dir
        )