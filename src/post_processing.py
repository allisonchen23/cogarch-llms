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
                    save=True):
    outputs = read_file(outputs_path)
    df_data = []
    for description, metadata in outputs.items():
        metadata['description'] = description
        df_data.append(metadata)
    
    df = pd.DataFrame(df_data)
    if save:
        save_path = outputs_path.replace('.pickle', '.csv')
        write_file(df, save_path)
    return df

def patch_dirty_outputs(outputs_path,
                        output_df,
                        class_list_path,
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
        patches = {}

    if gpt_response_type == 'prediction':
        for prediction in output_df['prediction'].to_list():
            if prediction not in labels_set and prediction not in patches:
                patches[prediction] = ""
        # for description, gpt_output in outputs.items():
        #     prediction = gpt_output['prediction']
        #     if prediction not in class_idx_dict and prediction not in patches:
        #         patches[prediction] = ""
    # elif gpt_response_type == 'probability_array':
    #     n_classes = len(class_idx_dict)
    #     for description, gpt_output in outputs.items():
    #         logits_string = gpt_output['logits']
    #         if logits_string in patches:
    #             continue

    #         need_patch = False
    #         # Try to convert logits_string into np.array
    #         if logits_string[0] != "[" or logits_string[-1] != "]":
    #             need_patch = True
    #         else:
    #             # Try to convert string -> np.array of floats
    #             try:
    #                 logits = json.loads(logits_string)
    #                 logits = np.array(logits, dtype=float)
    #                 if len(logits) != n_classes:
    #                     need_patch = True
    #             except:
    #                 need_patch = True

    #         if need_patch:
    #             patches[logits_string] = []
    else:
        raise ValueError("Prompt mode '{}' not supported".format(gpt_response_type))
    # Write patches to file
    write_file(patches, patches_path)

def get_output_arrays(outputs_path,
                      output_df,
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
        # Check that patches are valid
        # for value in patches.values():
        #     assert value in class_idx_dict, "'{}' not in class_idx_dict".format(value)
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
        # descriptions = []
        # labels = []
        # predictions = []

        # for description, gpt_output in outputs.items():
        #     descriptions.append(description)
        #     labels.append(class_idx_dict[gpt_output['label']])

        #     # Obtain index of prediction (patched if necessary)
        #     prediction = gpt_output['prediction']
        #     if prediction in patches:
        #         prediction = patches[prediction]
        #     predictions.append(class_idx_dict[prediction])

        # labels = np.array(labels)
        # predictions = np.array(predictions)

        # return descriptions, labels, predictions, None

    # elif gpt_response_type == 'probability_array':
    #     descriptions = []
    #     labels = []
    #     logits = []

    #     for description, gpt_output in outputs.items():
    #         descriptions.append(description)
    #         labels.append(class_idx_dict[gpt_output['label']])
    #         cur_logits = gpt_output['logits']
    #         if cur_logits in patches:
    #             cur_logits = patches[cur_logits]
    #         else:
    #             cur_logits = json.loads(cur_logits)
    #             cur_logits = np.array(cur_logits, dtype=float)
    #         if allow_none:
    #             mean = np.mean(cur_logits, keepdims=True)
    #             if np.allclose(mean, cur_logits):  # equal probability for all elements, choose 'None'
    #                 cur_logits = np.append(cur_logits, np.amax(cur_logits) + 0.1)
    #             else:
    #                 cur_logits = np.append(cur_logits, 0)
    #         logits.append(cur_logits)

    #     logits = np.stack(logits, axis=0)
    #     predictions = np.argmax(logits, axis=1)
    #     assert len(predictions) == len(labels)

    #     return descriptions, labels, predictions, logits
    else:
        raise ValueError("Prompt mode '{}' not supported".format(gpt_response_type))


if __name__ == "__main__":
    # class_mode = 'categories'  # 'classes' or 'categories'
    description_mode = 'combined'  # 'combined' or 'separate'
    data_dir = 'data/data_splits/tags_categories'
    outputs_path_pickle = 'saved/3_shot/use_system/furniture_animal_vegetable/3_classes/no_mask/gpt-35-allison/multi_class/combined/prediction/50_10_40/gpt_outputs.pickle'
    
    if '/classes/' in outputs_path_pickle or '6_classes' in outputs_path_pickle:
        class_mode = 'classes'
    elif '/categories/' in outputs_path_pickle or '3_classes' in outputs_path_pickle:
        class_mode = 'categories'
    else:
        raise ValueError("Could not determine class_mode from {}".format(outputs_path_pickle))
    outputs_path_json = os.path.join(os.path.dirname(outputs_path_pickle), 'gpt_outputs.json')
    patches_path = os.path.join(os.path.dirname(outputs_path_pickle), 'patches.json')
    class_list_path = os.path.join(data_dir, 'classes.txt')
    class_list = read_file(class_list_path)
    # allow_none = True
    # Get gpt response type
    if 'prediction' in outputs_path_pickle:
        gpt_response_type = 'prediction'
    elif 'probability_array' in outputs_path_pickle:
        gpt_response_type = 'probability_array'

    print("Results from outputs saved to {}".format(outputs_path_pickle))
    print("Class mode: {}".format(class_mode))
    # if allow_none:
    #     class_list.insert(-1, 'None')
    output_df = _make_output_df(outputs_path=outputs_path_pickle)
    patch_dirty_outputs(
        outputs_path=outputs_path_pickle,
        output_df=output_df,
        class_list_path=class_list_path,
        patches_path=patches_path,
        gpt_response_type=gpt_response_type)

    descriptions, labels, predictions, logits = get_output_arrays(
        outputs_path=outputs_path_pickle,
        output_df=output_df,
        class_list_path=class_list_path,
        patches_path=patches_path,
        gpt_response_type=gpt_response_type)

    accuracy = metrics.accuracy_score(labels, predictions)
    precision = metrics.precision_score(labels, predictions, labels=class_list, average='weighted', zero_division=np.nan)
    recall = metrics.recall_score(labels, predictions, labels=class_list, average='weighted', zero_division=np.nan)

    n_samples = len(labels)
    print("Total samples: {}".format(n_samples))
    print("Accuracy: {:.3f}".format(accuracy))
    print("Precision: {:.3f}".format(precision))
    print("Recall: {:.3f}".format(recall))

    # Confusion matrix
    cmat_labels = sorted(output_df['label'].unique())
    cmat_predictions = output_df['prediction'].unique()
    if len(cmat_predictions) != len(cmat_labels):
        cmat_labels.append('None')
    cmat = metrics.confusion_matrix(labels, predictions, labels=cmat_labels)

    n_cmat = np.sum(cmat)
    assert n_cmat == n_samples, "{}/{} samples accounted for in confusion matrix. Check patches.json".format(n_cmat, n_samples)
    
    # Read class list for labels, if any 'None's, add to class list
    
    if len(np.unique(labels)) != len(class_list) or len(np.unique(predictions)) != len(class_list):
        class_list.append('None')

    try:
        disp = metrics.ConfusionMatrixDisplay(cmat, display_labels=class_list)
        disp.plot()
        cmat_save_path = os.path.join(os.path.dirname(outputs_path_pickle), 'cmat.png')
        plt.savefig(cmat_save_path)
    except Exception as e:
        print("Unable to make confusion matrix: {}".format(e))
    # disp.plot()
    # plt.show()