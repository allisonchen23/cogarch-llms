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
import re
import sklearn.metrics as metrics


sys.path.insert(0, 'src')
from utils.utils import read_file, write_file, list_to_dict, informal_log, ensure_dir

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

def _mark_none(output, class_list_flattened):
    '''
    Mark None if none of the words from the flattened class list appear in output
    '''
    mark_none = True
    for word in class_list_flattened:
        if word in output:
            mark_none = False
            break
    
    return mark_none

def patch_dirty_outputs(output_df,
                        class_set,
                        patches_path,
                        drop_content_filtered=False
                        ):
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
        patches.update({
            'content_filtered': 'content_filtered' if drop_content_filtered else 'None'
        })
    else:
        patches = {
            'None': 'None',
            'content_filtered': 'content_filtered' if drop_content_filtered else 'None'
        }
    output_df['raw_prediction'] = output_df['prediction']
    n_patches_added = 0

    # Flatten class list
    class_list_flattened = []
    for class_name in list(class_set):
        words = class_name.split('_')
        class_list_flattened += words

    
    for prediction in output_df['prediction'].to_list():
        need_manual_input = False
        if prediction not in class_set:
            # Replace all the 'It is not possible' and similars with 'None'
            
            if _effectively_none(prediction):
                output_df['prediction'] = output_df['prediction'].replace(
                    to_replace=prediction,
                    value='None'
                )
            # Clean prediction by 1) removing whitespace, 2) making lowercase, 3) replacing single quotes and \_
            cleaned_prediction = prediction.strip()
            # Remove numbers followed by . or )
            cleaned_prediction = re.sub(r'\d+\.\s+|\d+\)\s+', '', cleaned_prediction)
            cleaned_prediction = cleaned_prediction.lower()
            cleaned_prediction = cleaned_prediction.replace("'", "")
            cleaned_prediction = cleaned_prediction.replace("\_", "_")

            if cleaned_prediction in class_set:
                patches[prediction] = cleaned_prediction
            # elif prediction.lower() in class_set:
            #     patches[prediction] = prediction.lower()
            elif ':' in prediction: # Account for GPT output of 'Category: X'
                split_pred = cleaned_prediction.split(': ')[-1].lower()
                if split_pred in class_set:
                    patches[prediction] = split_pred
                elif split_pred[-1] == '.' and split_pred[:-1] in class_set:
                    patches[prediction] = split_pred[:-1]
                else:
                    need_manual_input = True
            elif cleaned_prediction[-1] == '.' and cleaned_prediction[:-1] in class_set:  # Account for output ending in '.'
                if cleaned_prediction[:-1] in class_set:
                    patches[prediction] = cleaned_prediction[:-1]
                # else:
                #     need_manual_input = True
            # elif prediction.replace("'", "").lower() in class_set: # Account for single quotes around answer
            #     patches[prediction] = prediction.replace("'", "").lower()
            # elif prediction.replace("\_", "_").lower() in class_set:
            #     patches[prediction] = prediction.replace("\_", "_").lower()
            elif _mark_none(cleaned_prediction, class_list_flattened):
                patches[prediction] = "None"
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
        def get_column_values(row):
            return test_split_df[test_split_df['index'] == row['test_split_idx']][column_name].item()
        # Add labels from each column to the output_df
        if column_name not in output_df.columns:
            # test_set_ids = output_df['test_split_idx']
            # idx_location_dict = dict(zip(test_set_ids, [i for i in range(len(test_set_ids))]))
            # test_set_level_labels = test_split_df.iloc[test_set_ids][column_name]
            test_set_level_labels = output_df.apply(get_column_values, axis=1)
            output_df[column_name] = test_set_level_labels
            # output_df = output_df.merge(test_set_level_labels, left_on='test_split_idx', right_index=True)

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

def get_perplexities(outputs_df):
    '''
    Given outputs dataframe, obtain the perplexities column, clean, and output as an np.array
    '''
    perplexities = outputs_df['perplexity']
    temp = []
    for s in perplexities:
        s = re.sub(r"[\s\n]+", ' ', s)[1:-1].strip().split(' ')
        s = [float(p) for p in s]
        temp.append(s)
    perplexities = np.array(temp)

    assert len(perplexities) == len(outputs_df)
    return perplexities

def process(pickle_outputs_path,
            n_analyze=None,
            drop_content_filtered=False,
            data_dir=None):

    # Sometimes I forget to add the .pickle file
    if not pickle_outputs_path.endswith('outputs.pickle'):
        files = os.listdir(pickle_outputs_path)
        for file in files:
            if file.endswith('outputs.pickle'):
                pickle_outputs_path = os.path.join(pickle_outputs_path, file)
                break
        

    output_dir = os.path.dirname(pickle_outputs_path)
    if drop_content_filtered:
        save_dir = os.path.join(output_dir, 'drop_content_filtered')
        ensure_dir(save_dir)
    else:
        save_dir = output_dir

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
    
    output_df = _make_output_df(
        outputs_path=pickle_outputs_path)
    
    # Patch outputs using patches.json
    output_df = patch_dirty_outputs(
        output_df=output_df,
        class_set=set(label_dictionary.keys()),
        patches_path=patches_path,
        drop_content_filtered=drop_content_filtered)
        # gpt_response_type=gpt_response_type)

    # If drop_content_filtered, drop samples that were content filtered from analysis
    if drop_content_filtered:
        n_filtered = len(output_df[output_df['prediction'] == 'content_filtered'])
        output_df = output_df[output_df['prediction'] != 'content_filtered']

    # Add true labels and predictions to output_df
    output_df = map_labels(
        output_df=output_df,
        label_dictionary=label_dictionary
    )
    
    # Add labels from varying hierarchies
    try: 
        test_split_csv_path = os.path.join(output_dir, 'csvs', 'test_split.csv')
        test_split_df = read_file(test_split_csv_path)
    except: 
        test_split_csv_path = os.path.join(output_dir, 'csvs', 'val_split.csv')
        test_split_df = read_file(test_split_csv_path)
    column_names = ['category{}'.format(i) for i in range(4)]
    # Sneak in the filename as well
    column_names.append('filename')
    output_df = add_hierarchy_labels(
        output_df=output_df,
        test_split_df=test_split_df,
        column_names=column_names
    )
    
    # Create output save paths
    # If only analyzing on the first n_analyze samples, obtain those samples here
    output_df_save_path = os.path.join(save_dir, os.path.basename(pickle_outputs_path).replace('.pickle', '.csv'))
    if n_analyze is not None and n_analyze < len(output_df):
        informal_log("Analyzing only first {} / {} samples".format(n_analyze, len(output_df)))

        output_df = output_df.iloc[:n_analyze]

        output_df_save_path = os.path.join(
            save_dir, 
            '{}_{}.csv'.format(os.path.basename(output_df_save_path).split('.')[0], n_analyze)
        )
        metrics_save_path = os.path.join(save_dir, 'metrics_{}.json'.format(n_analyze))
    else:
        n_analyze = None
        metrics_save_path = os.path.join(save_dir, 'metrics.json')

    descriptions, labels, predictions, logits = get_output_arrays(
        output_df=output_df,
        class_set=set(label_dictionary.keys()),
        patches_path=patches_path)
        # gpt_response_type=gpt_response_type)
    
    # Get true labels
    labels = output_df['real_label'].to_list()
    predictions = output_df['real_prediction'].to_list()
    # Map labels and predictions from masked -> true classes
    # if os.path.exists(label_dictionary_path):
    #     # label_dictionary = read_file(label_dictionary_path)
    #     labels = [label_dictionary[label] for label in labels]
    #     predictions = [pred if pred not in label_dictionary else label_dictionary[pred] for pred in predictions]
    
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
    # if n_analyze is not None:
    #     metrics_save_path = os.path.join(save_dir, 'metrics_{}.json'.format(n_samples))
    # else:
    #     metrics_save_path = os.path.join(save_dir, 'metrics.json')
    metric_dict = calculate_metrics(
        labels=labels,
        predictions=predictions,
        class_list=class_list
        # metrics_save_path=metrics_save_path
    )
    # Add n_filtered to the metrics json
    if drop_content_filtered:
        metric_dict['n_content_filtered'] = n_filtered

    # Calculate contamination
    # if '[OMIT]' in pickle_outputs_path:
    #     contamination_word = '[OMIT]'
    # else:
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

    # Create save paths for cmat array and cmat display
    if n_analyze is not None:
        cmat_save_path = os.path.join(save_dir, 'cmat_{}.png'.format(
            n_analyze
        ))    
    else:
        cmat_save_path = os.path.join(save_dir, 'cmat.png')
        
    cmat_array_save_path = cmat_save_path.replace('.png', '.pickle')
    # Save cmat array
    write_file(cmat, cmat_array_save_path, overwrite=True)
    # Save confusion matrix display
    try:
        disp = metrics.ConfusionMatrixDisplay(
            cmat, 
            display_labels=cmat_labels)
        if len(cmat_labels) > 50:
            h = len(cmat_labels) * 4.8 / 20
            w = len(cmat_labels) * 6.4 / 20
        elif len(cmat_labels) > 20:
            h = len(cmat_labels) * 4.8 / 10
            w = len(cmat_labels) * 6.4 / 10
        else:
            h = 4.8
            w = 6.4

        fig, ax = plt.subplots(figsize=(w, h))
        disp.plot(ax=ax, xticks_rotation=80)
        plt.tight_layout()
        
        plt.savefig(cmat_save_path)
    except Exception as e:
        informal_log("Unable to make confusion matrix: {}".format(e), log_path)
        
    # If 'perplexity' is a column, save out the perplexities as an np.array
    if 'perplexity' in output_df.columns:
        perplexity_save_path = os.path.join(save_dir, 'perplexity.pickle')
        perplexities = get_perplexities(
            outputs_df=output_df
        )
        write_file(perplexities, perplexity_save_path, overwrite=True)
        
    write_file(output_df, output_df_save_path, overwrite=True)


if __name__ == "__main__":
    data_dir = None 
    n_analyze = None
    drop_content_filtered = False

    pickle_outputs_paths = [
        # GPT-4 Unbatched
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/50_10_40'
        # GPT-4-Turbo Unbatched
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4-1106-preview/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4-1106-preview/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4-1106-preview/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4-1106-preview/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40',
        # GPT-4V Unbatched
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4v_low_res/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4v_low_res/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4v_low_res/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40/',
        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4v_low_res/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40'

        # 'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/gpt-4v_low_res/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_0/shuffle_tags_None/shuffle_test_seed_0/50_10_40/'
        'saved_val/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/n_test_batch_None/min_tags_None/subset_n_tags_None_seed_None/fake_label_None/mask_label_[OMIT]/claude/claude-3-sonnet-20240229/query_prompt/sample_k_seed_0/shuffle_train_seed_None/shuffle_train_labels_seed_None/shuffle_class_list_None/shuffle_tags_None/shuffle_test_seed_0/50_10_40/claude_outputs.pickle'
    ]
    

    for path in pickle_outputs_paths:
        process(
            pickle_outputs_path=path,
            n_analyze=n_analyze,
            drop_content_filtered=drop_content_filtered,
            data_dir=data_dir
        )