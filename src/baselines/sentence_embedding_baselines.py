
from functools import partial
import numpy as np
import os, sys
import pandas as pd
import re
from scipy.spatial.distance import cdist
from sentence_transformers import SentenceTransformer
import sklearn.metrics as metrics
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm

sys.path.insert(0, 'src')
from utils import utils, gpt_utils, data_utils, baseline_utils, visualizations

"""
Helper functions for embedding list of strings
"""

def seed_string(seed):
    return 'random' if type(seed) == int and seed < 0 else seed

def openai_embed_list(string_list,
               openai_client,
               embedding_model,
               cache_path=None,
               save_frequency=100):
    '''
    Given a list of strings, embed them. Return list[np.array]

    Arg(s):
        string_list : list[str]
        embedding_model : str

    Returns:
        list[np.array]
    '''
    if cache_path is not None and os.path.exists(cache_path):
        cache = utils.read_file(cache_path)
    else:
        cache = {}
        
    embeddings = []
    # TODO: refactor because get_embedding already can take in a list
    for idx, string in enumerate(tqdm(string_list)):
        if string in cache:
            embedding = cache[string]
        else:
            embedding = gpt_utils.get_embedding(
                string=string,
                client=openai_client,
                embedding_model=embedding_model)
            embedding = np.array(embedding)
            cache[string] = embedding
        embeddings.append(embedding)
        if cache_path is not None and idx % save_frequency == 0:
            utils.write_file(cache, cache_path, overwrite=True, quiet=True)
    if cache_path is not None:
        utils.write_file(cache, cache_path, overwrite=True)
        
    return embeddings
    
def sbert_embed_list(string_list,
                     embedding_model,
                     cache_path=None,
                     save_frequency=100):
    '''
    Use Sentence-BERT model to embed list of strings

    Returns:
        list[np.array]
    '''

    if cache_path is not None and os.path.exists(cache_path):
        cache = utils.read_file(cache_path)
    else:
        cache = {}

    embeddings = embedding_model.encode(string_list)

    return embeddings

def embed_labels(labels,
                 model_or_client,
                 embedding_model_name,
                 prompt=None,
                 cache_path=None,
                 debug=False):
    '''
    Given a list of labels, replace '_' with ' ' and embed them. Return list[np.array]

    Arg(s):
        labels : list[str]
        embedding_model : str

    Returns:
        list[np.array]
    '''
    if prompt is None:
        prompt = ''

    if debug:
        labels = labels[:10]
        
    labels = [prompt + label.replace('_', ' ') for label in labels]
        
    if embedding_model_name == 'text-embedding-ada-002':
        openai_client = model_or_client
        label_embeddings = openai_embed_list(
            string_list=labels,
            openai_client=openai_client,
            embedding_model=embedding_model_name,
            cache_path=cache_path)
    
    elif embedding_model_name == 'all-MiniLM-L6-v2':
        embedding_model = model_or_client
        label_embeddings = sbert_embed_list(
            string_list=labels,
            embedding_model=embedding_model,
            cache_path=None)

    else:
        raise ValueError("Embedding model {} not supported".format(embedding_model_name))
    return label_embeddings, labels

def embed_texts(text_descriptions,
                model_or_client,
                embedding_model_name,
                cache_path=None,
                prompt=None,
                debug=False):
    '''
    Given a list of text descriptions and embed them. Return list[np.array]

    Arg(s):
        text_descriptions : list[str]
        embedding_model : str

    Returns:
        list[np.array]
    '''

    # if debug:
    #     text_descriptions = text_descriptions[:10]
        
    if prompt is not None:
        text_descriptions = [prompt + text_description for text_description in text_descriptions]

    if embedding_model_name == 'text-embedding-ada-002':
        openai_client = model_or_client
        text_embeddings = openai_embed_list(
            string_list=text_descriptions,
            openai_client=openai_client,
            embedding_model=embedding_model_name,
            cache_path=cache_path)
    elif embedding_model_name == 'all-MiniLM-L6-v2':
        embedding_model = model_or_client
        text_embeddings = sbert_embed_list(
            string_list=text_descriptions,
            embedding_model=embedding_model,
            cache_path=None)
    else:
        raise ValueError("Embedding model {} not supported".format(embedding_model_name))
    
    return text_embeddings, text_descriptions

"""
Functions for zero-shot classification baselines
"""
def zero_shot_classification(text_descriptions,
                             labels,
                             model_or_client,
                             embedding_model_name,
                             descriptions_prompt=None,
                             labels_prompt=None,
                             embedding_cache_path=None,
                             save_dir=None,
                             overwrite=False,
                             debug=False):
    if save_dir is not None:
        label_embeddings_save_path = os.path.join(save_dir, 'label_embeddings.pickle')
        text_embeddings_save_path = os.path.join(save_dir, 'text_embeddings.pickle')
        if os.path.exists(label_embeddings_save_path) and not overwrite:
            label_embeddings, prompted_labels = utils.read_file(label_embeddings_save_path)
            utils.informal_log("Read label embeddings from {}".format(label_embeddings_save_path))
        else:
            utils.informal_log("Embedding labels...")
            label_embeddings, prompted_labels = embed_labels(
                labels=labels,
                model_or_client=model_or_client,
                embedding_model_name=embedding_model_name,
                prompt=labels_prompt,
                cache_path=embedding_cache_path,
                debug=debug)
            utils.write_file((label_embeddings, prompted_labels), label_embeddings_save_path, overwrite=True)

        if os.path.exists(text_embeddings_save_path) and not overwrite:
            text_embeddings, text_descriptions = utils.read_file(text_embeddings_save_path)
            utils.informal_log("Read text embeddings from {}".format(text_embeddings_save_path))
        else:
            utils.informal_log("Embedding text descriptions...")
            text_embeddings, text_descriptions = embed_texts(
                text_descriptions=text_descriptions,
                model_or_client=model_or_client,
                embedding_model_name=embedding_model_name,
                prompt=descriptions_prompt,
                cache_path=embedding_cache_path,
                debug=debug)
            utils.write_file((text_embeddings, text_descriptions), text_embeddings_save_path, overwrite=True)
    else:
        utils.informal_log("Embedding labels...")
        label_embeddings, prompted_labels = embed_labels(
            labels=labels,
            model_or_client=model_or_client,
            embedding_model_name=embedding_model_name,
            prompt=labels_prompt,
            cache_path=embedding_cache_path,
            debug=debug)
        
        utils.informal_log("Embedding text descriptions...")
        text_embeddings, text_descriptions = embed_texts(
            text_descriptions=text_descriptions,
            model_or_client=model_or_client,
            embedding_model_name=embedding_model_name,
            prompt=descriptions_prompt,
            cache_path=embedding_cache_path,
            debug=debug)

    assert len(text_embeddings) == len(text_descriptions)

    # Calculate similarities to obtain predictions
    similarities = 1 - cdist(text_embeddings, label_embeddings, metric='cosine')
    predictions = np.argmax(similarities, axis=1)

    predicted_labels = [labels[prediction_idx] for prediction_idx in predictions]
    # Make a dataframe of samples, predicted labels, and similarity measures
    df = pd.DataFrame({
        'text descriptions': text_descriptions,
        'predicted labels': [prompted_labels[prediction_idx] for prediction_idx in predictions],
        'similarities': np.max(similarities, axis=1)
    })
    
    return predicted_labels, df
        
def zero_shot_baseline(gpt_outputs_csv_path,
                       model_or_client,
                       embedding_model_name,
                       descriptions_prompt=None,
                       labels_prompt=None,
                       embedding_cache_path=None,
                       drop_omit=False,
                       debug=False):
    '''
    Calls zero_shot_classification() and saves results
    '''
    params_string = 'drop_omit_{}'.format(drop_omit)
    save_dir = os.path.join(
        os.path.dirname(gpt_outputs_csv_path), 
        'zero_shot_baseline', 
        embedding_model_name,
        classifier_mode,
        params_string)
    
    if debug:
        save_dir = os.path.join('debug', save_dir)
    utils.ensure_dir(save_dir)
    
    label_dictionary_path = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'label_dictionary.json')
    
    # Get text descriptions
    gpt_outputs_df = utils.read_file(gpt_outputs_csv_path)
    text_descriptions = gpt_outputs_df['description'].to_list()

    # Get true labels
    true_labels = gpt_outputs_df['real_label'].to_list()
    if debug:
        true_labels = true_labels[:10]

    if drop_omit:
        text_descriptions = [data_utils._replace_or_drop_word(word='[OMIT]', description=description, mask_string=None, mode='drop') for description in text_descriptions]
    
    # Get unique labels
    label_dictionary = utils.read_file(label_dictionary_path)
    unique_labels = list(label_dictionary.values())

    predicted_labels, similarities_df = zero_shot_classification(
        text_descriptions=text_descriptions,
        labels=unique_labels,
        model_or_client=model_or_client,
        embedding_model_name=embedding_model_name,
        descriptions_prompt=descriptions_prompt,
        labels_prompt=labels_prompt,
        embedding_cache_path=embedding_cache_path,
        save_dir=save_dir, 
        overwrite=True,
        debug=debug)

    assert len(true_labels) == len(predicted_labels)
    
    if save_dir is not None:
        utils.write_file(similarities_df, os.path.join(save_dir, 'similarities.csv'), overwrite=True)

    # Calculate metrics
    
    accuracy = metrics.accuracy_score(true_labels, predicted_labels)
    metrics_dict = {
        'n_samples': len(predicted_labels),
        'accuracy': accuracy
    }
    utils.informal_log(metrics_dict)
    utils.write_file(metrics_dict, os.path.join(save_dir, 'metrics.json'), overwrite=True)

    
"""
Functions for k-shot classification baselines
"""
def set_params(classifier_mode,
               classifier_settings):
    '''
    Given classifier mode and user defined settings, set parameters. If keys are missing, use defaults


    '''
    assert classifier_mode in baseline_utils.CLASSIFIER_DEFAULTS.keys()
    defaults = baseline_utils.CLASSIFIER_DEFAULTS[classifier_mode]
    settings = {}
    for key in defaults.keys():
        # if key == 'random_state_seed':
        #     classifier_settings['random_state'] = np.random.RandomState(random_state_seed)
        if key in classifier_settings:
            settings[key] = classifier_settings[key]
            if key == 'random_state_seed':
                settings['random_state'] = np.random.RandomState(classifier_settings[key])
                
        else:
            settings[key] = defaults[key]
            if key == 'random_state_seed':
                settings['random_state'] == np.random.RandomState(defaults[key])
                
    return settings

def classify_fn(classifier,
                test_features):
    return classifier.predict(test_features)

def k_shot_classification(train_texts,
                          train_labels,
                          test_texts,
                          model_or_client,
                          # Embedding Parameters
                          embedding_model_name='text-embedding-ada-002',
                          cache_path=None,
                          prompt=None,
                          # Classifier settings
                          classifier_mode='knn',
                          # default settings
                          classifier_settings=baseline_utils.CLASSIFIER_DEFAULTS['knn'],
                          log_path=None,
                          debug=False):
    '''
    Given training texts and labels, get embeddings and fit a KNN classifier. Run on test embeddings and return test classification

    Arg(s):
        train_embeddings : list[str]
            each element is text for 1 sample
        train_labels : list[str]
            Same length as train_embeddings
        test_embeddings : list[str]
            each element is text for 1 sample

    Returns:
        test_predictionss : list[list[str]] 
            outer list for each trial
    '''

    # Embed training text
    train_embeddings, train_texts = embed_texts(
        text_descriptions=train_texts,
        model_or_client=model_or_client,
        embedding_model_name=embedding_model_name,
        cache_path=cache_path,
        prompt=prompt,
        debug=debug)

    # Embed testing text
    test_embeddings, test_texts = embed_texts(
        model_or_client=model_or_client,
        text_descriptions=test_texts,
        embedding_model_name=embedding_model_name,
        cache_path=cache_path,
        prompt=prompt,
        debug=debug)
    if classifier_mode == 'knn':
        classifier = KNeighborsClassifier(
            n_neighbors=classifier_settings['n_neighbors'],
            weights=classifier_settings['weights'],
            metric=classifier_settings['distance_metric'])

        classifier.fit(
            X=train_embeddings,
            y=train_labels)

        test_predictions = classifier.predict(test_embeddings)
        # Wrap test_predictions in list
        test_predictionss = [test_predictions]
        if classifier_settings['return_neighbors']:
            neighbor_distances, neighbor_idxs = classifier.kneighbors(X=test_embeddings)
            return test_predictionss, neighbor_distances, neighbor_idxs
        else:
            return test_predictionss, None, None
        
    elif classifier_mode == 'mlp':
        test_predictionss = baseline_utils.MLP_trials(
            train_features=train_embeddings,
            train_labels=train_labels,
            test_features=test_embeddings,
            classify_fn=classify_fn,
            log_path=log_path,
            **classifier_settings
            # test_labels=test_labels,
        )
        return test_predictionss

# def KNN_classification(train_texts,
#                        train_labels,
#                        test_texts,
#                        openai_client,
#                        # Embedding Parameters
#                        embedding_model='text-embedding-ada-002',
#                        cache_path=None,
#                        prompt=None,
#                        # KNN default settings
#                        n_neighbors=5,
#                        weights='uniform',
#                        distance_metric='minkowski',
#                        return_neighbors=False,
#                        debug=False):
#     '''
#     Given training texts and labels, get embeddings and fit a KNN classifier. Run on test embeddings and return test classification

#     Arg(s):
#         train_embeddings : list[str]
#             each element is text for 1 sample
#         train_labels : list[str]
#             Same length as train_embeddings
#         test_embeddings : list[str]
#             each element is text for 1 sample
#         n_neighbors : int
#             Parameter for KNN
#         weights : str
#             Parameter for KNN
#         distance_metric : str or callable
#             metric parameter in KNeighborsClassifier

#     Returns:
#         test_labels : list[str]
#     '''

#     # Embed training text
#     train_embeddings, train_texts = embed_texts(
#         text_descriptions=train_texts,
#         openai_client=openai_client,
#         embedding_model=embedding_model,
#         cache_path=cache_path,
#         prompt=prompt,
#         debug=debug)

#     # Embed testing text
#     test_embeddings, test_texts = embed_texts(
#         openai_client=openai_client,
#         text_descriptions=test_texts,
#         embedding_model=embedding_model,
#         cache_path=cache_path,
#         prompt=prompt,
#         debug=debug)
    
#     classifier = KNeighborsClassifier(
#         n_neighbors=n_neighbors,
#         weights=weights,
#         metric=distance_metric)

#     classifier.fit(
#         X=train_embeddings,
#         y=train_labels)

#     test_predictions = classifier.predict(test_embeddings)
#     if return_neighbors:
#         neighbor_distances, neighbor_idxs = classifier.kneighbors(X=test_embeddings)
#         return test_predictions, neighbor_distances, neighbor_idxs
#     else:
#         return test_predictions, None, None
    
def cherry_pick_train(k_shot_train_df,
                      train_pool,
                      test_class_name_column,
                      positive_test_class,
                      test_classes,
                      hierarchy_df,
                      positive_l3_classes,
                    #   selection_class,
                      n_train,
                      k_shot,  # number of training samples in original experiment
                      select_train_seed):
    '''
    Arg(s):
        train_pool : pd.DataFrame
        category_name : str
        k : int
        select_train_seed int or None
            >=0 sets seed, <0 is random seed, None is no shuffle
    
    Returns:
        dict[l3_class : {
            'positive': pd.DataFrame,
            'negative': pd.DataFrame
        }]
    '''
    # Set RNG
    if select_train_seed >= 0:
        rng = np.random.RandomState(select_train_seed)
    else:
        rng = np.random.RandomState(None)
    '''
    Obtain negative samples dataframe
    '''
    # Remove elements from k_shot_train_df from train_pool
    train_pool = pd.concat([train_pool, k_shot_train_df]).drop_duplicates(keep=False)
    # remove positive_test_class from unique_classes
    negative_test_classes = test_classes.copy()
    negative_test_classes.remove(positive_test_class)
    negative_samples = []
    for class_name in negative_test_classes:
        if n_train > k_shot: # Use all of k-shot samples + supplement from training pool
            class_samples = []
            k_shot_class_samples = k_shot_train_df[k_shot_train_df[test_class_name_column] == class_name]
            class_samples.append(k_shot_class_samples)
            pool = train_pool[train_pool[test_class_name_column] == class_name]
            # Supplement rest of the n_train samples from pool
            if n_train - k_shot > len(pool):
                utils.informal_log("Not enough samples for {} class, selecting all {} samples from train pool".format(
                    class_name, len(pool)
                ))
            n_select = min(n_train - k_shot, len(pool))
                           
            class_samples.append(pool.sample(n=n_select, random_state=rng))
            class_samples = pd.concat(class_samples)
        else:
            k_shot_class_samples = k_shot_train_df[k_shot_train_df[test_class_name_column] == class_name]
            class_samples = k_shot_class_samples.sample(n=n_train, random_state=rng)
        negative_samples.append(class_samples)

    negative_samples = pd.concat(negative_samples)

    '''
    Obtain positive samples for each L3 class in positive_test_class
    '''
    splits_dict = {}
    k_shot_positive_samples = k_shot_train_df[k_shot_train_df[test_class_name_column] == positive_test_class]
    for l3_class in positive_l3_classes:
        # First check if this class has samples in k_shot_train_df
        positive_samples = [k_shot_positive_samples[k_shot_positive_samples['category3'] == l3_class]]
        n_positive_samples = len(positive_samples[0])
        # If not enough samples, add from pool
        if n_positive_samples < n_train:
            positive_pool = train_pool[train_pool['category3'] == l3_class]
            positive_samples.append(positive_pool.sample(
                n=n_train - n_positive_samples,
                random_state=rng
            ))
            # Turn list[pd.Dataframe] -> pd.DataFrame
            positive_samples = pd.concat(positive_samples)
        # If too many samples, sample n_train amount
        elif n_positive_samples > n_train:
            positive_samples = positive_samples[0].sample(n=n_train, random_state=rng)
        
        assert len(positive_samples) == n_train
        splits_dict[l3_class] = {
            'positive': positive_samples,
            'negative': negative_samples
        }

    return splits_dict

# TODO: adapt method to be compatible with k_shot_classification() function
def cherry_pick_baseline(gpt_outputs_csv_path,
                    class_name_column,
                    openai_client,
                    # Cherry picking training samples params
                    n_train,
                    select_train_seed,
                    text_column='tags',
                    embedding_model='text-embedding-ada-002',
                    descriptions_prompt=None,
                    embedding_cache_path=None,
                    drop_omit=False,
                    shuffle_train_seed=None,
                    # KNN parameters
                    n_neighbors=5,
                    weights='uniform',
                    distance_metric='minkowski',
                    return_neighbors=False,
                    debug=False):
    params_string = os.path.join('{}_neighbors-drop_omit_{}-weights_{}-dist_{}/select_train_seed_{}-shuffle_train_{}').format(
        n_neighbors, drop_omit, weights, distance_metric, seed_string(select_train_seed), seed_string(shuffle_train_seed)
    )
    if descriptions_prompt is None:
        params_string += '-prompt_None'
    
    save_dir = os.path.join(
        os.path.dirname(gpt_outputs_csv_path), 
        'k_shot_baseline', 
        embedding_model,
        'cherry_pick_{}'.format(n_train),
        params_string)
    
    # Check if post-processing has already been done
    if os.path.exists(os.path.join(save_dir, 'metrics.json')):
        raise ValueError("Looks like directory {} has already been post-processed. If you wish to overwrite results, remove file 'metrics.json'. Otherwise provide new save directory.".format(
            save_dir
        ))

    log_path = os.path.join(save_dir, 'log.txt')
    if debug:
        save_dir = os.path.join('debug', save_dir)
    utils.ensure_dir(save_dir)

    # Get train CSV
    train_csv_path = data_utils.get_train_csv_path(gpt_outputs_csv_path)
    train_df = utils.read_file(train_csv_path)
    # Get train pool
    train_pool_csv_path = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'csvs', 'train_split.csv')
    train_pool_df = utils.read_file(train_pool_csv_path)

    # Get list of positive test classes
    hierarchy_path = 'data/imagenet_captions/clean_filter_lang/imagenet_captions_hierarchy_12_19_2023.csv'
    hierarchy_df = utils.read_file(hierarchy_path)

    # Load test DF
    gpt_outputs_df = utils.read_file(gpt_outputs_csv_path)
    test_df = gpt_outputs_df.fillna('')
    if debug:
        test_df = test_df.iloc[:10]

    # For each class in the class_name_column hierarchy, obtain the train/test splits for the L3 level
    # Fit KNN classifier & test
    unique_test_classes = list(sorted(list(hierarchy_df[class_name_column].unique())))
    n_test_classes = len(unique_test_classes)
    # Initialize lists for test labels and predictions
    test_labels = []
    test_predictions = []

    for test_class_idx, test_class in enumerate(unique_test_classes):
        utils.informal_log("Subset {}/{}: {}".format(test_class_idx + 1, n_test_classes, test_class), log_path)
        positive_l3_classes = list(sorted(list(hierarchy_df[hierarchy_df[class_name_column] == test_class]['category3'].unique())))

        # Get train/test split for each L3 sub-class in this class
        splits_dict = cherry_pick_train(
            k_shot_train_df=train_df,
            train_pool=train_pool_df,
            test_class_name_column=class_name_column,
            positive_test_class=test_class,
            test_classes=unique_test_classes,
            hierarchy_df=hierarchy_df,
            positive_l3_classes=positive_l3_classes,
            n_train=n_train,
            k_shot=3,  # k of original 
            select_train_seed=select_train_seed
        )

        for l3_class in positive_l3_classes:
            # Get subset of test set that corresponds with these l3 classes
            test_subset_df = test_df[test_df['category3'] == l3_class]
            # Extract text and labels
            test_subset_texts = test_subset_df['description'].to_list()
            test_subset_labels = test_subset_df[class_name_column].to_list()

            dfs_dict = splits_dict[l3_class]
            positive_train_df = dfs_dict['positive']
            negative_train_df = dfs_dict['negative']
            train_subset_df = pd.concat([positive_train_df, negative_train_df])

            # Shuffle training samples
            if shuffle_train_seed is not None:
                if shuffle_train_seed < 0:
                    rng = np.random.RandomState(None)
                else:
                    rng = np.random.RandomState(shuffle_train_seed)
                train_subset_df = train_subset_df.sample(n=len(train_subset_df), random_state=rng)

            # Extract text and labels
            train_subset_texts = train_subset_df[text_column].to_list()
            train_subset_labels = train_subset_df[class_name_column].to_list()
            # Get train text, train label, test text, test label
            # drop omit from tests and trains, but also will need to borrow the masking class name logic from gpt_few_shot
            if drop_omit:
                train_subset_texts = [data_utils._replace_or_drop_word(word='[OMIT]', description=str(description), mask_string=None, mode='drop') for description in train_subset_texts]
                test_subset_texts = [data_utils._replace_or_drop_word(word='[OMIT]', description=str(description), mask_string=None, mode='drop') for description in test_subset_texts]

            # Use KNN_classification to get test_predictions
            subset_KNN_output = KNN_classification(
                train_texts=train_subset_texts,
                train_labels=train_subset_labels,
                test_texts=test_subset_texts,
                openai_client=openai_client,
                embedding_model=embedding_model,
                cache_path=embedding_cache_path,
                prompt=descriptions_prompt,
                # KNN parameters
                n_neighbors=n_neighbors,
                weights=weights,
                distance_metric=distance_metric,
                return_neighbors=return_neighbors,
                debug=debug)
            
            if return_neighbors:
                test_subset_predictions, neighbor_distances, neighbor_idxs = subset_KNN_output
            else:
                test_subset_predictions, _, _ = subset_KNN_output
            
            # Add predictions and labels to lists
            test_labels += test_subset_labels
            test_predictions += list(test_subset_predictions)
    assert len(test_labels) == len(test_df)
    assert len(test_predictions) == len(test_df)

    # Calculate Accuracy
    accuracy = metrics.accuracy_score(test_labels, test_predictions)
    metrics_dict = {
        'n_samples': len(test_predictions),
        'accuracy': accuracy
    }
    for k, v in metrics_dict.items():
        utils.informal_log('{} : {}'.format(k ,v))

    # Add prompt and predictions to df
    if descriptions_prompt is not None:
        gpt_outputs_df['description'] = gpt_outputs_df['description'].apply(
            lambda x: descriptions_prompt + x
        )
    gpt_outputs_df['baseline_prediction'] = test_predictions
    utils.write_file(gpt_outputs_df, os.path.join(save_dir, 'baseline_outputs.csv'), overwrite=True)
    
    utils.informal_log(metrics_dict)
    utils.write_file(metrics_dict, os.path.join(save_dir, 'metrics.json'), overwrite=True)
    
    # Create a confusion matrix
    # Get unique class list
    class_list_path = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'classes.txt')
    if os.path.exists(class_list_path):
        class_list = utils.read_file(class_list_path)
    else: 
        class_list = sorted(set(test_labels))

    cmat_labels = sorted(list(class_list))
    cmat = metrics.confusion_matrix(
        test_labels,
        test_predictions,
        labels=cmat_labels)
    
    cmat_save_path = os.path.join(save_dir, 'cmat.png')
    visualizations.confusion_matrix(
        cmat=cmat,
        cmat_labels=cmat_labels,
        save_path=cmat_save_path,
        show=False
    )
    
    if return_neighbors:
        utils.write_file(neighbor_distances, os.path.join(save_dir, 'neighbor_distances.pickle'), overwrite=True)
        utils.write_file(neighbor_idxs, os.path.join(save_dir, 'neighbor_idxs.pickle'), overwrite=True)

    return
                           

def k_shot_baseline(gpt_outputs_csv_path,
                    class_name_column,
                    model_or_client,
                    text_column='tags',
                    embedding_model_name='text-embedding-ada-002',
                    descriptions_prompt=None,
                    embedding_cache_path=None,
                    drop_omit=False,
                    shuffle_train_seed=None,
                    classifier_mode='knn',
                    classifier_settings=baseline_utils.CLASSIFIER_DEFAULTS['knn'],
                    # log_path=None,
                    debug=False):
    '''
    Calls KNN_classification() and saves results

    Arg(s):
        shuffle_train_seed : int or None
            Seed for shuffling tags. >=0 sets seed, <0 is random seed, None is no shuffle
    '''
    classifier_settings = set_params(
        classifier_mode=classifier_mode,
        classifier_settings=classifier_settings
    )

    params_string = ''
    for key, val in classifier_settings.items():
        if key != 'random_state':
            params_string += '{}_{}-'.format(key, val)

    # Remove last '-'
    params_string = params_string[:-1]
    if descriptions_prompt is None:
        params_string += '-prompt_None'
    
    save_dir = os.path.join(
        os.path.dirname(gpt_outputs_csv_path), 
        'k_shot_baseline', 
        embedding_model_name,
        classifier_mode,
        params_string)

    if debug:
        save_dir = os.path.join('debug', save_dir)
    utils.ensure_dir(save_dir)
    log_path = utils.make_log_path(save_dir)
    
    train_csv_path = data_utils.get_train_csv_path(gpt_outputs_csv_path)
    
    # Load training DF and get training samples and labels
    train_df = utils.read_file(train_csv_path)
    train_df = train_df.fillna('')
    train_texts = train_df[text_column].to_list()
    train_labels = train_df[class_name_column].to_list()

    # Shuffle training data
    if shuffle_train_seed is not None:
        if shuffle_train_seed < 0:
            rng = np.random.RandomState(None)
        else:
            rng = np.random.RandomState(shuffle_train_seed)
        training_pairs = list(zip(train_texts, train_labels))
        rng.shuffle(training_pairs)
        training_pairs = list(zip(*training_pairs))
        train_texts = list(training_pairs[0])
        train_labels = list(training_pairs[1])
        

    # Load testing DF and get testing samples and labels
    gpt_outputs_df = utils.read_file(gpt_outputs_csv_path)
    gpt_outputs_df = gpt_outputs_df.fillna('')

    if debug:
        gpt_outputs_df = gpt_outputs_df[:10]
    test_texts = gpt_outputs_df['description'].to_list()
    test_labels = gpt_outputs_df['real_label'].to_list()

    # if debug:
    #     train_texts = train_texts[:10]
    #     train_labels = train_labels[:10]
    #     test_texts = test_texts[:10]
    #     test_labels = test_labels[:10]
        
    # Get unique class list
    class_list_path = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'classes.txt')
    if os.path.exists(class_list_path):
        class_list = utils.read_file(class_list_path)
    else: 
        class_list = sorted(set(train_labels))

    if drop_omit:
        train_texts = [data_utils._replace_or_drop_word(word='[OMIT]', description=str(description), mask_string=None, mode='drop') for description in train_texts]
        test_texts = [data_utils._replace_or_drop_word(word='[OMIT]', description=str(description), mask_string=None, mode='drop') for description in test_texts]

    # Get test predictions
    # KNN_output = KNN_classification(
    #     train_texts=train_texts,
    #     train_labels=train_labels,
    #     test_texts=test_texts,
    #     openai_client=openai_client,
    #     embedding_model=embedding_model,
    #     cache_path=embedding_cache_path,
    #     prompt=descriptions_prompt,
    #     # KNN parameters
    #     n_neighbors=n_neighbors,
    #     weights=weights,
    #     distance_metric=distance_metric,
    #     return_neighbors=return_neighbors,
    #     debug=debug)

    classification_output = k_shot_classification(
        train_texts=train_texts,
        train_labels=train_labels,
        test_texts=test_texts,
        # Embedding Parameters
        model_or_client=model_or_client,
        embedding_model_name=embedding_model_name,
        cache_path=embedding_cache_path,
        prompt=descriptions_prompt,
        # Classifier settings
        classifier_mode=classifier_mode,
        classifier_settings=classifier_settings,
        log_path=log_path,
        debug=debug
    )
    if classifier_mode == 'knn':
        if classifier_settings['return_neighbors']:
            test_predictionss, neighbor_distances, neighbor_idxs = classification_output
        else:
            test_predictionss, _, _ = classification_output
        test_predictions = test_predictionss[0]

        # Calculate Accuracy
        accuracy = metrics.accuracy_score(test_labels, test_predictions)
        metrics_dict = {
            'n_samples': len(test_predictions),
            'accuracy': accuracy
        }

        # Add prompt and predictions to df
        if descriptions_prompt is not None:
            gpt_outputs_df['description'] = gpt_outputs_df['description'].apply(
                lambda x: descriptions_prompt + x
            )
        gpt_outputs_df['baseline_prediction'] = test_predictions
        
        # Create a confusion matrix
        cmat_labels = sorted(list(class_list))
        cmat = metrics.confusion_matrix(
            test_labels,
            test_predictions,
            labels=cmat_labels)
        
        cmat_save_path = os.path.join(save_dir, 'cmat.png')
        visualizations.confusion_matrix(
            cmat=cmat,
            cmat_labels=cmat_labels,
            save_path=cmat_save_path,
            show=False
        )
        
        if classifier_settings['return_neighbors']:
            utils.write_file(neighbor_distances, os.path.join(save_dir, 'neighbor_distances.pickle'), overwrite=True)
            utils.write_file(neighbor_idxs, os.path.join(save_dir, 'neighbor_idxs.pickle'), overwrite=True)

    elif classifier_mode == 'mlp':
        test_predictionss = classification_output
        accuracies = []
        n_samples = len(test_predictionss[0])
        metrics_summary = {
            'trial': [],
            'accuracy': [],
            'n_samples': []
        }
        # Get accuracy for each trial
        for idx, test_predictions in enumerate(test_predictionss):
            accuracy = metrics.accuracy_score(test_labels, test_predictions)
            accuracies.append(accuracy)
            gpt_outputs_df['baseline_{}_prediction'.format(idx+1)] = test_predictions
            metrics_summary['trial'].append(idx+1)
            metrics_summary['accuracy'].append(accuracy)
            metrics_summary['n_samples'].append(len(test_predictions))

        metrics_dict = {
            'n_samples': n_samples,
            'n_trials': len(test_predictionss),
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies)
        }

        # Save metrics summary
        metrics_summary = pd.DataFrame(metrics_summary)
        metrics_summary_save_path = os.path.join(save_dir, '{}_summary.csv'.format(classifier_settings['n_trials']))
        utils.write_file(metrics_summary, metrics_summary_save_path)

    
    # Save metrics & outputs_df
    utils.informal_log(metrics_dict)
    metrics_save_path = os.path.join(save_dir, 'metrics.json')
    outputs_csv_save_path = os.path.join(save_dir, 'baseline_outputs.csv')
    
    utils.write_file(metrics_dict, metrics_save_path, overwrite=True)
    
    utils.write_file(gpt_outputs_df, outputs_csv_save_path, overwrite=True)
    

if __name__ == "__main__":
    region = 'australia-east'  
    text_column = 'tags'
    
    # Obtain embedding model based on embedding model name
    embedding_model_name = 'text-embedding-ada-002' # ['text-embedding-ada-002', 'all-MiniLM-L6-v2']
    if embedding_model_name == 'text-embedding-ada-002':
        model_or_client = gpt_utils.authenticate(
                azure=True,
                region=region
            )
    elif embedding_model_name == 'all-MiniLM-L6-v2':
        model_or_client = SentenceTransformer(embedding_model_name)

    embedding_cache_path_template = os.path.join('baselines', embedding_model_name, 'cache', 'category{}_embedding_cache.pickle')
    # descriptions_prompt = 'An image can be described by these tags: '
    descriptions_prompt = None
    debug = False

    # Modifiable parameters
    labels_prompt = 'This is a(n) '  # Zero shot classification

    # K-shot parameters
    classifier_mode = 'mlp'
    if classifier_mode == 'knn':
        classifier_settings = {
            'n_neighbors': 3,
            'weights': 'uniform',
            'return_neighbors': False,
            'distance_metric': 'minkowski'
        }
    elif classifier_mode == 'mlp':
        classifier_settings = {
            'max_iter': 3000,
            'lr': [0.5, 0.1, 0.05, 0.01, 0.001],
            'random_state_seed': 54879452,
            'n_trials': 10
        }
    drop_omit = True
    shuffle_train_seed = None

    baseline_mode = 'k-shot' # ['0-shot', 'k-shot']
    assert baseline_mode in ['0-shot', 'k-shot']
    
    gpt_output_dirs = [
        # 3 shot real labels
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',   
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/'
        # 3 shot fake labels
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40',
        'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/'
    ]

    for idx, dir in enumerate(gpt_output_dirs):
        gpt_outputs_csv_path = os.path.join(dir, 'gpt_outputs.csv')
        class_name_column = re.search(r'category\d+', dir).group(0)
        category_idx = int(class_name_column.split('category')[1])
        embedding_cache_path = embedding_cache_path_template.format(category_idx)
        
        # class_name_column = 'category{}'.format(category_idxs[idx])

        if baseline_mode == '0-shot':
            zero_shot_baseline(
                gpt_outputs_csv_path=gpt_outputs_csv_path,
                model_or_client=model_or_client,
                embedding_model_name=embedding_model_name,
                descriptions_prompt=descriptions_prompt,
                labels_prompt=labels_prompt,
                embedding_cache_path=embedding_cache_path,
                drop_omit=drop_omit,
                debug=debug)
        elif baseline_mode == 'k-shot':
            k_shot_baseline(
                gpt_outputs_csv_path=gpt_outputs_csv_path,
                class_name_column=class_name_column,
                text_column=text_column,
                model_or_client=model_or_client,
                embedding_model_name=embedding_model_name,
                descriptions_prompt=descriptions_prompt,
                embedding_cache_path=embedding_cache_path,
                drop_omit=drop_omit,
                shuffle_train_seed=shuffle_train_seed,
                # Classification parameters
                classifier_mode=classifier_mode,
                classifier_settings=classifier_settings,
                debug=debug)