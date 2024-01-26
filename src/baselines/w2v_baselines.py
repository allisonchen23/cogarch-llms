import argparse
from collections import Counter
from functools import partial
from gensim.models import KeyedVectors
import gensim.downloader
import numpy as np
from nltk.tokenize import RegexpTokenizer
import os, sys
import pandas as pd
import re
import string
import sklearn.metrics as metrics
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from tqdm import tqdm

sys.path.insert(0, 'src')
from utils import utils, gpt_utils, data_utils
from utils import baseline_utils

# CLASSIFIER_DEFAULTS = {
#     'knn': {
#         'n_neighbors': 5,
#         'weights': 'uniform',
#         'distance_metric': 'minkowski',
#         'return_neighbors': True
#     },
#     'mlp': {
#         'max_iter': 3000,
#         'lr': [0.5, 0.1, 0.05, 0.01, 0.001, 1e-4],
#         'random_state_seed': 54879452,
#         'n_trials': 10

#     }
# }
'''
Helper Functions
'''

def tokenize_tags(s_list,
             separate_words=False):
    '''
    Tokenize each string based on commas. If separate_words is True, also tokenize based on spaces

    Arg(s):
        s_list : list[str]
        separate_words : bool

    Returns:
        list[list[str]]
    '''
    punctuation = list(string.punctuation)
    if separate_words: 
        # Remove all punctuation
        s_list = [s.translate(str.maketrans('', '', ''.join(punctuation))) for s in s_list]
        # Create tokenizer to separate based on any white space
        tokenizer = RegexpTokenizer(r'\s+', gaps=True)
    else:
        # Remove all punctuation except commas
        punctuation.remove(',')
        s_list = [s.translate(str.maketrans('', '', ''.join(punctuation))) for s in s_list]
        # Create tokenizer to separate based on commas
        tokenizer = RegexpTokenizer(r',\s+', gaps=True)
    
    # Tokenize (aka separate words)
    tokenized_list = [tokenizer.tokenize(s) for s in s_list]

    return tokenized_list

def get_word_vectors(embedding_model,
                     pretrained_corpus=None,
                     save_dir=None):
    '''
    Given embedding model name and corpus name, return word_vectors associated

    Arg(s):
        embedding_model : str
        pretrained_corpus : str or None 

    Returns:
        word_vectors : gensim.models.keyedvectors.KeyedVectors
    '''
    available_models = ['word2vec', 'glove', 'conceptnet-numberbatch']
    
    # Get corpus name
    assert embedding_model in available_models, "embedding_model {} not supported. Try one of {}".format(embedding_model, available_models)
    if pretrained_corpus is None:
        if embedding_model == 'word2vec':
            pretrained_corpus = 'word2vec-google-news-300'
        elif embedding_model == 'glove':
            pretrained_corpus = 'glove-wiki-gigaword-300'
        else:
            pretrained_corpus = 'conceptnet-numberbatch-17-06-300'

    if save_dir is not None:
        model_path = os.path.join(save_dir, '{}.kv'.format(pretrained_corpus))
        if os.path.exists(model_path):
            utils.informal_log("Loading vectors from disk")
            word_vectors = KeyedVectors.load(model_path)
        else:
            try:
                utils.informal_log("Downloading vectors from gensim")
                word_vectors = gensim.downloader.load(pretrained_corpus)
            except Exception as e:
                raise ValueError("Pretrained corpus {} not supported for {} ({})".format(pretrained_corpus, embedding_model, e))
    
    # Download pretrained model
    else:
        try:
            utils.informal_log("Downloading vectors from gensim")
            word_vectors = gensim.downloader.load(pretrained_corpus)
        except Exception as e:
            raise ValueError("Pretrained corpus {} not supported for {} ({})".format(pretrained_corpus, embedding_model, e))
    return word_vectors
    
def make_embeddable(word_vectors,
                   word,
                   phrase_delim):
    '''
    If word is not embeddable, return None, otherwise return word
    If word is actually a phrase, return the most similar word that is embeddable

    Arg(s):
        word_vectors : gensim.models.keyedvectors.KeyedVectors
        word : str
        phrase_delim : str

    Returns:
        str or None
    '''
    assert word_vectors is not None, "word_vectors must not be None"

    try:
        word_vectors[word]
        embeddable_word = word
    except:
        if phrase_delim is not None and phrase_delim in word:
            # Try to encode it by squishing words together
            try:
                word_no_delim = word.replace(phrase_delim, '')
                word_vectors[word_no_delim]
                embeddable_word = word_no_delim
            except:
                pass

            # Find word that is most similar to the list of words
            words = word.split(phrase_delim)
            # Get words in phrase that are embeddable
            embeddable_words = []
            for w in words:
                try:
                    word_vectors[w]
                    embeddable_words.append(w)
                except:
                    continue
            if len(embeddable_words) == 0:  # If no words are embeddable, return None
                embeddable_word = None
            else:
                embeddable_word = word_vectors.most_similar(positive=embeddable_words)[0][0]  # Otherwise get the word that is most similar to embeddable words in phrase
        else:
            embeddable_word = None
    # print(word, embeddable_word)
    return embeddable_word

def make_embeddables(word_vectors,
                     word_list,
                     phrase_delim,
                     ignore='[OMIT]'):
    '''
    Given a list of words, return a corresponding list of words that are embeddable. Ignore words that contain ignore variable

    Arg(s):
        word_vectors : gensim.models.keyedvectors.KeyedVectors
        word_list : list[str]
        phrase_delim : str
        ignore : str

    Returns: 
        list[str]
    '''
    embeddable_words = []
    for word in word_list:
        if ignore in word:
            embeddable_words.append(None)
            continue
        embeddable_word = make_embeddable(
            word_vectors=word_vectors,
            word=word,
            phrase_delim=phrase_delim)
        if type(embeddable_word) == str and embeddable_word.startswith('%'):
            embeddable_words.append(None)
        else:
            embeddable_words.append(embeddable_word)
    assert len(embeddable_words) == len(word_list), "Uneven lengths. Embeddable words: {} Original word: {}".format(
        embeddable_words, word_list)
    return embeddable_words

def get_embeddable_samples(word_vectors,
                           sample_texts,
                           separate_words=False,
                           cache_path=None,
                           debug=False):
    '''
    Turn the list[str] of samples into list[list[str]] where the outer list represents each sample and inner list is the tags that correspond. 

    Arg(s):
        word_vectors : gensim.models.keyedvectors.KeyedVectors
        sample_texts : list[str]

    Returns:
        embeddable_sample_texts_list : list[list[str]] 
    '''
    if cache_path is not None and os.path.exists(cache_path):
        embeddable_cache = utils.read_file(cache_path)
    else:
        embeddable_cache = {}

    # punctuation = list(string.punctuation)
    # if separate_words: 
    #     # Remove all punctuation
    #     sample_texts = [s.translate(str.maketrans('', '', ''.join(punctuation))) for s in sample_texts]
    #     # Create tokenizer to separate based on any white space
    #     tokenizer = RegexpTokenizer(r'\s+', gaps=True)
    # else:
    #     # Remove all punctuation except commas
    #     punctuation.remove(',')
    #     sample_texts = [s.translate(str.maketrans('', '', ''.join(punctuation))) for s in sample_texts]
    #     # Create tokenizer to separate based on commas
    #     tokenizer = RegexpTokenizer(r',\s+', gaps=True)
    
    # # Tokenize (aka separate words)
    # sample_texts_list = [tokenizer.tokenize(s) for s in sample_texts]
    tokenized_sample_texts = tokenize_tags(
        s_list=sample_texts,
        separate_words=separate_words)

    embeddable_sample_texts_list = []
    for idx, tokenized_sample in tqdm(enumerate(tokenized_sample_texts), total=len(tokenized_sample_texts)):
        # Perform cache lookup
        if tuple(tokenized_sample) in embeddable_cache:
            embeddable = embeddable_cache[tuple(tokenized_sample)]
        else:
            embeddable = make_embeddables(
                word_vectors=word_vectors,
                word_list=tokenized_sample,
                phrase_delim=None)
            embeddable_cache[tuple(tokenized_sample)] = embeddable
        embeddable_sample_texts_list.append(embeddable)
        assert len(tokenized_sample) == len(embeddable), "idx {} Embeddable words: {} Original word: {}".format(idx, embeddable, tokenized_sample)

        # if debug and idx == 9:
        #     print(len(embeddable_sample_texts_list))
        #     break
    if cache_path is not None:
        utils.write_file(embeddable_cache, cache_path, overwrite=True)
        
    return embeddable_sample_texts_list


def remove_label_from_text(embeddable_sample_texts_list,
                           embeddable_true_labels):
    cleaned_embeddable_sample_texts_list = []
    for embeddable_text, embeddable_true_label in zip(embeddable_sample_texts_list, embeddable_true_labels):
        embeddable_true_label_list = [embeddable_true_label]
        # If the word is a phrase, check for both words
        if '_' in embeddable_true_label:
            embeddable_true_label_list += embeddable_true_label.split('_')
        for w in embeddable_true_label_list:
            # check for plural and singulars
            embeddable_text = [word for word in embeddable_text if word != w]
            if w[-1] == 'y':
                w = w[:-1] + 'ies'
            else:
                w = w + 's'
            embeddable_text = [word for word in embeddable_text if word != w]

        cleaned_embeddable_sample_texts_list.append(embeddable_text)
    
    return cleaned_embeddable_sample_texts_list
    
def classify_sample(wv,
                    embeddable_sample_texts,
                    embeddable_labels,
                    classification_mode):
    '''
    Arg(s):
        wv : gensim.models.keyedvectors.KeyedVectors
        embeddable_sample_texts : list[str]
            list of texts for 1 sample, all of which are embeddable
        embeddable_labels : list[str]
            list of strings that represent labels, all of which are embeddable
        classification_mode : str
            ['mean' or 'max']

    Returns: 
        int : index of most likely label
    '''
    similarities = []  # 2D array of similarity between each word and each label

    # Remove Nones
    embeddable_sample_texts  = list(filter(lambda x: x is not None, embeddable_sample_texts)) 
    if len(embeddable_sample_texts) == 0:
        return None

    similarities = []
    for text in embeddable_sample_texts:
        word_labels_similarities = [wv.similarity(text, label) for label in embeddable_labels]
        similarities.append(word_labels_similarities)

    similarities = np.array(similarities)
    if classification_mode == 'max':
        row_max = np.max(similarities, axis=0)
        max_idx = np.argmax(similarities) % len(embeddable_labels)

        return max_idx
    elif classification_mode == 'mean':
        label_mean_similarities = np.mean(similarities, axis=0)
        max_idx = np.argmax(label_mean_similarities)
        return max_idx

'''
0-Shot Baselines Code
'''

def get_embeddable_labels_dict(unique_labels,
                               word_vectors):
    
    embeddable_unique_labels = make_embeddables(
        word_vectors=word_vectors,
        word_list=unique_labels,
        phrase_delim='_')
    
    # assert None not in embeddable_unique_labels
    embeddable_label_dict = dict(zip(unique_labels, embeddable_unique_labels))
    
    return embeddable_label_dict


def zero_shot_classification(sample_texts,
                             true_labels, 
                             unique_labels,
                             word_vectors=None,
                             embedding_model='word2vec',
                             pretrained_corpus=None,
                             separate_words=False,
                             classification_mode='mean',
                             embeddable_samples_cache_path=None,
                             save_dir=None,
                             debug=False):

    if save_dir is not None:
        utils.ensure_dir(save_dir)
    
    # Convert labels to embeddable forms
    utils.informal_log("Processing labels...")
    if save_dir is not None:
        embeddable_labels_dict_path = os.path.join(save_dir, 'embeddable_labels.json')
    else:
        embeddable_labels_dict_path = None

    if embeddable_labels_dict_path is not None and os.path.exists(embeddable_labels_dict_path):
        embeddable_labels_dict = utils.read_file(embeddable_labels_dict_path)
    else:
        if word_vectors is None:
            utils.informal_log("Loading word vectors...")
            word_vectors = get_word_vectors(
                embedding_model=embedding_model,
                pretrained_corpus=pretrained_corpus,
                save_dir='baselines/word2vec')
            
        embeddable_labels_dict = get_embeddable_labels_dict(
            unique_labels=unique_labels,
            word_vectors=word_vectors)
        utils.write_file(embeddable_labels_dict, embeddable_labels_dict_path)

    if None in list(embeddable_labels_dict.values()):
        raise ValueError("Need to manually correct a 'None' key in embeddable labels dictionary at {}".format(
            embeddable_labels_dict_path
        ))
    # Map true labels to embeddable versions of label
    embeddable_unique_labels = list(embeddable_labels_dict.values())
    embeddable_true_labels = [embeddable_labels_dict[true_label] for true_label in true_labels]
    if debug:
        embeddable_true_labels = embeddable_true_labels[:10]
    
    
    # Convert text samples to embeddable forms
    utils.informal_log("Processing {} samples...".format(len(sample_texts)))

    if word_vectors is None:
        utils.informal_log("Loading word vectors...")
        word_vectors = get_word_vectors(
            embedding_model=embedding_model,
            pretrained_corpus=pretrained_corpus,
            save_dir='baselines/word2vec')
    embeddable_sample_texts_list = get_embeddable_samples(
        word_vectors=word_vectors,
        sample_texts=sample_texts,
        separate_words=separate_words,
        cache_path=embeddable_samples_cache_path,
        debug=debug)

    # Remove instances of label from sample texts
    embeddable_sample_texts_list = remove_label_from_text(
        embeddable_sample_texts_list=embeddable_sample_texts_list,
        embeddable_true_labels=embeddable_true_labels)
    
    if save_dir is not None:
        embeddable_samples_path = os.path.join(save_dir, 'embeddable_samples.json')
        utils.write_file(embeddable_sample_texts_list, embeddable_samples_path)

    # Check that labels and samples have same length
    assert len(embeddable_sample_texts_list) == len(embeddable_true_labels), "Sample texts length of {} but labels length of {}".format(
        len(embeddable_sample_texts_list), len(embeddable_true_labels))
    
    # Perform classification based on similarity to labels
    utils.informal_log("Performing classification...")
    classifications = []
    predicted_labels = []
    for sample_text_list in tqdm(embeddable_sample_texts_list, total=len(embeddable_sample_texts_list)):
        classification_idx = classify_sample(
            wv=word_vectors,
            embeddable_sample_texts=sample_text_list,
            embeddable_labels=embeddable_unique_labels,
            classification_mode=classification_mode)
        
        classifications.append(classification_idx)
        # Obtain string label from index
        if classification_idx is None:
            predicted_labels.append('None')
        else:
            predicted_labels.append(unique_labels[classification_idx])

    return predicted_labels


def zero_shot_baseline(gpt_outputs_csv_path,
                       word_vectors=None,
                       embedding_model='word2vec',
                       pretrained_corpus=None,
                       separate_words=False,
                       embeddable_samples_cache_path=None,
                       classification_mode='mean',
                       debug=False):
    save_dir = os.path.join(
        os.path.dirname(gpt_outputs_csv_path), 
        'zero_shot_baseline', 
        embedding_model, 
        classification_mode)
    if debug:
        save_dir = os.path.join('debug', save_dir)
    if separate_words:
        save_dir = os.path.join(save_dir, 'separate_words')
        
    utils.ensure_dir(save_dir)

    # Read inputs
    label_dictionary_path = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'label_dictionary.json')
    
    gpt_outputs_df = utils.read_file(gpt_outputs_csv_path)
    if debug:
        gpt_outputs_df = gpt_outputs_df.iloc[:10]
    sample_texts = gpt_outputs_df['description'].to_list()
    
    # Get true labels
    true_labels = gpt_outputs_df['real_label'].to_list()
    
    # Get unique labels
    label_dictionary = utils.read_file(label_dictionary_path)
    unique_labels = list(label_dictionary.values())

    predicted_labels = zero_shot_classification(
        sample_texts=sample_texts,
        true_labels=true_labels, 
        unique_labels=unique_labels,
        word_vectors=word_vectors,
        embedding_model=embedding_model,
        pretrained_corpus=pretrained_corpus,
        separate_words=separate_words,
        classification_mode=classification_mode,
        embeddable_samples_cache_path=embeddable_samples_cache_path,
        save_dir=save_dir,
        debug=debug)
    
    # if debug:
    #     true_labels = true_labels[:10]
    
    accuracy = metrics.accuracy_score(true_labels, predicted_labels)
    
    metrics_dict = {
        'n_samples': len(predicted_labels),
        'accuracy': accuracy
    }
    print("Metrics: {}".format(metrics_dict))
    metrics_save_path = os.path.join(save_dir, 'metrics.json')
    utils.write_file(metrics_dict, metrics_save_path, overwrite=True)


'''
K-Shot helper functions
'''
def count_n_tags_per_class(df,
                           category_name,
                          text_column='tags'):
    
    df = df.fillna('')

    df['n_tags'] = df[text_column].apply(lambda x: len(x.split(', ')))
    
    n_tags_per_class = {
        'class': [],
        'n_tags': []
    }
    unique_classes = df[category_name].unique()
    
    for unique_class in unique_classes:
        n_tags_per_class['class'].append(unique_class)
        n_tags_per_class['n_tags'].append(df[df[category_name] == unique_class]['n_tags'].sum())
    n_tags_per_class = pd.DataFrame(n_tags_per_class)
    n_tags_per_class = n_tags_per_class.sort_values('n_tags')
    
    return n_tags_per_class

def make_embedding_label_pairs(embeddable_texts,
                        labels,
                        wv):
    '''
    Given embeddable_train_texts and corresponding labels, return pairs of word embeddings and the corresponding labels

    Arg(s):
        embeddable_texts : list[list[str]]
        train_labels : list[str]
        wv : gensim.models.keyedvectors.KeyedVectors

    Returns:
        tuple(list[np.array], list[str], list[int])
    '''
    embeddings = []
    embedding_labels = []
    idxs = []
    for idx, (embeddable_text, label) in enumerate(zip(embeddable_texts, labels)):
        for word in embeddable_text:
            embedding = wv[word]
            embeddings.append(embedding)
            embedding_labels.append(label)
            idxs.append(idx)

    return embeddings, embedding_labels, idxs
        
# def get_train_csv_path(gpt_outputs_csv_path):
#     '''
#     Given the path to outputs CSV, recover path to training sample CSV

#     Arg(s):
#         gpt_outputs_csv_path : str

#     Returns:
#         str : path to training sample CSV
#     '''
#     train_csv_filename = re.compile('\d_shot_train_df.csv')
#     train_csv_dir = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'csvs')
    
#     found_train_csv_path = False

#     # Walk through dir looking for CSV path
#     for root, dirs, files in os.walk(train_csv_dir):
#         for file in files:
#             if train_csv_filename.match(file):
#                 found_train_csv_path = True
#                 train_csv_path = os.path.join(train_csv_dir, file)
#     if not found_train_csv_path:
#         raise ValueError("Could not find training CSV in {}".format(train_csv_dir))

#     return train_csv_path

def classify_samples(classifier, 
                     test_features,  # used to be named embeddable_samples, renamed for consistency across interface
                     wv):
    '''
    Arg(s):
        classifier : sklearn.neighbors.KNeighborsClassifier or sklearn.neural_network.MLPClassifier
        embeddable_samples : list[list[str]]

    Returns: 
        predictions : list[str]
    '''
    embeddable_samples = test_features
    predictions = []
    for idx, embeddable_sample in enumerate(embeddable_samples):
        embeddings = [wv[word] for word in embeddable_sample]
        if len(embeddings) == 0:
            predictions.append('None')
            continue
        sample_predictions = classifier.predict(embeddings)
        # Get most common prediction
        prediction = Counter(sample_predictions).most_common(1)  # Returns list[(prediction, count)]
        if len(prediction) > 1:
            raise ValueError("Tie between predictions: {}".format(prediction))
        else:
            prediction = prediction[0][0]

        # TODO: Implement breaking ties by classifying based on lowest mean distance to neighbors
        predictions.append(prediction)

    return predictions

'''
K-shot classification
'''
# def get_MLPClassifier(train_features,
#                       train_labels,
#                       max_iter,
#                       lr=1e-3,
#                       random_state=None,
#                     #   random_state_seed=None,
#                       log_path=None):
#     '''
#     Given parameters to initialize and potentially find best LR, return the best classifier fit to the training data

#     Returns:
#         sklearn.neural_network.MLPClassifier
#     '''
#     # Get number of output nodes
#     class_list = list(sorted(list(set(train_labels))))
#     n_labels = len(class_list)
#     if type(lr) == list:
#         utils.informal_log("Performing hyperparameter search on learning rate...", log_path)
#         lrs = lr
#         best_loss = np.inf
#         best_lr = None
#         best_classifier = None
#         for lr in lrs:
            
#             classifier = MLPClassifier(
#                 hidden_layer_sizes=(), 
#                 learning_rate_init=lr,
#                 max_iter=max_iter,
#                 random_state=random_state)

#             classifier.fit(train_features, train_labels)
#             loss = classifier.best_loss_
#             if loss < best_loss:
#             # val = classifier.best_validation_score_
#             # if val > best_val:
#                 best_loss = loss
#                 best_lr = lr
#                 best_classifier = classifier
            
#         utils.informal_log("Best learning rate was {}".format(best_lr), log_path)
#     else:
#         best_classifier = MLPClassifier(
#             hidden_layer_sizes=(),
#             max_iter=max_iter,
#             lr=lr,
#             random_state=random_state
#         )
#     # Assert no hidden layers
#     assert best_classifier.n_layers_ == 2

#     return best_classifier

# def MLP_trials(train_features,
#                train_labels,
#                test_features,
#                word_vectors,
#                n_trials,
#                max_iter,
#                lr=1e-3,
#                random_state=None,
#                random_state_seed=None,
#                log_path=None):
#     '''
#     Run n_trials of fitting MLP classifier then testing on test samples.
#     Return test_predictions : list[np.array(str)]
#     '''
#     test_predictionss = []
#     for idx in range(n_trials):
#         utils.informal_log("Trial {}/{}...".format(idx+1, n_trials), log_path)

#         classifier = get_MLPClassifier(
#             train_features=train_features,
#             train_labels=train_labels,
#             max_iter=max_iter,
#             lr=lr,
#             random_state=random_state,
#             log_path=log_path
#         )

#         test_predictions = classify_samples(
#             classifier=classifier,
#             embeddable_samples=test_features,
#             wv=word_vectors
#         )
#         test_predictionss.append(test_predictions)
#     return test_predictionss
        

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

def k_shot_classification(train_texts,
                       train_labels,
                       test_texts,
                       test_labels,
                       category_name,
                       word_vectors,
                       pretrained_corpus=None,
                       embedding_model='word2vec',
                       cache_path=None,
                       separate_words=False,
                       # Classifier settings
                       classifier_mode='knn',
                       # default settings
                       classifier_settings=baseline_utils.CLASSIFIER_DEFAULTS['knn'],
                    #    n_neighbors=5,
                    #    weights='uniform',
                    #    return_neighbors=False,
                       save_dir=None,
                       log_path=None,
                       debug=False):
    '''
    Returns list[list] of test predictions, outer list for each trial
    '''
    

    # Get embeddable versions of training samples
    if word_vectors is None:
        utils.informal_log("Loading word vectors...")
        word_vectors = get_word_vectors(
            embedding_model=embedding_model,
            pretrained_corpus=pretrained_corpus,
            save_dir='baselines/word2vec')
    embeddable_train_texts = get_embeddable_samples(
        word_vectors=word_vectors,
        sample_texts=train_texts,
        separate_words=separate_words,
        cache_path=cache_path,
        debug=debug)
    
    # Remove Nones
    embeddable_train_texts = [list(filter(lambda item: item is not None, embeddable_train_text)) for embeddable_train_text in embeddable_train_texts]

    # Count # tags per class
    temp_train_df = pd.DataFrame({
        category_name: train_labels,
        'embeddable_tags': list(map(lambda x: ', '.join(x), embeddable_train_texts))
    })
    # train_df['embeddable_tags'] = list(map(lambda x: ', '.join(x), embeddable_train_texts))
    n_tags_per_class = count_n_tags_per_class(
        df=temp_train_df,
        category_name=category_name,
        text_column='embeddable_tags')
    if save_dir is not None:
        utils.write_file(n_tags_per_class, os.path.join(save_dir, 'train_tags_per_class.csv'))
    
    # Make training pairs for KNN by separating individual tags
    assert len(train_labels) == len(embeddable_train_texts)
    train_embeddings, train_embedding_labels, _ = make_embedding_label_pairs(
        embeddable_texts=embeddable_train_texts,
        labels=train_labels,
        wv=word_vectors)
        
    # Get embeddable versions of testing samples
    embeddable_samples = get_embeddable_samples(
        word_vectors=word_vectors,
        sample_texts=test_texts,
        separate_words=separate_words,
        cache_path=embeddable_samples_cache_path,
        debug=debug)
    # Remove Nones
    embeddable_samples = [list(filter(lambda item: item is not None, embeddable_sample)) for embeddable_sample in embeddable_samples]

    assert len(embeddable_samples) == len(test_labels), "Received {} test samples but {} test labels".format(len(embeddable_samples), len(test_labels))

    # Fit classifier
    if classifier_mode == 'knn':
        classifier = KNeighborsClassifier(
            n_neighbors=classifier_settings['n_neighbors'],
            weights=classifier_settings['weights'],
            metric=classifier_settings['distance_metric'])

        classifier.fit(
            X=train_embeddings,
            y=train_embedding_labels)
        
        test_predictions = classify_samples(
            classifier=classifier,
            test_features=embeddable_samples,
            wv=word_vectors)
        
        # Wrap test predictions in a list?
        test_predictionss = [test_predictions]
    elif classifier_mode == 'mlp':
        # classifier = get_MLPClassifier(
        #     train_features=train_embeddings,
        #     train_labels=train_embedding_labels,
        #     log_path=log_path,
        #     **classifier_settings)  # Function fits the classifier
        classify_fn = partial(classify_samples, wv=word_vectors)
        test_predictionss = baseline_utils.MLP_trials(
            train_features=train_embeddings,
            train_labels=train_embedding_labels,
            test_features=embeddable_samples,
            # word_vectors=word_vectors,
            classify_fn=classify_fn,
            log_path=log_path,
            **classifier_settings)

    return test_predictionss

def k_shot_baseline(gpt_outputs_csv_path,
                    text_column='tags',
                    word_vectors=None,
                    embedding_model='word2vec',
                    pretrained_corpus=None,
                    cache_path=None,
                    separate_words=False,
                    # Classifier settings
                    classifier_mode='knn',
                    classifier_settings=baseline_utils.CLASSIFIER_DEFAULTS['knn'],
                    # n_neighbors=5,
                    # weights='uniform',
                    # distance_metric='minkowski',
                    # return_neighbors=False,
                    log_path=None,
                    debug=False):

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

    save_dir = os.path.join(
        os.path.dirname(gpt_outputs_csv_path), 
        'k_shot_baseline', 
        embedding_model,
        classifier_mode,
        params_string)
    
    if debug:
        save_dir = os.path.join('debug', save_dir)
    if separate_words:
        save_dir = os.path.join(save_dir, 'separate_words')
        
    utils.ensure_dir(save_dir)
    log_path = utils.make_log_path(save_dir)

    # log_dir = os.path.join(save_dir,)
    # log_path = os.path.join(log_dir, '{}.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))


    category_name = data_utils.get_class_name_column(gpt_outputs_csv_path)

    # Get training samples
    train_csv_path = data_utils.get_train_csv_path(gpt_outputs_csv_path)
    train_df = utils.read_file(train_csv_path)
    train_df = train_df.fillna('')
    train_texts = train_df[text_column].to_list()
    train_labels = train_df[category_name].to_list()
    
    # Get testing samples
    gpt_outputs_df = utils.read_file(gpt_outputs_csv_path)

    if debug:
        gpt_outputs_df = gpt_outputs_df[:10]

    sample_texts = gpt_outputs_df['description'].to_list()

    # Get true labels
    test_labels = gpt_outputs_df['real_label'].to_list()
    # if debug: 
    #     test_labels = test_labels[:10]

    test_predictionss = k_shot_classification(
        train_texts=train_texts,
        train_labels=train_labels,
        test_texts=sample_texts,
        category_name=category_name,
        test_labels=test_labels,
        word_vectors=word_vectors,
        embedding_model=embedding_model,
        pretrained_corpus=pretrained_corpus,
        cache_path=cache_path,
        separate_words=separate_words,
        # Classifier settings
        classifier_mode=classifier_mode,
        classifier_settings=classifier_settings,
        # n_neighbors=n_neighbors,
        # weights=weights,
        # return_neighbors=return_neighbors,
        save_dir=save_dir,
        log_path=log_path,
        debug=debug)

    '''
    if len test_predictions == 1: do code below
    else:
    accuracies = []
    for test_prediction in test_predictions:
        compute accuracy and add to list
        report n_trials (len(test_predictions)), mean accuracy, std accuracy, n_samples (len(test_predictions[0]))
    '''
    if len(test_predictionss) == 1:
        test_predictions = test_predictionss[0]
        accuracy = metrics.accuracy_score(test_labels, test_predictions)
        metrics_dict = {
            'n_samples': len(test_predictions),
            'accuracy': accuracy
        }

        # Add predictions to df
        gpt_outputs_df['baseline_prediction'] = test_predictions
        utils.write_file(gpt_outputs_df, os.path.join(save_dir, 'baseline_outputs.csv'), overwrite=True)
    else:
        accuracies = []
        n_samples = len(test_predictionss[0])
        for test_predictions in test_predictionss:
            accuracy = metrics.accuracy_score(test_labels, test_predictions)
            accuracies.append(accuracy)

        metrics_dict = {
            'n_samples': n_samples,
            'n_trials': len(test_predictionss),
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies)
        }

    
    utils.informal_log(metrics_dict)
    metrics_save_path = os.path.join(save_dir, 'metrics.json')
    utils.write_file(metrics_dict, metrics_save_path, overwrite=True)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--n_neighbors', type=int, default=3, 
        help='Number of neighbors for KNN baseline.')
    
    args = parser.parse_args()
    baseline_mode = 'k-shot' # ['0-shot', 'k-shot']
    separate_words = True
    # K-shot parameters
    classifier_mode = 'knn' # ['knn', 'mlp']
    if classifier_mode == 'knn':
        classifier_settings = {
            'n_neighbors': 1, # args.n_neighbors,
            'weights': 'distance',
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
    # n_neighbors = 3
    # weights = 'distance' # ['uniform', 'distance']
    # return_neighbors = False

    # 0-shot parameters
    classification_mode = 'mean'
    assert baseline_mode in ['0-shot', 'k-shot']

    # Probably don't need to change
    debug = False
    
    w2v_cache_dir = os.path.join('baselines', 'word2vec')
    embeddable_samples_cache_path_template = os.path.join(w2v_cache_dir, 'cache', 'category{}_embeddable_samples_cache.pickle')
    utils.ensure_dir(os.path.dirname(embeddable_samples_cache_path_template))
    embedding_model = 'word2vec'
    pretrained_corpus = 'word2vec-google-news-300'
    word_vectors = get_word_vectors(
        embedding_model=embedding_model,
        pretrained_corpus=pretrained_corpus,
        save_dir=w2v_cache_dir
    )
    
    if baseline_mode == '0-shot':
        gpt_output_dirs = [
            'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40',
            'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
            'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
            'saved/0_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_None/shuffle_class_list_None/shuffle_tags_None/50_10_40/'
        ]
        
        for idx, dir in enumerate(gpt_output_dirs):
            gpt_outputs_csv_path = os.path.join(dir, 'gpt_outputs.csv')
            embeddable_samples_cache_path = embeddable_samples_cache_path_template.format(idx)
            
            zero_shot_baseline(
                gpt_outputs_csv_path=gpt_outputs_csv_path,
                word_vectors=word_vectors,
                embedding_model=embedding_model,
                pretrained_corpus=pretrained_corpus,
                separate_words=separate_words,
                embeddable_samples_cache_path=embeddable_samples_cache_path,
                classification_mode=classification_mode,
                debug=debug)
    else:
        gpt_output_dirs = [
            # 3 shot True Labels
            # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',   
            # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
            # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/',
            # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_None/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_None/shuffle_tags_None/50_10_40/'
            # 3 shot fake labels
            'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/',
            'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/',
            'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40',
            'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/'
        ]
        
        for idx, dir in enumerate(gpt_output_dirs):
            gpt_outputs_csv_path = os.path.join(dir, 'gpt_outputs.csv')
            embeddable_samples_cache_path = embeddable_samples_cache_path_template.format(idx)
            
            k_shot_baseline(
                gpt_outputs_csv_path=gpt_outputs_csv_path,
                word_vectors=word_vectors,
                embedding_model=embedding_model,
                pretrained_corpus=pretrained_corpus,
                cache_path=embeddable_samples_cache_path,
                separate_words=separate_words,
                classifier_mode=classifier_mode,
                classifier_settings=classifier_settings,
                # n_neighbors=args.n_neighbors,
                # weights=weights,
                # return_neighbors=return_neighbors,
                debug=debug)