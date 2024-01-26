import numpy as np
import os, sys
import pandas as pd
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, 'src')
from utils import utils

CLASSIFIER_DEFAULTS = {
    'knn': {
        'n_neighbors': 5,
        'weights': 'uniform',
        'distance_metric': 'minkowski',
        'return_neighbors': True
    },
    'mlp': {
        'max_iter': 3000,
        'lr': [0.5, 0.1, 0.05, 0.01, 0.001, 1e-4],
        'random_state_seed': 54879452,
        'n_trials': 10

    }
}

'''
Functions to supplement training samples
'''
def get_train_single_class(k_shot_train_df,
                      train_pool_df,
                      class_name_column,
                      target_class,
                      n_train,
                      select_train_seed,
                      drop_duplicates_subset=['index', 'filename'],
                      log_path=None):
    '''
    Given the k-shot training dataframe, take samples from target class with additional needed from train_pool_df

    Arg(s):

    Returns:
        train_samples : pd.DataFrame 
    '''
    # Set RNG
    if select_train_seed >= 0:
        rng = np.random.RandomState(select_train_seed)
    else:
        rng = np.random.RandomState(None)
        
    # Remove elements from k_shot_train_df from train_pool
    train_pool_df = pd.concat([train_pool_df, k_shot_train_df]).drop_duplicates(
        subset=drop_duplicates_subset, # use subset because the tags might be shuffled
        keep=False)
    
    # First select train samples from k_shot_train_df
    k_shot_samples = k_shot_train_df[k_shot_train_df[class_name_column] == target_class]
    
    n_k_shot = len(k_shot_samples)

    # Keep track of how many samples short we are
    n_short = 0
    if n_k_shot < n_train:
        train_samples = [k_shot_samples]
        pool = train_pool_df[train_pool_df[class_name_column] == target_class]
        n_needed = n_train - n_k_shot
        if n_needed > len(pool):
            utils.informal_log("Not enough samples for {} class, selecting all {} samples from train pool".format(
                    target_class, len(pool)), log_path)
            n_short += n_needed - len(pool)
            n_needed = len(pool)
        
        train_samples.append(pool.sample(n=n_needed, random_state=rng))
        train_samples = pd.concat(train_samples)

    elif n_k_shot > n_train:
        k_shot_samples = k_shot_samples.sample(n=n_train, random_state=rng)
        train_samples = k_shot_samples
    else:
        train_samples = k_shot_samples

    assert len(train_samples) == n_train - n_short
    return train_samples, n_short


def get_train_all_classes(k_shot_train_df,
                          train_pool_df,
                          class_name_column,
                          n_train,
                          select_train_seed,
                          drop_duplicates_subset=['index', 'filename'],
                          log_path=None):
    '''
    Given a k-shot train df and the pool, obtain correct number of training samples per class,
    pulling from k-shot train df first.

    Returns:
        train_df : pd.DataFrame with n_train * n_classes rows
    '''
    class_list = list(sorted(set(k_shot_train_df[class_name_column].to_list())))

    train_dfs = []
    n_short = 0
    for target_class in class_list:
        train_df, n_short_target_class = get_train_single_class(
            k_shot_train_df=k_shot_train_df,
            train_pool_df=train_pool_df,
            class_name_column=class_name_column,
            target_class=target_class,
            n_train=n_train,
            select_train_seed=select_train_seed,
            drop_duplicates_subset=drop_duplicates_subset,
            log_path=log_path
        )
        train_dfs.append(train_df)
        n_short += n_short_target_class

    train_df = pd.concat(train_dfs)

    assert len(train_df) == len(class_list) * n_train - n_short
    return train_df, n_short

'''
MLP Classifier functions
'''
def get_MLPClassifier(train_features,
                      train_labels,
                      max_iter,
                      lr=1e-3,
                      random_state=None,
                    #   random_state_seed=None,
                      log_path=None):
    '''
    Given parameters to initialize and potentially find best LR, return the best classifier fit to the training data

    Returns:
        sklearn.neural_network.MLPClassifier
    '''
    # Get number of output nodes
    class_list = list(sorted(list(set(train_labels))))
    n_labels = len(class_list)
    if type(lr) == list:
        utils.informal_log("Performing hyperparameter search on learning rate...", log_path)
        lrs = lr
        best_loss = np.inf
        best_lr = None
        best_classifier = None
        for lr in lrs:
            
            classifier = MLPClassifier(
                hidden_layer_sizes=(), 
                learning_rate_init=lr,
                max_iter=max_iter,
                random_state=random_state)

            classifier.fit(train_features, train_labels)
            loss = classifier.best_loss_
            if loss < best_loss:
            # val = classifier.best_validation_score_
            # if val > best_val:
                best_loss = loss
                best_lr = lr
                best_classifier = classifier
            
        utils.informal_log("Best learning rate was {}".format(best_lr), log_path)
    else:
        best_classifier = MLPClassifier(
            hidden_layer_sizes=(),
            max_iter=max_iter,
            lr=lr,
            random_state=random_state
        )
    # Assert no hidden layers
    assert best_classifier.n_layers_ == 2

    return best_classifier

def MLP_trials(train_features,
               train_labels,
               test_features,
            #    word_vectors,
               classify_fn, # Function that takes in test features
               n_trials,
               max_iter,
               lr=1e-3,
               random_state=None,
               random_state_seed=None,
               log_path=None):
    '''
    Run n_trials of fitting MLP classifier then testing on test samples.
    Return test_predictions : list[np.array(str)]
    '''
    test_predictionss = []
    for idx in range(n_trials):
        utils.informal_log("Trial {}/{}...".format(idx+1, n_trials), log_path)

        classifier = get_MLPClassifier(
            train_features=train_features,
            train_labels=train_labels,
            max_iter=max_iter,
            lr=lr,
            random_state=random_state,
            log_path=log_path
        )

        # test_predictions = classify_samples(
        #     classifier=classifier,
        #     embeddable_samples=test_features,
        #     wv=word_vectors
        # )
        test_predictions = classify_fn(
            classifier=classifier,
            test_features=test_features)
        
        test_predictionss.append(test_predictions)
    return test_predictionss