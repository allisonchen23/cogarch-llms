from datetime import datetime
import numpy as np
import os, sys
import pandas as pd
from PIL import Image
import re
from sklearn.neural_network import MLPClassifier
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, 'src')
from utils import utils
from utils import data_utils
from utils import baseline_utils
from post_processing import calculate_metrics

MODELS_AVAILABLE = ['dino_100ep_vits16', 'dino_vits16', 'swav_resnet50', 'moco_resnet50', 'moco_cld_resnet50']

'''
Data pre-processing & creating Dataset to extract features
'''

def get_image_paths_from_df(df,
                    filename_column,
                    data_dir):
    '''
    Given a dataframe and a directory, extract filenames, find paths to images

    Returns:
        image_paths : list[str]
    '''
    filenames = df[filename_column].to_list()
    image_paths = [data_utils.get_image_path(
        file_name=filename,
        data_dir=data_dir) for filename in filenames]

    return image_paths

class ImageNet(Dataset):
    '''
    Create ImageNet dataset
    
    Arg(s):
        image_paths : list[str]
        transform : list[transforms] or None
            if None, default ImageNet transforms are used
    '''
    def __init__(self, 
                 image_paths,
                 labels=None,
                 transform=None):
        self.image_paths = image_paths
        
        # Set default transforms
        if transform is None:
            '''
            Default transforms is to 
                1) resize to 256 x 256
                2) center crop to 224 x 224
                3) normalize by mean and std of ImageNet
            '''
            imagenet_mean = [0.485, 0.456, 0.406] 
            imagenet_std = [0.229, 0.224, 0.225]
            self.transform = [
                transforms.ToTensor(),
                transforms.Resize(256, antialias=True),
                transforms.CenterCrop(224),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
            ]
        # Set specified transforms
        elif type(transform) is list:
            if transform[0] is not transforms.ToTensor():
                self.transform = [transforms.ToTensor()] + transform
            else:
                self.transform = transform
        else:
            raise ValueError("Invalid type for transforms. Expected list. Received {}".format(type(transform)))
        # Compose list into transforms
        self.transform = transforms.Compose(self.transform)

        self.labels = labels


    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img = Image.open(self.image_paths[index]).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        if self.labels is None:
            return img
        else:
            label = self.labels[index]
            return img, label

'''
Functions for loading and running image model
'''

def get_model(model_name):
    assert model_name in MODELS_AVAILABLE

    model = torch.hub.load('yukimasano/PASS:main', model_name)
    return model

def prepare_device(n_gpu_use):
    """
    setup GPU device if available. get gpu device indices which are used for DataParallel
    """
    n_gpu = torch.cuda.device_count()
    if n_gpu_use > 0 and n_gpu == 0:
        print("Warning: There\'s no GPU available on this machine,"
              "training will be performed on CPU.")
        n_gpu_use = 0
    if n_gpu_use > n_gpu:
        print(f"Warning: The number of GPU\'s configured to use is {n_gpu_use}, but only {n_gpu} are "
              "available on this machine.")
        n_gpu_use = n_gpu
    device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
    list_ids = list(range(n_gpu_use))
    return device, list_ids
    
def run_model_features(dataloader,
                  model_name,
                  # config_dict,
                  n_gpu=1,
                  log_path=None):

    # use_cuda = torch.cuda.is_available()
    # device = torch.device("cuda" if use_cuda else "cpu")
    device, _ = prepare_device(n_gpu)
    # dtype = torch.float32
    # timestamp = datetime.now().strftime(r'%m%d_%H%M%S')

    # model_name = config_dict['model_name']
    utils.informal_log('Loading model {}'.format(model_name), log_path)
    model = get_model(model_name)
    model.eval()

    with torch.no_grad():
        model = model.to(device)
        # all_outputs = {}
        # all_paths = {}

        outputs = []
        for image in tqdm(dataloader):
            image = image.to(device)
            output = model(image)
            output = output.squeeze()
            output = output.detach().cpu().numpy()
            outputs.append(output)
            

    outputs = np.concatenate(outputs, axis=0)
    return outputs

def update_cache(filenames, 
                 data_dir,
                 labels, 
                 model_name,
                 n_gpu,
                 cache):
    image_paths = data_utils.get_image_paths(filenames, data_dir=data_dir)
    dataset = ImageNet(
        image_paths=image_paths,
        transform=None)
    
    dataloader = DataLoader(
        dataset=dataset,
        shuffle=False,
        batch_size=64,
        num_workers=8)
    
    features = run_model_features(dataloader,
        model_name=model_name,
        # config_dict,
        n_gpu=n_gpu,
        log_path=None)

    if len(filenames) == 1:
        features = np.expand_dims(features, axis=0)
        
    assert len(filenames) == len(features), "Filenames has length {} but features has length {}".format(len(filenames), len(features))
    # Update cache
    # cache = {}
    for filename, label, feature in zip(filenames, labels, features):
        cache[filename] = {
            'label': label,
            'features': feature
        }
    return cache
    
def get_features(filenames,
                 data_dir,
                 labels,
                 split,
                 model_name,
                 n_gpu,
                 log_path=None):
    '''
    Load features from cache or run model to update cache 

    Returns:
        features : N x D np.array
    '''
    cache_dir = os.path.join('baselines', 'image_models', model_name, 'cache')
    cache_path = os.path.join(cache_dir, '{}_features_cache.pickle'.format(split))

    if os.path.exists(cache_path):
        cache = utils.read_file(cache_path)
    else:
        cache = {}

    # cached_filenames = set(cache['filenames'])
    non_cached_filenames = []
    non_cached_labels = []
    cached_filenames = []
    for filename, label in zip(filenames, labels):
        if filename in cache:
            cached_filenames.append(filename)
        else:
            non_cached_filenames.append(filename)
            non_cached_labels.append(label)
    assert len(non_cached_filenames) == len(non_cached_labels)

    if len(non_cached_filenames) > 0:
        utils.informal_log("Updating cache with {} samples".format(len(non_cached_filenames)), log_path)
        cache = update_cache(
            filenames=non_cached_filenames,
            data_dir=data_dir,
            labels=non_cached_labels,
            model_name=model_name,
            n_gpu=n_gpu,
            cache=cache)
        utils.write_file(cache, cache_path, overwrite=True)

    # labels = []
    features = []
    for filename in filenames:
        data = cache[filename]
        # labels.append(data['label'])
        features.append(data['features'])

    return np.stack(features, axis=0)
        

'''
Get train/test features and labels
'''
def get_test_features_and_labels(gpt_outputs_csv_path,
                                 model_name,
                                 data_dir = 'data/ILSVRC2012/train',
                                 n_gpu=1,
                                 log_path=None):
    gpt_outputs_df = utils.read_file(gpt_outputs_csv_path)
    # test_image_paths = get_image_paths_from_df(
    #     df=gpt_outputs_df,
    #     filename_column='filename',
    #     data_dir=data_dir)

    test_labels = gpt_outputs_df['real_label'].to_list()
    test_filenames = gpt_outputs_df['filename'].to_list()

    test_features = get_features(
        filenames=test_filenames,
        data_dir=data_dir,
        labels=test_labels,
        split='test',
        model_name=model_name,
        n_gpu=n_gpu,
        log_path=log_path)


    return test_filenames, test_labels, test_features

def get_train_features_and_labels(k_shot_train_csv_path,
                                  train_pool_path,
                                  # Select train samples params
                                  save_train_csv_path,
                                  n_train,
                                  select_train_seed,
                                  drop_duplicates_subset,
                                  # Get features params
                                  model_name,
                                  data_dir='data/ILSVRC2012/train',
                                  n_gpu=1,
                                  log_path=None):
    '''
    Obtain correct # of training samples and features and labels for training samples
    '''

    k_shot_train_df = utils.read_file(k_shot_train_csv_path)
    class_name_column = data_utils.get_class_name_column(k_shot_train_csv_path)
    n_classes = len(set(k_shot_train_df[class_name_column].to_list()))

    # Load training DF or make from scratch
    if save_train_csv_path is not None and os.path.exists(save_train_csv_path):
        train_df = utils.read_file(save_train_csv_path)
        n_short = n_classes * n_train - len(train_df)
    else:
        # Read in pool dataframe
        train_pool_df = utils.read_file(train_pool_path)
        
        train_df, n_short = baseline_utils.get_train_all_classes(
            k_shot_train_df=k_shot_train_df,
            train_pool_df=train_pool_df,
            class_name_column=class_name_column,
            n_train=n_train,
            select_train_seed=select_train_seed,
            drop_duplicates_subset=drop_duplicates_subset,
            log_path=log_path)
        if save_train_csv_path is not None:
            utils.write_file(train_df, save_train_csv_path, overwrite=True)


    if n_short > 0:
        utils.informal_log("Short {} samples due to not enough samples / class".format(n_short))
    assert len(train_df) == n_classes * n_train - n_short, "Expected {} * {} = {} samples in train_df, received {}".format(
        n_classes, n_train, n_classes * n_train, len(train_df))
        
    # Get features from cache or run model
    train_labels = train_df[class_name_column].to_list()
    train_filenames = train_df['filename'].to_list()

    train_features = get_features(
        filenames=train_filenames,
        data_dir=data_dir,
        labels=train_labels,
        split='train',
        model_name=model_name,
        n_gpu=n_gpu,
        log_path=log_path)


    return train_filenames, train_labels, train_features

def get_features_labels(trial_dir,
                        model_name,
                        data_dir,
                        n_gpu,
                        n_train,
                        select_train_seed=0,
                        drop_duplicates_subset=['index', 'filename'],
                        save_dir=None,
                        log_path=None):
    
    gpt_outputs_csv_path = os.path.join(trial_dir, 'gpt_outputs.csv')
    
    test_filenames, test_labels, test_features = get_test_features_and_labels(
        gpt_outputs_csv_path=gpt_outputs_csv_path,
        model_name=model_name,
        data_dir=data_dir,
        n_gpu=n_gpu,
        log_path=log_path)

    k_shot_train_csv_path = data_utils.get_train_csv_path(gpt_outputs_csv_path)
    train_pool_csv_path = os.path.join(os.path.dirname(k_shot_train_csv_path), 'train_split.csv')

    if save_dir is not None:
        save_train_csv_path = os.path.join(save_dir, 'train.csv'.format(n_train))
    else:
        save_train_csv_path = None
    train_filenames, train_labels, train_features = get_train_features_and_labels(
        k_shot_train_csv_path=k_shot_train_csv_path,
        train_pool_path=train_pool_csv_path,
        # Select train samples params
        save_train_csv_path=save_train_csv_path,
        n_train=n_train,
        select_train_seed=select_train_seed,
        drop_duplicates_subset=drop_duplicates_subset,
        # Get features params
        model_name=model_name,
        data_dir=data_dir,
        n_gpu=n_gpu,
        log_path=log_path)

    return {
        'train': [train_filenames, train_labels, train_features],
        'test': [test_filenames, test_labels, test_features]
    }
    
'''
Train classifier head on top of features
'''
def train_linear_layer(train_features,
                       train_labels,
                       test_features,
                       test_labels,
                       # MLP parameters
                       max_iter=500,
                       lr=1e-3,
                       log_path=None,
                       random_state=None):
                    #    debug=False):
    '''
    Given train and test features and labels, fit an MLPClassifier and return metrics on test features
    '''
    class_list = list(sorted(list(set(train_labels))))
    n_labels = len(class_list)

    # Hyperparam search for best LR
    if type(lr) == list:
        utils.informal_log("Performing hyperparameter search on learning rate...", log_path)
        lrs = lr
        best_loss = np.inf
        # best_val = 0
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
            random_state=random_state)

        best_classifier.fit(train_features, train_labels)
    
    assert best_classifier.n_layers_ == 2
    test_predictions = best_classifier.predict(test_features)

    metrics = calculate_metrics(
        labels=test_labels,
        predictions=test_predictions,
        class_list=class_list)
    return metrics

def process_trials(metrics_df):
    mean_acc = metrics_df['accuracy'].mean()
    std_acc = metrics_df['accuracy'].std()
    summary = {
        'n_trials': len(metrics_df),
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc
    }
    return summary

def repeat_trials(trial_dir, 
                  data_dir, 
                  n_trials,
                  # Parameters for selecting training samples
                  model_name, 
                  n_gpu,
                  n_train_per_class,
                  select_train_seed,
                  drop_duplicates_subset,
                  # MLP parameters
                  max_iter=500,
                  lr=1e-3,
                  log_path=None,
                  random_state=None,
                  debug=False):
    save_dir = os.path.join(dir, 'baselines', 'image_models', model_name, 'n_train_{}'.format(n_train_per_class))
    log_dir = os.path.join(save_dir, 'logs')
    utils.ensure_dir(log_dir)
    log_path = os.path.join(log_dir, '{}.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    
    metrics_save_path = os.path.join(save_dir, '{}_trials.csv'.format(n_trials))
    summary_save_path = os.path.join(save_dir, '{}_summary.json'.format(n_trials))
    if os.path.exists(metrics_save_path):
        utils.informal_log("Metrics exist at {}. Remove file to re-run trials".format(metrics_save_path), log_path)
        metrics_df = utils.read_file(metrics_save_path)
        summary = process_trials(metrics_df)
        utils.informal_log("Summary of trials: {}".format(summary), log_path)
        utils.write_file(summary, summary_save_path, overwrite=True)

        return summary
    
    data = get_features_labels(
        trial_dir=trial_dir,
        model_name=model_name,
        data_dir=data_dir,
        n_gpu=n_gpu,
        n_train=n_train_per_class,
        select_train_seed=select_train_seed,
        drop_duplicates_subset=drop_duplicates_subset,
        save_dir=save_dir,
        log_path=log_path)

    train_filenames, train_labels, train_features = data['train']
    test_filenames, test_labels, test_features = data['test']

    if debug:
        test_filenames = test_filenames[:100]
        test_labels = test_labels[:100]
        test_features = test_features[:100]

    # class_list = list(sorted(list(set(train_labels))))
    # n_labels = len(class_list)
    metrics = []
    for idx in range(n_trials):
        utils.informal_log("Trial {}/{}...".format(idx+1, n_trials), log_path)
        trial_metrics = train_linear_layer(
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            # MLP parameters
            max_iter=max_iter,
            lr=lr,
            log_path=log_path,
            random_state=random_state)
        
        trial_metrics['n_trial'] = idx
        metrics.append(trial_metrics)
        utils.informal_log(trial_metrics, log_path)
    metrics_df = pd.DataFrame(metrics)

    utils.write_file(metrics_df, metrics_save_path)
    summary = process_trials(metrics_df)
    utils.informal_log("Summary of trials: {}".format(summary), log_path)
    utils.write_file(summary, summary_save_path, overwrite=True)

    return summary


if __name__ == "__main__":
    # Parameters for extracting features
    model_name = 'moco_resnet50' # Have done 'dino_vits16' and 'moco_resnet50'
    n_gpu = 1
    data_dir = 'data/ILSVRC2012/train'

    # Training sample selection
    n_train_per_class = [3, 4, 8, 16, 32]
    # n_train_per_class = 3
    select_train_seed = 0
    drop_duplicates_subset = ['index', 'filename']
    
    # MLPClassifier Parameters
    max_iter = 5000
    lr = [0.5, 0.1, 0.05, 0.01, 0.001, 1e-4]
    random_state_seed = 54879452
    random_state = np.random.RandomState(random_state_seed)
    n_trials = 25

    debug = False

    output_dirs = [
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/2_classes/class_col_category0/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/9_classes/class_col_category1/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/',
        # 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/22_classes/class_col_category2/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40',
        'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40/'
    ]

    summaries = []
    trial_descriptions = []
    for dir in output_dirs:
        class_name_column = data_utils.get_class_name_column(dir)
        if type(n_train_per_class) == int:
            trial_descriptions.append("{}, n_train = {}".format(class_name_column, n_train_per_class))
            summary = repeat_trials(
                trial_dir=dir,
                data_dir=data_dir,
                n_trials=n_trials,
                # Obtain features Params
                model_name=model_name,
                n_gpu=n_gpu,
                n_train_per_class=n_train_per_class,
                select_train_seed=select_train_seed,
                drop_duplicates_subset=drop_duplicates_subset,
                # MLP Classifier Params
                lr=lr,
                max_iter=max_iter,
                random_state=random_state,
                debug=debug)
            summaries.append(summary)

        else:
            
            for n_train in n_train_per_class:
                utils.informal_log("{}, n_train = {}".format(
                    class_name_column, n_train))
                trial_descriptions.append("{}, n_train = {}".format(
                    class_name_column, n_train))
                
                summary = repeat_trials(
                    trial_dir=dir,
                    data_dir=data_dir,
                    n_trials=n_trials,
                    # Obtain features Params
                    model_name=model_name,
                    n_gpu=n_gpu,
                    n_train_per_class=n_train,
                    select_train_seed=select_train_seed,
                    drop_duplicates_subset=drop_duplicates_subset,
                    # MLP Classifier Params
                    lr=lr,
                    max_iter=max_iter,
                    random_state=random_state,
                    debug=debug)
                summaries.append(summary)
        
    for description, summary in zip(trial_descriptions, summaries):
        print(description)
        print(summary)
        print('---***---')