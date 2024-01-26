import argparse
import os, sys
sys.path.insert(0, '/n/fs/ac-project/anaconda3/envs/llm-fsl-env')
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision
from tqdm import tqdm
sys.path.insert(0, 'src')
from utils import utils, baseline_utils
from baselines.image_model_baselines import get_image_paths_from_df, prepare_device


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
        


def train(n_classes=86,
          model_arch='resnet50',
          # Data parameters
          output_dir = 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40',
          n_train=100,
          filename_column='filename',
          class_name_column='category3',
          data_dir='data/ILSVRC2012/train',
          train_val_split=[0.95, 0.05],
          batch_size=64,
          num_workers=8,
          generator_seed=53297,
          # Training params 
          learning_rate=0.01,
          n_gpu=1,
          n_epochs=50):
    
    train_csv_path = os.path.join(output_dir, 'csvs', '3_shot_train_df.csv')
    train_pool_csv_path = os.path.join(output_dir, 'csvs', 'train_split.csv')
    # Logging
    log_params = {
        'n_train': n_train,
        'batch_size': batch_size,
        'n_epochs': n_epochs,
        'lr': learning_rate,
        'train_val_split': '_'.join([str(i) for i in train_val_split])
    }
    params_string = ''
    for k, v in log_params.items():
        params_string += '{}_{}-'.format(k, v)
    params_string = params_string[:-1]
    save_dir = os.path.join(
        output_dir, 
        'baselines', 
        'image_scratch', 
        model_arch,
        params_string)
    utils.ensure_dir(save_dir)
    log_path = utils.make_log_path(save_dir)

    # Obtain uninitialized architecture
    model = torch.hub.load(
        'pytorch/vision:v0.10.0', 
        model_arch, 
        weights=None, 
        num_classes=n_classes)

    # Load data
    train_df = utils.read_file(train_csv_path)
    train_pool_df = utils.read_file(train_pool_csv_path)
    train_df, n_short = baseline_utils.get_train_all_classes(
        k_shot_train_df=train_df,
        train_pool_df=train_pool_df,
        class_name_column=class_name_column,
        n_train=n_train,
        select_train_seed=0,
        log_path=log_path)

    image_paths = get_image_paths_from_df(
        df=train_df,
        filename_column=filename_column,
        data_dir=data_dir)

    # Convert labels into indices
    label_strings = train_df[class_name_column]
    unique_labels = list(sorted(list(set(label_strings))))
    label_idx_dict = {}
    for idx, label_string in enumerate(unique_labels):
        label_idx_dict[label_string] = idx
    label_idxs = [label_idx_dict[label_string] for label_string in label_strings]

    # Save label mapping
    label_mapping_path = os.path.join(save_dir, 'label_idx_mapping.json')
    label_list_path = os.path.join(save_dir, 'labels.txt')
    utils.write_file(label_idx_dict, label_mapping_path)
    utils.write_file(unique_labels, label_list_path)


    dataset = ImageNet(
        image_paths=image_paths,
        labels=label_idxs)

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset=dataset, 
        lengths=train_val_split,
        generator=torch.Generator().manual_seed(generator_seed))

    train_dataloader = DataLoader(
        dataset=train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers)

    val_dataloader = DataLoader(
        dataset=val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers)

    # Set optimizer, device, loss function

    # optimizer = torch.optim.Adam([
    #     {
    #         'params': model.parameters()
    #     }],
    #     lr=learning_rate)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9
    )

    device, _ = prepare_device(n_gpu_use=n_gpu)

    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    model = model.to(device)

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_acc = 0
    best_epoch = -1
    model_dir = os.path.join(save_dir, 'model_checkpoints')
    utils.ensure_dir(model_dir)
    best_model_save_path = os.path.join(model_dir, 'best.pth')

    optimizer.zero_grad()
    for epoch_idx in range(n_epochs):
        utils.informal_log("Epoch {}/{}...".format(epoch_idx + 1, n_epochs), log_path)
        epoch_loss = 0
        epoch_predictions = []
        epoch_labels = []
        for images, labels in tqdm(train_dataloader):
            images = images.to(device)
            logits = model(images).cpu()
            predictions = torch.argmax(logits, dim=1)
            epoch_predictions.append(predictions)
            epoch_labels.append(labels)
            # softmax = logits.softmax(dim=1)
            
            # print(labels.shape)
            # print(softmax.shape)
            
            loss = loss_fn(logits, labels)
            epoch_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        epoch_predictions = torch.cat(epoch_predictions, dim=0)
        epoch_labels = torch.cat(epoch_labels, dim=0)
        train_acc = torch.sum(epoch_predictions == epoch_labels) / len(epoch_labels)

            
        train_losses.append(epoch_loss)
        if train_val_split[1] > 0:
            with torch.no_grad():
                model.eval()
                val_loss = 0
                val_labels = []
                val_predictions = []
                for images, labels in val_dataloader:
                    images = images.to(device)
                    logits = model(images).cpu()
                    # softmax = torch.softmax(logits, dim=1)
                    predictions = torch.argmax(logits, dim=1)
                    
                    val_loss += loss_fn(logits, labels).item()
                    val_labels.append(labels)
                    val_predictions.append(predictions)

                val_labels = torch.cat(val_labels, dim=0)
                val_predictions = torch.cat(val_predictions, dim=0)

                val_accuracy = torch.sum(val_labels ==  val_predictions) / len(val_labels)
                val_losses.append(val_loss)
                val_accs.append(val_accuracy)

                # Save best model
                if val_accuracy > best_acc:
                    best_acc = val_accuracy
                    best_epoch = epoch_idx + 1
                    torch.save(model.state_dict(), best_model_save_path)
                    utils.informal_log("Saved best model to {}".format(best_model_save_path), log_path)

            model.train()
            utils.informal_log("Train Loss: {:.2f} Train Acc: {:.2f} \tValidation Loss: {:.2f} \tValidation Accuracy: {:.2f}".format(
                epoch_loss, train_acc, val_loss, val_accuracy), log_path)
        else:
            utils.informal_log("Epoch Loss: {:.2f}".format(
                epoch_loss), log_path)
    
    last_model_save_path = os.path.join(model_dir, 'epoch_{}.pth'.format(n_epochs))
    torch.save(model.state_dict(), last_model_save_path)
    utils.informal_log("Saved last model to {}".format(last_model_save_path), log_path)
    utils.informal_log("Best performance: {:.2f} from epoch {}".format(best_acc, best_epoch + 1), log_path)
    losses_dict = {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_acc': val_accs
    }
    losses_save_path = os.path.join(save_dir, 'losses.pth')
    utils.write_file(losses_dict, losses_save_path, overwrite=True)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--n_train', type=int, default=3)
    parser.add_argument('--train_split', type=float, nargs='+', default = [0.95, 0.05])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--n_epochs', type=int, default=50)

    args = parser.parse_args()

    # Model Parameters
    n_classes = 86
    model_arch = 'resnet50'

    # Data parameters
    output_dir = 'saved/3_shot/imagenet_captions/clean_filter_lang/hierarchy/c0_2-c1_9-c2_22-c3_86-12_19_2023/tags_column/86_classes/class_col_category3/subset_all/prompt_none/fake_label_fake_gpt_0/mask_label_[OMIT]/gpt-4-32k/sample_k_seed_0/shuffle_train_seed_0/shuffle_class_list_0/shuffle_tags_0/50_10_40'
    # train_csv_path = os.path.join(output_dir, 'csvs', '3_shot_train_df.csv')
    # train_pool_csv_path = os.path.join(output_dir, 'csvs', 'train_split.csv')
    # n_train = 
    filename_column = 'filename'
    class_name_column = 'category3'
    data_dir = 'data/ILSVRC2012/train'
    # train_val_split = [args.train_percent, 1 - args.train_percent]
    # batch_size = 64
    num_workers = 8
    generator_seed = 53297

    # Training params
    # learning_rate = 0.05
    n_gpu = 1
    # n_epochs = 50

    train(n_classes=n_classes,
          model_arch=model_arch,
          # Data parameters
          output_dir=output_dir,
          n_train=args.n_train,
          filename_column=filename_column,
          class_name_column=class_name_column,
          data_dir=data_dir,
          train_val_split=args.train_split,
          batch_size=args.batch_size,
          num_workers=num_workers,
          generator_seed=generator_seed,
          # Training params 
          learning_rate=args.lr,
          n_gpu=n_gpu,
          n_epochs=args.n_epochs)