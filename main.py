import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import torchvision
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import time
import os
import copy
from probability_extraction import *
import argparse

# Set custom directory for pretrained models
os.environ['TORCH_HOME'] = os.path.join(os.path.dirname(__file__), 'model')

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_directory', type=str, required = True, help='Directory where data is stored')
    parser.add_argument('--epochs', type=int, default = 25, help='Number of epochs to run the models')
    parser.add_argument('--patience', type=int, default = 5, help='Early stopping patience (default: 5)')
    args = parser.parse_args()

    data_dir = args.data_directory
    patience = args.patience

    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
        'val': transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x),
                                              data_transforms[x])
                      for x in ['train', 'val']}
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=16,
                                                 shuffle=True, num_workers=0)
                  for x in ['train', 'val']}
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(class_names)
    print(f"Using device: {device}")

    # Skip visualization to avoid global variable issues
    # Get a batch of training data
    # inputs, classes = next(iter(dataloaders['train']))
    # Make a grid from batch
    # out = torchvision.utils.make_grid(inputs)
    # imshow(out, title=[class_names[x] for x in classes])

    #Get probability distributions from the 4 models
    num_epochs = args.epochs

    criterion = nn.CrossEntropyLoss()

    # VGG11
    print("\n" + "="*60)
    print("TRAINING MODEL 1/4: VGG11-BN")
    print("="*60)
    model = models.vgg11_bn(pretrained = True)
    num_ftrs = model.classifier[0].in_features
    model.classifier = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.0001, momentum = 0.99)
    step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size = 10, gamma=0.1)
    model = train_model(model, criterion, optimizer, step_lr_scheduler, dataloaders, dataset_sizes, device, data_dir, num_epochs=num_epochs, model_name='Kaggle_vgg11', patience=patience)
    get_probability(image_datasets,model,data_dir,model_name='Kaggle_vgg11',num_classes=num_classes,device=device)

    # GoogleNet
    print("\n" + "="*60)
    print("TRAINING MODEL 2/4: GoogLeNet")
    print("="*60)
    model = models.googlenet(pretrained = True, aux_logits=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.0001, momentum = 0.99)
    step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size = 10, gamma=0.1)
    model = train_model(model, criterion, optimizer, step_lr_scheduler, dataloaders, dataset_sizes, device, data_dir, num_epochs=num_epochs, model_name='Kaggle_googlenet', patience=patience)
    get_probability(image_datasets,model,data_dir,model_name='Kaggle_googlenet',num_classes=num_classes,device=device)

    # SqueezeNet
    print("\n" + "="*60)
    print("TRAINING MODEL 3/4: SqueezeNet")
    print("="*60)
    model = models.squeezenet1_1(pretrained = True)
    model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=(1,1), stride=(1,1))
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.0001, momentum = 0.99)
    step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size = 10, gamma=0.1)
    model = train_model(model, criterion, optimizer, step_lr_scheduler, dataloaders, dataset_sizes, device, data_dir, num_epochs=num_epochs, model_name='Kaggle_squeezenet', patience=patience)
    get_probability(image_datasets,model,data_dir,model_name='Kaggle_squeezenet',num_classes=num_classes,device=device)

    # WideResNet
    print("\n" + "="*60)
    print("TRAINING MODEL 4/4: WideResNet-50-2")
    print("="*60)
    model = models.wide_resnet50_2(pretrained = True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.0001, momentum = 0.99)
    step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size = 10, gamma=0.1)
    model = train_model(model, criterion, optimizer, step_lr_scheduler, dataloaders, dataset_sizes, device, data_dir, num_epochs=num_epochs, model_name='Kaggle_wideresnet', patience=patience)
    get_probability(image_datasets,model,data_dir,model_name='Kaggle_wideresnet',num_classes=num_classes,device=device)

    #Perform the ensemble
    from ensemble import *

    print("\n" + "="*50)
    print("PERFORMING ENSEMBLE WITH SUGENO FUZZY INTEGRAL")
    print("="*50)

    prob1,labels = getfile("Kaggle_vgg11")
    prob2,_ = getfile("Kaggle_squeezenet")
    prob3,_ = getfile("Kaggle_googlenet")
    prob4,_ = getfile("Kaggle_wideresnet")

    ensemble_sugeno(labels,prob1,prob2,prob3,prob4)
