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

# ImageNet normalization values
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

def imshow(inp, title):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    plt.title(title)
    plt.show()

def plot(val_loss,train_loss,typ,model_name):
    plt.title("{} after epoch: {}".format(typ,len(train_loss)))
    plt.xlabel("Epoch")
    plt.ylabel(typ)
    plt.plot(list(range(len(train_loss))),train_loss,color="r",label="Train "+typ)
    plt.plot(list(range(len(val_loss))),val_loss,color="b",label="Validation "+typ)
    plt.legend()
    # Save plots to model/plots directory
    plot_dir = os.path.join(os.path.dirname(__file__), 'model', 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    plt.savefig(os.path.join(plot_dir, f"{model_name}_{typ}.png"))
#     plt.figure()
    plt.close()

def train_model(model, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device, data_dir, num_epochs=25, model_name="kaggle", patience=5):
    """
    Train model with early stopping

    Args:
        patience: Number of epochs to wait for improvement before stopping (default: 5)
    """
    val_loss_gph=[]
    train_loss_gph=[]
    val_acc_gph=[]
    train_acc_gph=[]
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    start_epoch = 0
    epochs_no_improve = 0  # Counter for early stopping

    # Setup save directories
    checkpoint_dir = os.path.join(os.path.dirname(__file__), 'model', 'checkpoint')
    weights_dir = os.path.join(os.path.dirname(__file__), 'model', 'weights')
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)

    # Try to resume from checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_checkpoint.pth")
    best_model_path = os.path.join(weights_dir, f"{model_name}.pth")

    if os.path.exists(checkpoint_path):
        print(f"==> Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        best_model_wts = checkpoint['best_model_wts']
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
        val_loss_gph = checkpoint.get('val_loss_gph', [])
        train_loss_gph = checkpoint.get('train_loss_gph', [])
        val_acc_gph = checkpoint.get('val_acc_gph', [])
        train_acc_gph = checkpoint.get('train_acc_gph', [])
        print(f"==> Resumed from epoch {start_epoch}, Best Acc: {best_acc:.4f}, No improvement for {epochs_no_improve} epochs")

    for epoch in range(start_epoch, num_epochs):
        print('Epoch {}/{}'.format(epoch+1, num_epochs))
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1) #was (outputs,1) for non-inception and (outputs.data,1) for inception
                    loss = criterion(outputs, labels)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            if phase == 'train':
              train_loss_gph.append(epoch_loss)
              train_acc_gph.append(epoch_acc)
            if phase == 'val':
              val_loss_gph.append(epoch_loss)
              val_acc_gph.append(epoch_acc)

            plot(val_loss_gph,train_loss_gph, "Loss", model_name)
            plot(val_acc_gph,train_acc_gph, "Accuracy", model_name)

            print('{} Loss: {:.4f} Acc: {:.4f}'.format(
                phase, epoch_loss, epoch_acc))

            # deep copy the model
            if phase == 'val' and epoch_acc >= best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0  # Reset counter when we improve
                torch.save(model.state_dict(), best_model_path)
                print(f'==>Best Model Saved to {best_model_path}')
            elif phase == 'val':
                epochs_no_improve += 1  # Increment counter if no improvement
                print(f'==>No improvement for {epochs_no_improve} epoch(s)')

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_acc,
                'best_model_wts': best_model_wts,
                'epochs_no_improve': epochs_no_improve,
                'val_loss_gph': val_loss_gph,
                'train_loss_gph': train_loss_gph,
                'val_acc_gph': val_acc_gph,
                'train_acc_gph': train_acc_gph,
            }
            torch.save(checkpoint, checkpoint_path)
            print(f'==>Checkpoint Saved at epoch {epoch+1}')

        # Early stopping check
        if epochs_no_improve >= patience:
            print(f'\n==>Early Stopping: No improvement for {patience} consecutive epochs')
            print(f'==>Best validation accuracy: {best_acc:.4f}')
            break

        print()

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    print('Best val Acc: {:4f}'.format(best_acc))

    # load best model weights
    model.load_state_dict(best_model_wts)

    # Remove checkpoint file after successful training
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print('==>Checkpoint removed (training completed)')

    return model

# Getting Proba distribution
def get_probability(image_datasets,model,data_dir,model_name,num_classes,device):
    print("\nGetting the Probability Distribution")
    testloader=torch.utils.data.DataLoader(image_datasets['val'],batch_size=1)

    model=model.eval()

    correct = 0
    total = 0
    import csv
    import numpy as np

    # Save probabilities to model/probabilities directory
    prob_dir = os.path.join(os.path.dirname(__file__), 'model', 'probabilities')
    os.makedirs(prob_dir, exist_ok=True)
    prob_file = os.path.join(prob_dir, f"{model_name}.csv")

    f = open(prob_file,'w+',newline = '')
    writer = csv.writer(f)

    with torch.no_grad():
          num = 0
          temp_array = np.zeros((len(testloader),num_classes))
          for data in testloader:
              images, labels = data
              labels=labels.to(device)
              outputs = model(images.to(device))
              _, predicted = torch.max(outputs, 1)
              total += labels.size(0)
              correct += (predicted == labels).sum().item()
              prob = torch.nn.functional.softmax(outputs, dim=1)
              temp_array[num] = np.asarray(prob[0].tolist()[0:num_classes])
              num+=1
    print("Accuracy = ",100*correct/total)

    for i in range(len(testloader)):
      writer.writerow(temp_array[i].tolist())
    f.close()


