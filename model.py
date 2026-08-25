import torch
import torch.nn.functional as F
from torch import nn, optim
import click



class MyAwesomeModel(nn.Module):
    def __init__(self, hidden_size: int, output_size: int, drop_p: float = 0.3) -> None:
        """Builds a feedforward network with arbitrary hidden layers.
        Arguments
        ---------
        hidden_size: integer, size of dense layer
        output_size: number of classes
        drop_p: dropout rate
        """
        super().__init__()
        # Input to a hidden layer
        self.num_classes = output_size

        self.arch = nn.Sequential(
            nn.Conv2d(
                in_channels=1, out_channels=16, kernel_size=3, padding=1, stride=1
            ),
            # convolution output dim (16, 28, 28)
            nn.BatchNorm2d(16),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # pooling output dim (16, 14, 14)
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=5, padding=2),
            nn.Dropout2d(p=drop_p),
            # convolution output dim (8, 14, 14)
            nn.MaxPool2d(kernel_size=2, stride=2),
            # polling output dim (8, 7, 7)
            nn.ReLU(inplace=True),
        )

        # fully connected output layers
        # [(W-K+2P)/S]+1
        self.fc1_features = 8 * 7 * 7
        self.fc1 = nn.Linear(in_features=self.fc1_features, out_features=hidden_size)
        self.fc2 = nn.Linear(in_features=hidden_size, out_features=self.num_classes)

    def forward(self, x):

        x = self.arch(x)
        x = x.view(-1, self.fc1_features)
        x = F.relu(self.fc1(x))

        return F.log_softmax(self.fc2(x), dim=1)


def validation(model, testloader, criterion, device):
    """Run a full pass over testloader and return cumulative loss and accuracy.

    Parameters
    ----------
    model     : nn.Module  - the network (already moved to *device*)
    testloader: DataLoader
    criterion : loss function
    device    : torch.device - cpu or cuda
    """
    accuracy = 0
    test_loss = 0
    for images, labels in testloader:
        # FIX 9 (validation device): move batch to the same device as the model
        images, labels = images.to(device), labels.to(device)

        # FIX 4 (validation): use __call__ instead of explicit .forward()
        output = model(images)
        test_loss += criterion(output, labels).item()

        ## Calculating the accuracy
        # Model's output is log-softmax, take exponential to get the probabilities
        ps = torch.exp(output)
        # Class with highest probability is our predicted class, compare with true label
        equality = labels.data == ps.max(1)[1]
        # FIX 9: use .float() instead of legacy .type_as(torch.FloatTensor())
        # so this works correctly on both CPU and GPU tensors
        accuracy += equality.float().mean()

    return test_loss, accuracy


def train(
    model, trainloader, testloader, criterion, optimizer=None, epochs=5, print_every=40
):
    # FIX 1: automatic device detection - uses GPU when available, otherwise CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # Move the model to the selected device once, before the loop
    model.to(device)

    if optimizer is None:
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    steps = 0
    for e in range(epochs):
        # Model in training mode, dropout is on
        model.train()

        # FIX 2: reset running_loss at the start of every epoch so the logged
        # value never silently accumulates across epoch boundaries
        running_loss = 0

        for images, labels in trainloader:
            steps += 1

            # FIX 1 (continued): move every batch to the target device
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            # FIX 4: call model(...) via __call__ instead of model.forward(...)
            # so that all registered hooks are executed correctly
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if steps % print_every == 0:
                # Model in inference mode, dropout is off
                model.eval()

                # Turn off gradients for validation, will speed up inference
                with torch.no_grad():
                    test_loss, accuracy = validation(model, testloader, criterion, device)

                print(
                    "Epoch: {}/{}.. ".format(e + 1, epochs),
                    "Training Loss: {:.3f}.. ".format(running_loss / print_every),
                    "Test Loss: {:.3f}.. ".format(test_loss / len(testloader)),
                    "Test Accuracy: {:.3f}".format(accuracy / len(testloader)),
                )

                running_loss = 0

                # Make sure dropout and grads are on for training
                model.train()

        # FIX 3: print a clean per-epoch summary so overall progress is always visible
        print("-- Epoch {}/{} complete.".format(e + 1, epochs))
