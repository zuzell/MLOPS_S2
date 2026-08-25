import click
import torch
from torch import nn, optim

import model
from data import mnist
from model import MyAwesomeModel, validation


@click.group()
def cli():
    pass


@click.command()
@click.option("--lr", default=1e-3, help="learning rate to use for training")
def train(lr):
    print("Training day and night")
    print(lr)

    # FIX 7: constructor call now matches the actual __init__ signature
    # (hidden_size, output_size) instead of the stale (784, 10, [512, 256, 128])
    model1 = MyAwesomeModel(hidden_size=128, output_size=10)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model1.parameters(), lr=lr)
    trainloader, testloader = mnist()

    model.train(
        model1, trainloader, testloader, criterion, optimizer, epochs=5, print_every=40
    )

    checkpoint = {
        "hidden_size": 128,
        "output_size": 10,
        "state_dict": model1.state_dict(),
    }

    torch.save(checkpoint, "checkpoint.pth")


@click.command()
@click.argument("model_checkpoint")
def evaluate(model_checkpoint):

    print("Evaluating until hitting the ceiling")
    print(model_checkpoint)

    # TODO: Implement evaluation logic here
    model1 = torch.load(model_checkpoint)

    # FIX 8: removed the redundant first mnist() call; one call is enough
    _, testloader = mnist()
    criterion = nn.NLLLoss()

    # Resolve the device so validation() knows where to place batches
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model1.to(device)

    with torch.no_grad():
        test_loss, accuracy = validation(model1, testloader, criterion, device)
    print(f"test loss: {test_loss}, accuracy: {accuracy}")


cli.add_command(train)
cli.add_command(evaluate)


if __name__ == "__main__":
    cli()
