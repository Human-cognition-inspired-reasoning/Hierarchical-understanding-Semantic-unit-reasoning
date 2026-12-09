import os

import torch
import wandb
from tqdm import tqdm

import argparse
from torch import nn
from torch.nn import functional as F

import torchvision.datasets as dsets
import torchvision.transforms as transforms
from discpc import discPC

def val_model(model,run_config, dataloader, device):
    model.eval()
    top5_correct =0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            x, y = batch[0].to(device), batch[1].to(device)
            if "MLP" in run_config["model"]:
                x = x.view(x.size(0), -1)

            outputs = model.y_pred(x)
            _, predicted = torch.max(outputs.data, 1)
            _, predicted_top5 = torch.topk(outputs.data, 5, dim=1)
            total += y.size(0)
            top5_correct += (predicted_top5 == y.view(-1, 1)).sum().item()
            correct += (predicted == y).sum().item()
            
    accuracy = correct / total
    top5_accuracy = top5_correct / total
    
    return accuracy, top5_accuracy


def save_data(run_config, type, data,save_dir=None):
    save_path = os.path.join(save_dir, f"PC_{run_config['model']}_{run_config['dataset']}_{type}.pt")
    torch.save(data, save_path)

def train_model(run_config):
    torch.manual_seed(run_config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ## dataset
    if run_config["dataset"] == "MNIST":
        transfrom = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        train_dataset = dsets.MNIST(root="/home/yunjicho/PC_project/my_pc/data", train=True, transform=transfrom, download=True)
        test_dataset = dsets.MNIST(root="/home/yunjicho/PC_project/my_pc/data", train=False, transform=transfrom, download=True)
        
    elif run_config["dataset"] == "CIFAR10":
        transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                            (0.2470, 0.2435, 0.2616))
    ])
        train_dataset = dsets.CIFAR10(root="/home/yunjicho/PC_project/my_pc/data", train=True, transform=transform, download=True)
        test_dataset = dsets.CIFAR10(root="/home/yunjicho/PC_project/my_pc/data", train=False, transform=transform, download=True)
    elif run_config["dataset"] == "CIFAR100":
        transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5071, 0.4867, 0.4408),
            std=(0.2675, 0.2565, 0.2761)
        )
    ])
        train_dataset = dsets.CIFAR100(root="/home/yunjicho/data", train=True, transform=transform, download=True)
        test_dataset = dsets.CIFAR100(root="/home/yunjicho/data", train=False, transform=transform, download=True)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=run_config["batch_size"], shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=run_config["batch_size"], shuffle=False)   
    ## model
    
    print(len(train_dataloader))

        
    model = discPC(
        dataset=run_config["dataset"],
        model_name=run_config["model"],
        output_scale=run_config["output_scale"],
        s_lr=run_config["s_lr"],
        s_decay=0.0,
        w_lr=run_config["w_lr"],
        w_decay=run_config["w_decay"],
        output_loss=run_config["output_loss"],
        nm_batch=len(train_dataloader),
        nm_epochs=run_config["nm_epochs"],
        iters=run_config["iters"],
        activation=run_config["activation"],
        weight_init=run_config["weight_init"]


    ).to(device)
    
    weight_optimizer = torch.optim.Adam(model.layers.parameters(), lr=run_config["w_lr"], weight_decay=run_config["w_decay"])

    history_weight_grads = []
    history_weights = []
    history_state_updates = []
    for epoch in range(run_config["nm_epochs"]):
        model.train()
        pbar = tqdm(train_dataloader, desc="Training Progress")

        for batch_idx, batch in enumerate(pbar):
           # print(batch[0].shape, batch[1].shape)
            x, y = batch[0].to(device), batch[1].to(device)
            if run_config["dataset"] == "CIFAR10" or run_config["dataset"] == "MNIST":
                y = F.one_hot(y, num_classes=10).float()
            elif run_config["dataset"] == "CIFAR100":
                y = F.one_hot(y, num_classes=100).float()
                
            if "MLP" in run_config["model"]:
                x = x.view(x.size(0), -1)
            model.state_update_history = {
                "E_total": [],
                "E_layers": [],
                "grad": [],
                "state_norms": [],
            }
                
            weight_optimizer.zero_grad()
            model.forward(x,y)
            
            history_state_updates.append({
                "epoch": epoch,
                "batch": batch_idx,
                "batch_size": x.size(0),
                "iterations": model.state_update_history,
            })
            E_total= model.E_local(x,y,model.states)
            
            wandb.log({
                    "E_total": E_total,
                
                })
            
            loss = E_total / len(train_dataloader)
            loss.backward()
            
            pbar.set_postfix({"Loss": loss.item(), "Batch": batch_idx})
            
        
            weight_grad_dict = {}
            weight_dict = {}
            
            epoch_grad_dict = {}
            for name, param in model.named_parameters():

                weight_dict[name] = (param.data.clone().detach()**2).mean(). item()
                if param.grad is not None:
                    g = param.grad.detach()
                    weight_grad_dict[name] = (g**2).mean().item()
                
                # 마스터 리스트에 이번 에폭의 결과 저장
            history_weight_grads.append(weight_grad_dict)
            history_weights.append(weight_dict)
            weight_optimizer.step() 
                  
        
        val_acc, val_top5_acc,  = val_model(model, run_config, test_dataloader, device)
        print(f"Loss: {loss.item()}, Validation Accuracy: {val_acc:.4f}, Top-5 Accuracy: {val_top5_acc:.4f}")
        wandb.log({"loss": loss.item(), "val_acc": val_acc, "val_top5_acc": val_top5_acc})                
    save_dir = f"result/{run_config['model']}/{run_config['seed']}/{run_config['activation']}/{run_config['weight_init']}"
    os.makedirs(save_dir, exist_ok=True)

    save_data(run_config, "PE", model.error_history, save_dir)
    save_data(run_config, "state", model.state_history, save_dir)
    save_data(run_config, "weight_grads", history_weight_grads, save_dir)
    save_data(run_config, "weights", history_weights, save_dir)
    save_data(run_config, "state_updates", history_state_updates, save_dir)

  
    

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="PC Image Classification")
    parser.add_argument("--model", type=str, default="MLP5", help="Model type (MLP5, MLP3)")
    parser.add_argument("--dataset", type=str, default="MNIST", help="Dataset (MNIST, CIFAR10, CIFAR100)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--activation", type=str, default="relu", help="Activation function (relu, gelu, tanh, leaky_relu, sigmoid, linear)")
    parser.add_argument("--noise_ratio", type=float, default=0.1, help="Noise ratio for training")
    parser.add_argument("--depth", type=int, default=8, help="Depth of the model")
    parser.add_argument("--iters", type=int, default=1, help="Number of iterations for state minimization")
    parser.add_argument("--weight_init", type=str, default="kaiming", help="Weight initialization method (kaiming, xavier, gaussian)")

    args = parser.parse_args()
    
    if args.dataset == "MNIST":
        epochs = 15
    elif args.dataset == "CIFAR10":
        epochs = 20
    elif args.dataset == "CIFAR100":
        epochs = 20
    
    if "4" in args.model:
        s_lr = 0.01
        w_lr = 0.001
    elif "8"  in args.model:
        s_lr = 0.01
        w_lr = 0.001
    elif "16" in args.model:
        s_lr = 0.01
        w_lr = 0.001
    else:
        s_lr = 0.01
        w_lr = 0.0001
            
    config = {
        "seed": args.seed,
        "batch_size": 256,
        "nm_epochs": epochs,
       # "nm_batches": 185, # for lr scheduler
        "iters": args.iters,
        "s_lr": s_lr,
        "w_lr":  w_lr,
        "w_decay": 0,
        "backbone":"discPC",
        "output_loss": "se",
        "model": args.model,                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            
        "activation": args.activation,
        "output_scale": 1.0,
        "dataset": args.dataset,
        "load_path": None,
        "save_path": None,
        "weight_init":args.weight_init,

       # "noise_ratio": args.noise_ratio
    }
    run_name = f"{config['backbone']}_{config['model']}_{config['dataset']}_seed{config['seed']}_{config['activation']}_{config['weight_init']}"
    wandb.init(project="baseline", config=config, name=run_name)

    train_model(config)
