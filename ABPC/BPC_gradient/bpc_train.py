import math
import os
os.environ['CUDA_VISIBLE_DEVICES']='3'

import torch
import wandb
import argparse
import itertools

from torch import nn
from torch.nn import functional as F
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from tqdm import tqdm

from bpc import BPC

#torch.backends.cudnn.enabled = False

def get_weight_layer(block):
    return next(
        m for m in block.modules()
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d))
    )
def val_model(model,run_config, dataloader, device):

    top5_correct =0
    correct = 0
    total = 0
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
        
        if run_config["dataset"] == "MNIST" or run_config["dataset"] == "CIFAR10":
            y = F.one_hot(y, num_classes=10).float()
        else:
            y = F.one_hot(y, num_classes=100).float()
        
        image = model.y_pred_down(y)
        mse = F.mse_loss(image, x, reduction='mean').item()
    
    # 2. RMSE 계산 (실제 에러 단위 복원용 직관적 지표)
    rmse = math.sqrt(mse)
            
    accuracy = correct / total
    top5_accuracy = top5_correct / total
    
    return accuracy, top5_accuracy, rmse,mse

@torch.no_grad()
def inspect_ff_features(model, x):
    was_training = model.training
    model.eval()

    s = x

    print("\n===== FF FEATURE DIAGNOSTICS =====")

    for i, layer in enumerate(model.layers_up):
        s = layer(s)

        features = s.flatten(1)

        # 샘플 간 차이
        sample_variation = (
            features.std(dim=0, unbiased=False)
            .mean().item()
        )

        # 전체 activation 크기
        rms = features.square().mean().sqrt().item()

        relative_variation = (
            sample_variation / (rms + 1e-12)
        )

        print(
            f"Layer {i}: "
            f"sample_var={sample_variation:.6e}, "
            f"rms={rms:.6e}, "
            f"relative_var={relative_variation:.6e}"
        )

    model.train(was_training)
    
    
def inspect_state_gradient_conflict(model, x, y):
    # Independent inference variables
    states = [
        s.detach().clone().requires_grad_(True)
        for s in model.states
    ]

    _, E_up, E_down = model.E_local(x, y, states)

    g_up = torch.autograd.grad(
        E_up, states, retain_graph=True
    )
    g_down = torch.autograd.grad(
        E_down, states
    )
    
    # print("\n===== STATE GRADIENT CONFLICT =====")
    # for i, t in enumerate(g_up):projection_mode
    #     print(f"Tensor {i}: shape={t.shape}, dtype={t.dtype}, device={t.device}")
    # for i, t in enumerate(g_down):
    #     print(f"Tensor {i}: shape={t.shape}, dtype={t.dtype}, device={t.device}")

    results = []

    for i, (gu, gd) in enumerate(zip(g_up, g_down)):
        a = gu.flatten()
        b = gd.flatten()

        cosine = F.cosine_similarity(
            a, b, dim=0, eps=1e-12
        ).item()

        results.append({
            "layer": i,
            "cosine": cosine,
            "up_norm": (
                model.alpha_up * a.norm()
            ).item(),
            "down_norm": (
                model.alpha_down * b.norm()
            ).item(),
        })
        
    model.states = [s.detach().clone().requires_grad_(False) for s in states]

    return results

 
def diagnose_bpc(model, x, y):
    was_training = model.training
    model.eval()

    # y는 실제 BPC 학습에 사용하는 target 형태
    # (예: MNIST one-hot label)와 동일해야 함
    label_ids = (
        y.argmax(dim=1)
        if y.ndim == 2
        else y.long()
    )

    # 1. 순수 Feedforward prediction
    with torch.no_grad():
        ff_states = model.ff_init(x)
        ff_logits = model.y_pred(x)

        ff_acc = (
            (ff_logits.argmax(dim=1) == label_ids)
            .float().mean().item()
        )

        ff_class_loss = model.class_loss(
            ff_logits, y
        ).item() / x.shape[0]

        ff_last_state = ff_states[-1].detach()

    # 2. 정답 y를 사용한 state inference
    # 반드시 no_grad 밖에서 실행
    inferred_states = model.minimize_state_energy(
        x, y,
        iters=model.iters,
        s_lr=model.s_lr
    )

    with torch.no_grad():
        inf_logits = model.layers_up[-1](
            inferred_states[-1]
        )

        inf_acc = (
            (inf_logits.argmax(dim=1) == label_ids)
            .float().mean().item()
        )

        inf_class_loss = model.class_loss(
            inf_logits, y
        ).item() / x.shape[0]

        E_total, E_up, E_down = model.E_local(
            x, y, inferred_states
        )

        # E_up에서 classification term 분리
        hidden_up = (
            E_up - model.class_loss(inf_logits, y)
        )

        # FF와 inferred 최상위 hidden state 차이
        state_gap = (
            inferred_states[-1] - ff_last_state
        ).square().mean().sqrt().item()

        # FF feature의 샘플 간 다양성
        features = ff_last_state.flatten(1)
        feature_variation = (
            features.std(dim=0, unbiased=False)
            .mean().item()
        )

        pred_hist = torch.bincount(
            ff_logits.argmax(dim=1),
            minlength=ff_logits.shape[1]
        )

        print("===== BPC DIAGNOSTICS =====")
        print(f"FF accuracy       : {ff_acc:.4f}")
        print(f"Inferred accuracy : {inf_acc:.4f}")
        print(f"FF class loss     : {ff_class_loss:.6f}")
        print(f"Inferred class loss: {inf_class_loss:.6f}")
        print(f"Hidden Up energy  : {hidden_up.item():.4e}")
        print(f"E_down            : {E_down.item():.4e}")
        print(
            f"Weighted E_down   : "
            f"{(model.alpha_down * E_down).item():.4e}"
        )
        print(f"Top state gap RMS : {state_gap:.6f}")
        print(f"Feature variation : {feature_variation:.6f}")
        print(f"FF predictions    : {pred_hist.tolist()}")

    model.train(was_training)


def get_per_neuron_angles(W, B):

    W_norm = torch.nn.functional.normalize(W, p=2, dim=1)
    B_norm = torch.nn.functional.normalize(B, p=2, dim=1)

    cosine_sim = (W_norm * B_norm).sum(dim=1).clamp(-1.0, 1.0)
    

    angles = torch.rad2deg(torch.acos(cosine_sim))
    return angles

def save_data(run_config, type, data,save_dir=None):
    save_path = os.path.join(save_dir, f"BPC_{run_config['model']}_{run_config['dataset']}_{type}.pt")
    torch.save(data, save_path)

ENERGY_KEYS = ("E_up", "E_down", "E_total")

def energy_values(row):
    return dict(zip(ENERGY_KEYS, row.tolist()))
def energy_metrics(prefix, row):
    return {f"{prefix}/{key}": value for key, value in energy_values(row).items()}

def train_model(run_config):
    torch.manual_seed(run_config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ## dataset
    if run_config["dataset"] == "MNIST":
    
        transfrom = transforms.Compose(
                [transforms.ToTensor(), 
                  transforms.Normalize((0.1307,), (0.3081,))
                #transforms.Normalize((0.5,), (0.5,))
                ])
        train_dataset = dsets.MNIST(root="/home/yunjicho/PC_project/my_pc/data", train=True, transform=transfrom, download=True)
        test_dataset = dsets.MNIST(root="/home/yunjicho/PC_project/my_pc/data", train=False, transform=transfrom, download=True)
        
    elif run_config["dataset"] == "CIFAR10":
        transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                            (0.2470, 0.2435, 0.2616))
      # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
        train_dataset = dsets.CIFAR10(root="/home/yunjicho/PC_project/my_pc/data", train=True, transform=transform, download=True)
        test_dataset = dsets.CIFAR10(root="/home/yunjicho/PC_project/my_pc/data", train=False, transform=transform, download=True)
    elif run_config["dataset"] == "CIFAR100":
        transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize( mean=(0.5071, 0.4867, 0.4408),std=(0.2675, 0.2565, 0.2761) )
       # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
        train_dataset = dsets.CIFAR100(root="/home/yunjicho/data", train=True, transform=transform, download=True)
        test_dataset = dsets.CIFAR100(root="/home/yunjicho/data", train=False, transform=transform, download=True)
    
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=run_config["batch_size"], shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=run_config["batch_size"], shuffle=False)
        
    ## model
    model = BPC(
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
        alpha_up=run_config["alpha_up"],
        alpha_down=run_config["alpha_down"],
        weight_init=run_config["weight_init"],
        projection_method=run_config["projection_method"],
        lambda_state=run_config["lambda_state"],
        align_eps=run_config["align_eps"]
        
       
    ).to(device)

    
    
    weight_optimizer = torch.optim.Adam(itertools.chain(model.layers_up.parameters(), model.layers_down.parameters()), lr=run_config["w_lr"], weight_decay=run_config["w_decay"])
    
    wandb.define_metric("train_step")
    wandb.define_metric("weight/*", step_metric="train_step")
    wandb.define_metric("state_step")
    wandb.define_metric("state/*", step_metric="state_step")
    history_state_grads = []
    
    history_weight_grads = []
    history_weights = []
    history_state_direction = []
    history_align_losses = []
    history_state_energy = []
    history_weight_energy = []
    log_state_iters = run_config.get("log_state_iters", 1)
    
    state_step = 0

    alignment_history = {i: [] for i in range(len(model.layers_up))}
    for epoch in range(run_config["nm_epochs"]):
        model.eval()
        
        

        with torch.no_grad():
             for layer_idx, (up_block, down_block) in enumerate(
                zip(model.layers_up, reversed(model.layers_down))
            ):
                up_layer = get_weight_layer(up_block)
                down_layer = get_weight_layer(down_block)

                W = up_layer.weight
                B = down_layer.weight

                # Linear: Feedback weight를 transpose
                if isinstance(up_layer, nn.Linear):
                    B = B.T

                # Conv2d: ConvTranspose2d weight는 이미 동일한 shape
                assert W.shape == B.shape, (W.shape, B.shape)

                # 각 output neuron/filter를 하나의 벡터로 변환
                W = W.flatten(start_dim=1)
                B = B.flatten(start_dim=1)

                angles_tensor = get_per_neuron_angles(W, B)
                alignment_history[layer_idx].append(angles_tensor)
                
        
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
            weight_optimizer.zero_grad()
            
            train_step = epoch * len(train_dataloader) + batch_idx
            batch_meta = {"epoch": epoch + 1, "batch_idx": batch_idx,
                          "train_step": train_step, "batch_size": x.size(0)}
            def record_state_grads(record):
                t = record["iteration"]
                meta = {**batch_meta, "iteration": t, "state_step": state_step + t,
                        "alpha_up": model.alpha_up, "alpha_down": model.alpha_down,
                        "method": model.method, "projection_method": model.projection_method,
                        "lambda_state": model.lambda_state}
                summary = {**meta, "mean_square": record["mean_square"]}
                history_state_grads.append(summary)
            model.state_gradient_sink = record_state_grads    
                
            model.forward(x,y)
            history_state_direction.append(inspect_state_gradient_conflict(model, x, y))
          
            E_total,E_up, E_down = model.E_local(x,y,model.states)
            
            # wandb.log({
            #     "weight/E_up": E_up.item(),
            #     "weight/E_down": E_down.item(),
            #     "weight/E_total": E_total.item()
            # })
                        
            loss = E_total / len(train_dataloader)
            
            state_trace = model.last_state_energy_trace
            weight_energy = torch.stack((
                E_up.detach(), E_down.detach(), E_total.detach()
            )).cpu()
            train_step = epoch * len(train_dataloader) + batch_idx
            batch_meta = {"epoch": epoch + 1, "batch_idx": batch_idx,
                          "train_step": train_step, "batch_size": x.size(0)}
            for t, row in enumerate(state_trace):
                values = energy_values(row)
                history_state_energy.append({
                    **batch_meta, "state_step": state_step,
                    "iteration": t, **values,
                })
                if log_state_iters:
                        metrics = {"state_step": state_step,
                                "state/train_step": train_step, "state/iteration": t}
                        metrics.update({f"state/{key}": value for key, value in values.items()})
                        wandb.log(metrics)
                state_step += 1
            weight_record = {
                **batch_meta, **energy_values(weight_energy),
                "loss": loss.detach().item(),
            }
            history_weight_energy.append(weight_record)
            loss.backward()
            
            pbar.set_postfix({"Loss": loss.item(), "Batch": batch_idx})
            
            alignment_stats = {

                "state_pcgrad_conflict_fraction": model.last_state_pcgrad_conflict_fraction,
                "state_pcgrad_projected_pairs": model.last_state_pcgrad_projected_pairs,
                **{f"state_pcgrad_layer_{i+1}_fraction": fraction
                   for i, fraction in enumerate(model.last_state_pcgrad_layer_fraction)},
                "state_pcgrad_strength": model.lambda_state if model.method == "state" else 0.0,
                "weight_loss_total": loss.detach().item(),
            }
            history_align_losses.append(alignment_stats)
            
            
            weight_grad_dict = {}
            weight_dict = {}
            
            for name, param in model.named_parameters():

                weight_dict[name] = (param.data.clone().detach()**2).mean(). item()
                if param.grad is not None:
                    g = param.grad.detach()
                    weight_grad_dict[name] = (g**2).mean().item()         
                
                # 마스터 리스트에 이번 에폭의 결과 저장
            history_weight_grads.append(weight_grad_dict)
            history_weights.append(weight_dict)

            weight_optimizer.step() 
            
            wandb.log({
                "train_step": train_step,
                **energy_metrics("weight", weight_energy),
                "weight/loss": weight_record["loss"],
                **alignment_stats,
            })
        diagnose_bpc(model, x, y)
        inspect_ff_features(model, x)    
        val_acc, val_top5_acc, val_reconstruction_loss,mse = val_model(model, run_config, test_dataloader, device)
        print(f"Iters: {epoch+1}/{run_config['nm_epochs']}, Loss: {loss.item()}, Validation Accuracy: {val_acc:.4f}, Top-5 Accuracy: {val_top5_acc:.4f}, Reconstruction Loss: {val_reconstruction_loss:.4f}/MSE: {mse:.4f}")
        wandb.log({"Iters": epoch+1, "loss": loss.item(), "val_acc": val_acc, "val_top5_acc": val_top5_acc, "val_recon_loss": val_reconstruction_loss})       
    
    experiment = (f"stateonly_pcgrad_{model.method}_proj{model.projection_method}_as{model.alpha_down:g}"
                  f"_ls{model.lambda_state:g}"
                  f"_eps{model.align_eps:g}_iters{model.iters}")
    save_dir = f"result/BPC//{experiment}/{run_config['model']}/{run_config['seed']}/{run_config['activation']}/{run_config['weight_init']}/"
    os.makedirs(save_dir, exist_ok=True)

    # 🌟 [핵심] 딕셔너리 데이터를 통째로 .pt 파일 하나에 저장합니다.
    # save_data(run_config, "up_PE", model.up_error_history, save_dir=save_dir)
    # save_data(run_config, "down_PE", model.down_error_history, save_dir=save_dir)
    save_data(run_config, "mean_up_PE", model.mean_up_error_history, save_dir=save_dir)
    save_data(run_config, "mean_down_PE", model.mean_down_error_history, save_dir=save_dir)
    save_data(run_config, "state", model.state_history, save_dir=save_dir)
    save_data(run_config, "weight_grads", history_weight_grads, save_dir=save_dir)
    save_data(run_config, "alignment_angles", alignment_history, save_dir=save_dir)
    save_data(run_config, "weights", history_weights, save_dir=save_dir)
    save_data(run_config, "state_direction", history_state_direction, save_dir=save_dir)
    save_data(run_config, "alignment_losses", history_align_losses, save_dir=save_dir)
    save_data(run_config, "state_grads", history_state_grads, save_dir=save_dir)
    save_data(run_config, "weight_energy", history_weight_energy, save_dir=save_dir)
    save_data(run_config, "state_energy", history_state_energy, save_dir=save_dir)





if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="PC Image Classification")
    parser.add_argument("--model", type=str, default="MLP5", help="Model type (MLP5, MLP3)")
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    parser.add_argument("--dataset", type=str, default="CIFAR10", help="Dataset (MNIST, CIFAR10, CIFAR100)")
    parser.add_argument("--iters", type=int, default=5, help="Depth of the model")
    parser.add_argument("--load_path", type=str, default=None, help="Path to load pretrained model")
    parser.add_argument("--pretrained", type=bool, default=False, help="Whether to load a pretrained model (True, False)")
    #parser.add_argument("--version", type=str, default="v1", help="Version of the experiment")
    parser.add_argument("--alpha_down", type=float, default=1.0, help="Alpha down value for BPC")
    parser.add_argument("--activation", type=str, default="relu", help="Activation function (relu, gelu, etc.)")
    parser.add_argument("--weight_init", type=str, default="kaiming", help="Weight initialization method (kaiming, orthogonal, default.)")
    parser.add_argument("--projection_method", type=str, default="pcgrad", help="Projection method for gradient conflict resolution (pcgrad, none)")
    
    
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
    elif "8" in args.model:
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
        "nm_batches": 185, # for lr scheduler
        "iters": args.iters,
       # "iters": 30,
        "s_lr": s_lr,
        "w_lr":  w_lr,
        "w_decay": 0.00001,
        "backbone":"BPC_gradient",
        "method":"state", #state, weight, both
        "output_loss": "se",
        "model": args.model,
        "activation": args.activation,
        "output_scale": 1.0,
        "dataset": args.dataset,
        "load_path": None,
        "save_path": None,
        "alpha_up": 1.0,
        "alpha_down": args.alpha_down,
        "pretrained":False, #false = train from scratch, true = load pretrained model(noise), noise
        "weight_init": args.weight_init, # weight initialization method
        "projection_method":args.projection_method, #up, down, both
        "lambda_state": 1.0, # weight for state projection loss
        "align_eps": 1e-6, # epsilon for alignment loss
        
    }
    run_name = f"{config['backbone']}_{args.model}_{args.dataset}_seed{args.seed}_{config['activation']}_{config['weight_init']}"
    wandb.init(project="baseline", config=config,name=run_name)
   
    train_model(config)
    