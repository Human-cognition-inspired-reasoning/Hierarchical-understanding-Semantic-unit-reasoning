
from copy import error

import torch
import torch.nn as nn
import torch.nn.functional as F
from architecture_bpc import get_architecture

def get_weight_layer(block):
    return next(
        m for m in block.modules()
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d))
    )


class BPC(nn.Module):
    def __init__(
        self, 
        dataset: str, 
        model_name: str, 
        alpha_up: float = 1.0,
        alpha_down: float = 1.0,
        alpha_align: float = 1.0,

        s_lr: float = 0.01,
        s_decay: float = 0.0,
        w_lr : float = 0.01, 
        w_decay: float = 0.0,
        output_loss : str = "mse",
        nm_batch : int = 128,
        nm_epochs : int = 5,
        iters : int = 10,
        activation : str = "gelu",
        output_scale : float = 1.0,
        recon_scale : float = 1.0,
        iters_eval : int = 30,
        
        weight_init : str = "kaiming"

                 ):
        
        super(BPC, self).__init__()
        layers_up, layers_down = get_architecture(dataset, model_name,activation,weight_init)
        
        
        self.layers_up= nn.ModuleList(layers_up)
        self.layers_down = nn.ModuleList(layers_down)
        
        trainable_param_up = sum(p.numel() for p in self.layers_up.parameters() if p.requires_grad)
        trainable_param_down = sum(p.numel() for p in self.layers_down.parameters() if p.requires_grad)
        
        total_params_up = sum(p.numel() for p in self.layers_up.parameters())
        total_params_down = sum(p.numel() for p in self.layers_down.parameters())

        print(f"Trainable Parameters: {trainable_param_up+trainable_param_down:,}")
        print(f"Total Parameters: {total_params_up+total_params_down:,}")
        
        print(self.layers_up)
        print(self.layers_down)
        
        self.states = None
        
        self.s_lr = s_lr
        self.s_decay = s_decay
        self.w_lr = w_lr
        self.w_decay = w_decay
        self.iters = iters
        self.nm_batch = nm_batch
        self.nm_epochs = nm_epochs
        self.activation = activation
        self.iters_eval = iters_eval

        self.output_scale = output_scale

        self.alpha_up = alpha_up
        self.alpha_down = alpha_down
        self.alpha_align = alpha_align

        self.up_error_history = []
        self.down_error_history = []
        self.mean_up_error_history = []
        self.mean_down_error_history = []
        
        self.state_history = []
        self.state_update_history = []
        self.recon_scale = recon_scale
        
        if output_loss == "se":
            mse = torch.nn.MSELoss(reduction="sum")
            self.output_loss = lambda y_pred, y: 0.5 * mse(y_pred, y) #이거 그냥 square error임
        elif output_loss == "ce":
            self.output_loss = torch.nn.CrossEntropyLoss(reduction="sum")
            
        
    def random_state_init(self, s):
        return [torch.zeros_like(s := layer(s).detach()).requires_grad_(True) for layer in self.layers_up[:-1]]
    
    def ff_init(self, s):
        return [(s := layer(s).detach()).requires_grad_(True) for layer in self.layers_up[:-1]]
    
    def class_loss(self, y_pred: torch.Tensor, y: torch.Tensor):
        return self.output_loss(y_pred, y)*self.output_scale
    
    def E(self, x, y, states):
        def half_se_loss(state):
            return 0.5 * abs(state).sum()
        
        E_total = [half_se_loss(s) for s in states] + [self.class_loss(self.layers[-1](states[-1]), y)]
        return E_total
    
    def record_prediction_error(self, x, y, states):

        layer_mean_errors_up = []
        layer_mean_errors_down = []
        layer_errors_up = []
        layer_errors_down = []
        
        if y is not None:
            all_states = [x] + states + [y]
            with torch.no_grad():
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_up):
                    pred = layer(s1)
                    
                    # loss_total = 0.5 * ((pred - s2) ** 2)
                    # layer_errors_up.append(loss_total)
                    
                    
                    loss_mean = (0.5 * ((pred - s2) ** 2).mean()).item()
                    layer_mean_errors_up.append(loss_mean)
                    
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_down[::-1]):
                    pred = layer(s2)
                    
                    # loss_total = 0.5 * ((pred - s1) ** 2)
                    # layer_errors_down.append(loss_total)
                    
                    loss_mean = (0.5 * ((pred - s1) ** 2).mean()).item()
                    layer_mean_errors_down.append(loss_mean)
        else : 
            all_states = [x] + states
            with torch.no_grad():
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_up[:-1]):
                    pred = layer(s1)
                    
                    # loss_total = 0.5 * ((pred - s2) ** 2)
                    # layer_errors_up.append(loss_total)
                    
                    loss_mean = (0.5 * ((pred - s2) ** 2).mean()).item()
                    layer_mean_errors_up.append(loss_mean)
                    
                latent = self.layers_up[-1](all_states[-1])
                all_states = all_states + [latent]
                
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_down[::-1]):
                    pred = layer(s2)
                    
                    # loss_total = 0.5 * ((pred - s1) ** 2)
                    # layer_errors_down.append(loss_total)
                    
                    loss_mean = (0.5 * ((pred - s1) ** 2).sum()).item()
                    layer_mean_errors_down.append(loss_mean)
        

        self.mean_up_error_history.append(layer_mean_errors_up)
        self.mean_down_error_history.append(layer_mean_errors_down)    

        
    def record_total_state_energy(self, states):
        layer_state_energies = []
        with torch.no_grad():
            for s in states:
                state_energy = s.pow(2).mean().item()
                layer_state_energies.append(state_energy)
                
        self.state_history.append(layer_state_energies)
    
    def record_state_energy(self, states):
        layer_state_energies = []
        with torch.no_grad():
            for s in states:
                state_energy = s.clone().detach()
                layer_state_energies.append(state_energy)
                
        self.state_history.append(layer_state_energies)
    def E_local(self, x, y, states):
        E_total, E_up, E_down, E_align, E_up_layers, E_down_layers, E_total_layers = self.E_local_align_infer(x, y, states)
        return E_total, E_up, E_down,E_align        
            
    # def E_local(self, x, y, states):
        
    #     def half_se_loss(pred, target):
    #         return (0.5 * ((pred - target) ** 2).sum())
    #     if y is None:
    #         losses = [half_se_loss] * len(states)
    #         states = [x] + states
            
    #         E_up = sum(loss(layer(s1), s2) for s1, s2, layer, loss in zip(states[:-1], states[1:], self.layers_up[:-1], losses))
    #         latent = self.layers_up[-1](states[-1])
    #         E_down = sum(half_se_loss(s1, layer(s2)) for s1, s2, layer in zip(states[:-1], states[1:], self.layers_down[::-1]))
            
            
    #     else:
            
            

    #         losses = [half_se_loss]*len(states)+[self.class_loss]
    #         states = [x]+states+[y] 
            
    #         E_up = sum(loss(layer(s1), s2) for s1, s2, layer, loss in zip(states[:-1], states[1:], self.layers_up, losses))
    #         E_down = sum(half_se_loss(s1, layer(s2)) for s1, s2, layer in zip(states[:-1], states[1:], self.layers_down[::-1]))
        
    #     E_total = self.alpha_up* E_up + self.alpha_down * E_down
    #     return E_total,E_up, E_down
    
    def E_local_align_infer(self, x, y, states):
        
        def half_se_loss(pred, target):
            return 0.5*(pred-target).pow(2).sum()

        
        if y is not None:
            states = [x]+states+[y]
            losses = [half_se_loss]*len(states)
            E_up_layers = [
                loss(layer(s1), s2)
                for s1, s2, layer, loss in zip(
                    states[:-1],
                    states[1:],
                    self.layers_up,
                    losses
                )
            ]

    # Layer-wise downward energy
            E_down_layers = [
                half_se_loss(s1, layer(s2))
                for s1, s2, layer in zip(
                    states[:-1],
                    states[1:],
                    self.layers_down[::-1]
                )
            ]

    # Global energy
            E_up = sum(E_up_layers)
            E_down = sum(E_down_layers)

            
        else : 
            states = [x]+states
            losses = [half_se_loss]*len(states)
            E_up = sum(loss(layer(s1), s2) for s1, s2, layer, loss in zip(states[:-1], states[1:], self.layers_up, losses))
            latent = self.layers_up[-1](states[-1])
            states = states + [latent]
            E_down = sum(half_se_loss(s1, layer(s2)) for s1, s2, layer in zip(states[:-1], states[1:], self.layers_down[::-1]))
        
        E_align = 0.0
        for layer_idx in range(len(self.layers_up)):
            up_block = self.layers_up[layer_idx]

            down_block = self.layers_down[len(self.layers_down) - 1 - layer_idx]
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
    
            W_norm = F.normalize(W, p=2, dim=1)
            B_norm = F.normalize(B, p=2, dim=1)
            cosine = (W_norm * B_norm).sum(dim=1)
            
            E_align += (1.0 - cosine).sum()
        E_total_layers = [
                self.alpha_up * eu + self.alpha_down * ed
                for eu, ed in zip(E_up_layers, E_down_layers)
            ]
                
        E_total = self.alpha_up* E_up + self.alpha_down * E_down + self.alpha_align * E_align
        return E_total,E_up, E_down, E_align, E_up_layers, E_down_layers, E_total_layers
    
    
    def y_pred_infer(self, x):
        self.states = self.minimize_state_energy(x, None, self.iters_eval, self.s_lr)
        
        return self.layers_up[-1](self.states[-1])

    
    def y_pred(self, x):
        s = x
        for layer in self.layers_up:
            s = layer(s)
        return s   
     
    def y_pred_down(self, y):
        s = y
        for layer in self.layers_down:
            s = layer(s)
        return s
    
    def minimize_state_energy(self, x: torch.Tensor, y: torch.Tensor,iters: int, s_lr: float = 0.01):
        for p in self.layers_up.parameters():
            p.requires_grad_(False)
        for p in self.layers_down.parameters():
            p.requires_grad_(False)
            
        
        states = self.ff_init(x)

        state_optim = torch.optim.SGD(states, lr=s_lr)
        for _ in range(iters):
            state_optim.zero_grad()
            E, E_up, E_down, E_align, E_up_layers, E_down_layers, E_total_layers = self.E_local_align_infer(x, y, states)
            g_up = torch.autograd.grad(
                E_up,
                states,
                retain_graph=True
            )

            # Downward state gradient
            g_down = torch.autograd.grad(
                E_down,
                states,
                retain_graph=True
            )
            
            E.backward()
            
            with torch.no_grad():
                cosine_similarities = []
                
                for i, (gu, gd) in enumerate(zip(g_up, g_down)):
                    a = gu.flatten()
                    b = gd.flatten()

                    cosine = F.cosine_similarity(
                        a, b, dim=0, eps=1e-12
                    ).item()
                    cosine_similarities.append(cosine)

                
                g_total = [s.grad for s in states]
                all_states = [x] + states
                if y is not None:
                    all_states.append(y)

                # Layer-wise mean upward energy
                mean_E_up_layers = [
                    e.item() / s.numel()
                    for e, s in zip(
                        E_up_layers,
                        all_states[1:]
                    )
                ]

                # Layer-wise mean downward energy
                mean_E_down_layers = [
                    e.item() / s.numel()
                    for e, s in zip(
                        E_down_layers,
                        all_states[:-1]
                    )
                ]

                # Layer-wise weighted mean energy
                mean_E_total_layers = [
                    self.alpha_up * eu + self.alpha_down * ed
                    for eu, ed in zip(
                        mean_E_up_layers,
                        mean_E_down_layers
                    )
                ]

                history = self.state_update_history

                # Global energy
                history["E_up"].append(E_up.item())
                history["E_down"].append(E_down.item())
                history["E_total"].append(E.item())

                # Layer-wise mean energy
                history["E_up_layers"].append(mean_E_up_layers)
                history["E_down_layers"].append(mean_E_down_layers)
                history["E_total_layers"].append(mean_E_total_layers)

                # Layer-wise mean square gradient
                history["grad_up"].append([
                    g.square().mean().item()
                    for g in g_up
                ])

                history["grad_down"].append([
                    g.square().mean().item()
                    for g in g_down
                ])

                history["grad_total"].append([
                    g.square().mean().item()
                    for g in g_total
                ])
                history["cosine_similarities"].append(cosine_similarities)

            
            
            state_optim.step()
 
        for p in self.layers_up.parameters():
            p.requires_grad_(True)
        for p in self.layers_down.parameters():
            p.requires_grad_(True)
        
        detached_states = [s.clone().detach().requires_grad_(False) for s in states]
        
  
        # self.record_prediction_error(x, y, detached_states) # 레이어별 예측 오차 (Mean)
        self.record_total_state_energy([x] + detached_states+[y])
            
        return detached_states

    
    def forward(self,x: torch.Tensor, y: torch.Tensor=None): 
            self.states = self.minimize_state_energy(x, y, self.iters, self.s_lr)
            return self.y_pred(x)
        
