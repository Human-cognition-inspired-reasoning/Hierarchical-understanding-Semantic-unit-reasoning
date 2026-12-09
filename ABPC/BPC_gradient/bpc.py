
from copy import error

import torch
import torch.nn as nn
import torch.nn.functional as F
from architecture_bpc import get_architecture


class BPC(nn.Module):
    def __init__(
        self, 
        dataset: str, 
        model_name: str, 
        alpha_up: float = 1.0,
        alpha_down: float = 1.0,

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
        
        weight_init : str = "kaiming",
        method : str = "state",
        lambda_state : float = 0.0,
       # lambda_w : float = 0.0,
        align_eps: float = 1e-6,
        projection_method : str = "both"
        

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
        
        self.method= method
        self.lambda_state = lambda_state
        #self.lambda_w = lambda_w
        self.projection_method = projection_method
        self.align_eps = align_eps
        # self.last_state_align_loss= 0.0
        # self.last_state_align_valid_pairs= 0.0
        self.last_state_pcgrad_conflict_fraction = 0.0
        self.last_state_pcgrad_projected_pairs = 0.0
        self.last_state_pcgrad_layer_fraction = []
        self.state_gradient_sink = None
        # self.up_error_history = []
        # self.down_error_history = []
        self.mean_up_error_history = []
        self.mean_down_error_history = []
        
        self.state_history = []
        self.last_state_energy_trace = torch.empty((0, 3), device="cpu")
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
        
        if y is not None:
            all_states = [x] + states + [y]
            with torch.no_grad():
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_up):
                    pred = layer(s1)
                    
                    loss_mean = (0.5 * ((pred - s2) ** 2).mean()).item()
                    layer_mean_errors_up.append(loss_mean)
                    
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_down[::-1]):
                    pred = layer(s2)
                    
                    
                    loss_mean = (0.5 * ((pred - s1) ** 2).mean()).item()
                    layer_mean_errors_down.append(loss_mean)
        else : 
            all_states = [x] + states
            with torch.no_grad():
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_up[:-1]):
                    pred = layer(s1)
                    
                    
                    loss_mean = (0.5 * ((pred - s2) ** 2).mean()).item()
                    layer_mean_errors_up.append(loss_mean)
                    
                latent = self.layers_up[-1](all_states[-1])
                all_states = all_states + [latent]
                
                for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers_down[::-1]):
                    pred = layer(s2)
                    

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
    
    def record_state_value(self, states):
        layer_state_values = []
        with torch.no_grad():
            for s in states:
                state_energy = s.clone().detach().square().mean().item()
                layer_state_values.append(state_energy)
                
        self.state_history.append(layer_state_values)
            
            
    def E_local(self, x, y, states):
        
        def half_se_loss(pred, target):
            return (0.5 * ((pred - target) ** 2).sum())
        if y is None:
            losses = [half_se_loss] * len(states)
            states = [x] + states
            
            E_up = sum(loss(layer(s1), s2) for s1, s2, layer, loss in zip(states[:-1], states[1:], self.layers_up[:-1], losses))
            latent = self.layers_up[-1](states[-1])
            E_down = sum(half_se_loss(s1, layer(s2)) for s1, s2, layer in zip(states[:-1], states[1:], self.layers_down[::-1]))
            
            
        else:
            
            

            losses = [half_se_loss]*len(states)+[self.class_loss]
            states = [x]+states+[y] 
            
            # E_down=0
            # for i, (s1, s2, layer) in enumerate(zip(
            #     states[:-1],
            #     states[1:],
            #     self.layers_down[::-1]
            # )):
            #     pred = layer(s2)

            #     print(
            #         f"Layer {i}: "
            #         f"target={tuple(s1.shape)}, "
            #         f"pred={tuple(pred.shape)}"
            #     )

            #     if pred.shape != s1.shape:
            #         print("Problematic layer:", layer)
            #         raise RuntimeError(f"Shape mismatch at layer {i}")

            #     E_down += half_se_loss(s1, pred)

            
            E_up = sum(loss(layer(s1), s2) for s1, s2, layer, loss in zip(states[:-1], states[1:], self.layers_up, losses))
            E_down = sum(half_se_loss(s1, layer(s2)) for s1, s2, layer in zip(states[:-1], states[1:], self.layers_down[::-1]))
        
        E_total = self.alpha_up* E_up + self.alpha_down * E_down
        return E_total,E_up, E_down
    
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
    
    # def _cosine_pair_loss(self, a, b):
    #     if a.shape != b.shape:
    #         raise ValueError(f"Alignment shape mismatch: {a.shape}, {b.shape}")
    #     a = a.reshape(-1)
    #     b = b.reshape(-1)
    #     # F.cosine_similarity keeps the graph for differentiation.
    #     cosine = F.cosine_similarity(a, b, dim=0, eps=self.align_eps)
    #     return 1.0 - cosine, cosine.new_ones(())

    # def state_alignment_loss(self, E_up,E_down, states):
    #     g_up = torch.autograd.grad(
    #         E_up, states, create_graph=True, retain_graph=True
    #     )
    #     g_down = torch.autograd.grad(
    #         E_down, states, create_graph=True, retain_graph=True
    #     )
    #     # Positive alpha scaling does not change cosine. Use raw gradients
    #     # here so the zero-norm threshold is independent of alpha_down.
    #     pairs = [self._cosine_pair_loss(gu, gd, skip_small=True)
    #              for gu, gd in zip(g_up, g_down)]
    #     losses, valid = zip(*pairs)
    #     count = torch.stack(valid).sum()
    #     loss = torch.stack(losses).sum() / count.clamp_min(1.0)
    #     return loss, count
    @torch.no_grad()
    def project_gradients(self, gu, gd, mode=None):
        """Project each selected gradient against the ORIGINAL other gradient.

        A single dot product per state tensor (including the batch dimension).
        Positive alpha scaling commutes with this projection; the epsilon
        threshold is defined on raw gradients, not alpha-weighted gradients.
        """
        mode = self.projection_method if mode is None else mode
        if mode not in ("up", "down", "both"):
            raise ValueError(f"Unknown projection mode: {mode}")

        dot = (gu * gd).sum()
        up_norm_sq = gu.square().sum()
        down_norm_sq = gd.square().sum()
        threshold = self.align_eps ** 2
        conflict = ((dot < 0) & (up_norm_sq > threshold)
                    & (down_norm_sq > threshold))

        # Always use gu and gd, never a gradient already projected above.
        gu_projected, gd_projected = gu, gd
        if mode in ("up", "both"):
            coeff_up = torch.where(
                conflict, dot / down_norm_sq.clamp_min(threshold),
                torch.zeros_like(dot),
            )
            gu_projected = gu - self.lambda_state * coeff_up * gd
        if mode in ("down", "both"):
            coeff_down = torch.where(
                conflict, dot / up_norm_sq.clamp_min(threshold),
                torch.zeros_like(dot),
            )
            gd_projected = gd - self.lambda_state * coeff_down * gu

        return gu_projected, gd_projected, conflict
    
    
    def state_pcgrad(self, E_up, E_down, states, apply_projection=True,iteration=None):
        """Compute each energy gradient once, then assign the combined grad."""
        g_up = torch.autograd.grad(
            E_up, states, create_graph=False, retain_graph=True
        )
        g_down = torch.autograd.grad(
            E_down, states, create_graph=False, retain_graph=False
        )
        
        keys = ("total", "up", "down", "after_total", "after_up", "after_down")
        sink = self.state_gradient_sink
        
        mean_square_rows = []
        conflicts = []
        with torch.no_grad():
            for state, gu, gd in zip(states, g_up, g_down):
                if apply_projection:
                    gu_projected, gd_projected, conflict = self.project_gradients(gu, gd)
                else:
                    gu_projected, gd_projected = gu, gd
                    conflict = torch.zeros((), dtype=torch.bool, device=gu.device)
               
                after_up = self.alpha_up * gu_projected
                after_down = self.alpha_down * gd_projected
                state.grad = after_up + after_down
                conflicts.append(conflict.to(dtype=gu.dtype))
                if apply_projection:
                                up = self.alpha_up * gu
                                down = self.alpha_down * gd
                                total = up + down
                else:
                    up, down, total = after_up, after_down, state.grad
                tensors = (total, up, down, state.grad, after_up, after_down)
                
                mean_square_rows.append(torch.stack([
                        v.square().mean() for v in tensors
                    ]))
                    # Drop logging-only tensor references before the next layer.
                del tensors, total, up, down
        rows = torch.stack(mean_square_rows).cpu().tolist()
        mean_squares = {key: [row[j] for row in rows]
                        for j, key in enumerate(keys)}
        sink({"iteration": iteration, "mean_square": mean_squares})
        return torch.stack(conflicts).detach()
    
    def minimize_state_energy(self, x: torch.Tensor, y: torch.Tensor,iters: int, s_lr: float = 0.01):
        projected_history = []
        state_energy_trace = []
        
        self.last_state_pcgrad_conflict_fraction = 0.0
        self.last_state_pcgrad_projected_pairs = 0.0
        self.last_state_pcgrad_layer_fraction = []
        
        for p in self.layers_up.parameters():
            p.requires_grad_(False)
        for p in self.layers_down.parameters():
            p.requires_grad_(False)
            
        
        states = self.ff_init(x)

        state_optim = torch.optim.SGD(states, lr=s_lr)
        for iteration in range(iters):
            state_optim.zero_grad()
            E, E_up, E_down = self.E_local(x, y, states)
            
            state_energy_trace.append(torch.stack((
                        E_up.detach(), E_down.detach(), E.detach()
                    )).detach())
            
            # if iters > 10:
            #     print(f"State Energy: {E.item():.4f}, E_up: {E_up.item():.4f}, E_down: {E_down.item():.4f}")
            apply_projection = (self.method == "state" and self.lambda_state > 0
                                        and self.alpha_up > 0 and self.alpha_down > 0)
            record_grad = (self.state_gradient_sink is not None)
            if apply_projection or record_grad:
                projected_pairs = self.state_pcgrad(
                    E_up, E_down, states,
                    apply_projection=apply_projection,iteration=iteration
                )
                if apply_projection:
                    # projected_history.append(projected_pairs.detach().cpu())
                    projected_history.append(projected_pairs)  # already CPU
            else:
                E.backward()

            state_optim.step()
        # with torch.no_grad():
        #     print("===== STATE / PREDICTION CHECK =====")

        #     for i, s in enumerate(states):
        #         prev = x if i == 0 else states[i - 1]
        #         pred = self.layers_up[i](prev)

        #         print(
        #             f"Layer {i}: "
        #             f"state_negative={(s < 0).float().mean().item():.4f}, "
        #             f"pred_zero={(pred == 0).float().mean().item():.4f}, "
        #             f"state_std={s.std().item():.6e}, "
        #             f"pred_std={pred.std().item():.6e}"
        #         )    
        
        if projected_history:
            # self.last_state_pcgrad_projected_pairs = torch.stack(projected_history).mean().item()
            # Fraction of inference iterations with projection, per layer.
            layer_fraction = torch.stack(projected_history).mean(dim=0)
            self.last_state_pcgrad_layer_fraction = layer_fraction.tolist()
            self.last_state_pcgrad_projected_pairs = sum(self.last_state_pcgrad_layer_fraction)
            self.last_state_pcgrad_conflict_fraction = (
                self.last_state_pcgrad_projected_pairs / len(states)
            )
        if not projected_history:
            self.last_state_pcgrad_layer_fraction = [0.0] * len(states)
        
        
        for p in self.layers_up.parameters():
            p.requires_grad_(True)
        for p in self.layers_down.parameters():
            p.requires_grad_(True)
        
        detached_states = [s.clone().detach().requires_grad_(False) for s in states]
        
  
        self.record_prediction_error(x, y, detached_states) # 레이어별 예측 오차 (Mean)
        self.record_total_state_energy([x] + detached_states+[y])
            
        return detached_states

    
    def forward(self,x: torch.Tensor, y: torch.Tensor=None): 
            self.states = self.minimize_state_energy(x, y, self.iters, self.s_lr)
            return self.y_pred(x)
        
