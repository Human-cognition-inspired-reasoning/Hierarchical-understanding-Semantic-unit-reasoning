
import torch
import torch.nn as nn
import torch.nn.functional as F

from architecture_pc import get_architecture

class discPC(nn.Module):
    def __init__(
        self, 
        dataset: str, 
        model_name: str, 
        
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
        precision = True,
        init :str = "random"
                 ):
        
        super(discPC, self).__init__()

        self.layers = nn.ModuleList(get_architecture(dataset, model_name,activation))
        print(self.layers)
        
        
        trainable_param= sum(p.numel() for p in self.layers.parameters() if p.requires_grad)
        
        total_params = sum(p.numel() for p in self.layers.parameters())

        print(f"Trainable Parameters: {trainable_param:,}")
        print(f"Total Parameters: {total_params:,}")
        
        self.states = None
        
        self.s_lr = s_lr
        self.s_decay = s_decay
        self.w_lr = w_lr
        self.w_decay = w_decay
        self.iters = iters
        self.nm_batch = nm_batch
        self.nm_epochs = nm_epochs
        self.activation = activation
        self.precision = precision
        self.output_scale = output_scale
        self.init = init
        self.error_history = []
        self.state_history = []
        self.tau_momentum = 0.99
        
        if output_loss == "se":
            mse = torch.nn.MSELoss(reduction="sum")
            self.output_loss = lambda y_pred, y: 0.5 * mse(y_pred, y) #이거 그냥 square error임
        elif output_loss == "ce":
            self.output_loss = torch.nn.CrossEntropyLoss(reduction="sum")
        
        if self.precision:
            self.spiking_precision = self.make_spiking_precision(len(self.layers), self.iters, value=0.001)    

        
    def random_state_init(self, s):
        return [torch.zeros_like(s := layer(s).detach()).requires_grad_(True) for layer in self.layers[:-1]]
    
    def ff_init(self, s):
        return [(s := layer(s).detach()).requires_grad_(True) for layer in self.layers[:-1]]
    
    def class_loss(self, y_pred: torch.Tensor, y: torch.Tensor):
        return self.output_loss(y_pred, y)*self.output_scale
    
    def E(self, x, y, states):
        def half_se_loss(state):
            return 0.5 * abs(state).sum()
        
        E_total = [half_se_loss(s) for s in states] + [self.class_loss(self.layers[-1](states[-1]), y)]
        return E_total
    
    def record_prediction_error(self, x, y, states):
        all_states = [x] + states + [y]
        layer_mean_errors = []
        with torch.no_grad():
            for s1, s2, layer in zip(all_states[:-1], all_states[1:], self.layers):
                pred = layer(s1) 
                if layer == self.layers[-1]:
                    loss_mean = self.class_loss(pred, s2).item()
                else:
                    loss_mean = (0.5 * (pred - s2).pow(2).mean()).item()
                
                layer_mean_errors.append(loss_mean)
        self.error_history.append(layer_mean_errors)
        
    def record_state_energy(self, states):
        layer_state_energies = []
        with torch.no_grad():
            for s in states:
                state_energy = s.pow(2).mean().item()
                layer_state_energies.append(state_energy)
                
        # 클래스 내부 히스토리 리스트에 누적 저장
        self.state_history.append(layer_state_energies)
        
    
    def make_spiking_precision(self, N, T, value=0.001):
        weights_dict = {}

        for i in range(N):
            weights_dict[f'layer_{i}'] = [value] * T

            idx = N - i - 1

            if idx < T:
                weights_dict[f'layer_{i}'][idx] = 1.0

        return weights_dict

    def E_local(self, x, y, states):
        def half_se_loss(pred, target):
            return 0.5*(pred-target).pow(2).sum()
        
        losses = [half_se_loss]*len(states)+[self.class_loss]
        states = [x]+states+[y]
        E_total = 0.0
        
        for i, (s1, s2, layer, loss) in enumerate(zip(states[:-1], states[1:], self.layers, losses)):
            pred = layer(s1)
            E_total += loss(pred, s2)
        return E_total
            
    def E_local_LR(self, x, y, states,j):
        def half_se_loss(pred, target):
            return 0.5*(pred-target).pow(2).sum()
        
        losses = [half_se_loss]*len(states)+[self.class_loss]
        states = [x]+states+[y]
        E_total = 0.0
        
        for i, (s1, s2, layer, loss) in enumerate(zip(states[:-1], states[1:], self.layers, losses)):
            pred = layer(s1)
            if self.precision:
                weight = self.spiking_precision[f'layer_{i}']
                E_layer = weight[j] * loss(pred, s2)
                E_total += E_layer
            else:
                E_total += loss(pred, s2)
        return E_total
    
    def y_pred(self, x):
        s = x
        for layer in self.layers:
            s = layer(s)
        return s    

    def minimize_state_energy(self, x: torch.Tensor, y: torch.Tensor,iters: int, s_lr: float = 0.01,var_alpha: float = 0.1):
        for p in self.layers.parameters():
            p.requires_grad_(False)
            
        if self.init == "random":
            states = self.random_state_init(x)
        elif self.init == "ff":
            states = self.ff_init(x)

        #print(self.spiking_precision)
        
        state_optim = torch.optim.SGD(states, lr=s_lr)
        for j in range(iters):
            state_optim.zero_grad()
            E = self.E_local_LR(x, y, states, j)
            E.backward()
            state_optim.step()


        for p in self.layers.parameters():
            p.requires_grad_(True)
        

        
        detached_states = [s.clone().detach().requires_grad_(False) for s in states]
        
        self.record_prediction_error(x, y, detached_states) # 레이어별 예측 오차 (Mean)
        self.record_state_energy(detached_states)
        
        return detached_states

    
    def forward(self,x: torch.Tensor, y: torch.Tensor=None, var_alpha: float = 0.1):
        if y is None :
            return self.y_pred(x)
        else : 
            self.states = self.minimize_state_energy(x, y, self.iters, self.s_lr, var_alpha=var_alpha)
            return self.y_pred(x)
