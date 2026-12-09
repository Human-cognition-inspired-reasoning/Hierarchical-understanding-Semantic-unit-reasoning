import math

from torch import nn



class MyLinear4(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: str = "leaky_relu",
         **kwargs):
        super().__init__(in_features, out_features, bias=bias, **kwargs)


class MyLinear3(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        activation: str = "leaky_relu",

    ):
        self.activation = activation.lower()

        super().__init__(in_features,out_features,bias=bias)

    def reset_parameters(self):
        act = self.activation

        if act == "relu":
            nn.init.kaiming_uniform_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif act == "leaky_relu":
            nn.init.kaiming_uniform_(
                self.weight,
                a=0.01,
                mode="fan_in",
                nonlinearity="leaky_relu"
            )

        elif act == "gelu":
            # GELU에 대한 ReLU 기반 근사
            nn.init.kaiming_uniform_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif act in ["tanh", "sigmoid", "linear"]:
            gain = nn.init.calculate_gain(act)

            nn.init.xavier_uniform_(
                self.weight,
                gain=gain
            )

        if self.bias is not None:
            nn.init.zeros_(self.bias)
    

class MyLinear2(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: str = "leaky_relu",
    ):
        self.activation = activation
        super().__init__(in_features, out_features, bias)
    
    def reset_parameters(self):
        if self.activation == "relu" or self.activation == "gelu":
            gain = nn.init.calculate_gain("relu")
        elif self.activation == "leaky_relu":
            gain = nn.init.calculate_gain("leaky_relu", param=0.01)
        elif self.activation =="tanh":
            gain = nn.init.calculate_gain("tanh")
        else:
            gain = nn.init.calculate_gain("linear")
        #nn.init.xavier_uniform_(self.weight, gain)
        #gain_leaky = nn.init.calculate_gain('leaky_relu', param=0.01)
        nn.init.orthogonal_(self.weight, gain=gain)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class MyLinear1(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: str = "leaky_relu",

    ):
        self.activation = activation.lower()
        super().__init__(in_features, out_features, bias)

    def reset_parameters(self):
        act = self.activation

        if act == "relu":
            nn.init.kaiming_normal_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )
        elif act == "leaky_relu":
            nn.init.kaiming_normal_(
                self.weight,
                a=0.01,
                mode="fan_in",
                nonlinearity="leaky_relu"
            )
        elif act == "gelu":
            # GELU에 대한 ReLU 기반 근사
            nn.init.kaiming_normal_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif act in ["tanh", "sigmoid", "linear"]:
            gain = nn.init.calculate_gain(act)

            nn.init.xavier_normal_(
                self.weight,
                gain=gain
            )

        if self.bias is not None:
            nn.init.zeros_(self.bias)

class MyConv2d4(nn.Conv2d):
    def __init__(
        self,
        in_channels: int,      # PyTorch 표준 명칭인 in_channels로 변경
        out_channels: int,     # out_channels로 변경
        kernel_size,
        stride = 1,
        padding = 0,
        dilation = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = 'zeros',
        device=None,
        dtype=None,
        activation: str = "leaky_relu"  # 커스텀 인자는 뒤에 배치
    ):
        self.activation = activation.lower()

        super().__init__(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, dilation=dilation, 
            groups=groups, bias=bias, padding_mode=padding_mode, 
            device=device, dtype=dtype)

class MyConv2d3(nn.Conv2d):
    def __init__(
        self,
        in_channels: int,      # PyTorch 표준 명칭인 in_channels로 변경
        out_channels: int,     # out_channels로 변경
        kernel_size,
        stride = 1,
        padding = 0,
        dilation = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = 'zeros',
        device=None,
        dtype=None,
        activation: str = "leaky_relu"  # 커스텀 인자는 뒤에 배치
    ):
        self.activation = activation.lower()

        super().__init__(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, dilation=dilation, 
            groups=groups, bias=bias, padding_mode=padding_mode, 
            device=device, dtype=dtype
        )

    def reset_parameters(self):
        act = self.activation

        if act == "relu":
            nn.init.kaiming_uniform_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif act == "leaky_relu":
            nn.init.kaiming_uniform_(
                self.weight,
                a=0.01,
                mode="fan_in",
                nonlinearity="leaky_relu"
            )

        elif act == "gelu":
            # GELU에 대한 ReLU 기반 근사
            nn.init.kaiming_uniform_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif act in ["tanh", "sigmoid", "linear"]:
            gain = nn.init.calculate_gain(act)

            nn.init.xavier_uniform_(
                self.weight,
                gain=gain
            )

        if self.bias is not None:
            nn.init.zeros_(self.bias)

class MyConv2d2(nn.Conv2d):
    def __init__(
        self,
        in_channels: int,      # PyTorch 표준 명칭인 in_channels로 변경
        out_channels: int,     # out_channels로 변경
        kernel_size,
        stride = 1,
        padding = 0,
        dilation = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = 'zeros',
        device=None,
        dtype=None,
        activation: str = "leaky_relu"  # 커스텀 인자는 뒤에 배치
    ):
        self.activation = activation
        super().__init__(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, dilation=dilation, 
            groups=groups, bias=bias, padding_mode=padding_mode, 
            device=device, dtype=dtype
        )
    
    def reset_parameters(self):
        if self.activation == "relu" or self.activation == "gelu":
            gain = nn.init.calculate_gain("relu")
        elif self.activation == "leaky_relu":
            gain = nn.init.calculate_gain("leaky_relu", param=0.01)
        elif self.activation =="tanh":
            gain = nn.init.calculate_gain("tanh")
        else:
            gain = nn.init.calculate_gain("linear")

        nn.init.orthogonal_(self.weight, gain)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class MyConv2d1(nn.Conv2d): 
    def __init__(
        self,
        in_channels: int,      # PyTorch 표준 명칭인 in_channels로 변경
        out_channels: int,     # out_channels로 변경
        kernel_size,
        stride = 1,
        padding = 0,
        dilation = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = 'zeros',
        device=None,
        dtype=None,
        activation: str = "leaky_relu"  # 커스텀 인자는 뒤에 배치
    ):
        self.activation = activation.lower()
        super().__init__(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, dilation=dilation, 
            groups=groups, bias=bias, padding_mode=padding_mode, 
            device=device, dtype=dtype
        )

    def reset_parameters(self):
        act = self.activation

        if act == "relu":
            nn.init.kaiming_normal_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )
        elif act == "leaky_relu":
            nn.init.kaiming_normal_(
                self.weight,
                a=0.01,
                mode="fan_in",
                nonlinearity="leaky_relu"
            )
        elif act == "gelu":
            # GELU에 대한 ReLU 기반 근사
            nn.init.kaiming_normal_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif act in ["tanh", "sigmoid", "linear"]:
            gain = nn.init.calculate_gain(act)

            nn.init.xavier_normal_(
                self.weight,
                gain=gain
            )

        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
def get_architecture(dataset: str,model_name: str, name_activation: str = "gelu",weight_init: str = "gaussian") -> list:
    
    print(f"Getting architecture for dataset: {dataset}, model: {model_name}, activation: {name_activation}, weight_init: {weight_init}")
    
    if name_activation == "relu":
        activation = nn.ReLU
    elif name_activation == "gelu":
        activation = nn.GELU
    elif name_activation == "tanh":
        activation = nn.Tanh
    elif name_activation == "leaky_relu":
        activation = nn.LeakyReLU
    elif name_activation == "sigmoid":
        activation = nn.Sigmoid
    elif name_activation == "linear":
        activation = nn.Identity

    if dataset == "CIFAR10":
        num_classes = 10
        img_size = 32
    elif dataset == "CIFAR100":
        num_classes = 100
        img_size = 32
    elif dataset == "MNIST":
        num_classes = 10
        img_size = 28
    
    
    if weight_init == "gaussian":
        MyLinear = MyLinear1
        MyConv2d = MyConv2d1
    
    elif "orthogonal" in weight_init:
        MyLinear = MyLinear2
        MyConv2d = MyConv2d2
        
    elif weight_init =="uniform":
        MyLinear = MyLinear3   
        MyConv2d = MyConv2d3
        
    else:
        MyLinear = MyLinear4
        MyConv2d = MyConv2d4
    
    if dataset == "MNIST":
        
        if model_name == "MLP3":

            
            architecture = [
                nn.Sequential(MyLinear(in_features=28 * 28, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=256, out_features=10, activation=name_activation)),
            ]
        elif model_name == "MLP4":
            architecture = [
                nn.Sequential(MyLinear(28*28, 256)),
                nn.Sequential(activation(), MyLinear(256, 256)),
                nn.Sequential(activation(),MyLinear(256, 256)),
                nn.Sequential(activation(),MyLinear(256, 10)),
            ]
        
        elif model_name == "MLP8":
            architecture = (
                [nn.Sequential(MyLinear(28 * 28, 256, activation=name_activation))]+
                [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(6)]+
                [nn.Sequential(activation(), MyLinear(256, 10, activation=name_activation))    ]    
                )
         
        elif model_name =="MLP16":
            architecture = (
                [nn.Sequential(MyLinear(28 * 28, 256, activation=name_activation))]+
                [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(14)]+
                [nn.Sequential(activation(), MyLinear(256, 10, activation=name_activation))    ]    
                )
        

        if model_name=="VGG5":
            # architecture =  [
            #     nn.Sequential(nn.Conv2d(1, 128, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), activation()),
            #     nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2 , num_classes, bias=True)),
            # ]
             architecture = [
                nn.Sequential(MyConv2d(1, 128, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2),MyConv2d(128, 256, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2),MyConv2d(256, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2),MyConv2d(512, 512, 3, 1, 1)),
                nn.Sequential( activation(), nn.Flatten(), MyLinear(512 * (img_size // 2**3)**2 , num_classes, bias=True)),
            ]
        if model_name=="VGG7":
            # architecture =[
            #     nn.Sequential(nn.Conv2d(1, 128, 3, 1, 1), nn.BatchNorm2d(128), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
            #     nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
            #     nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
            #     nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            # ]
            architecture = [
                nn.Sequential(MyConv2d(1, 128, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(128, 128, 3, 1, 1)),
                nn.Sequential(activation(), MyConv2d(128, 256, 3, 1, 1) ),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(256, 256, 3, 1, 1)),
                nn.Sequential(activation(), MyConv2d(256, 512, 3, 1, 1) ),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(512, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.Flatten(), MyLinear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            ]
        if model_name=="VGG9":
            # architecture  = [
            #     nn.Sequential(nn.Conv2d(1, 128, 3, 1, 1), nn.BatchNorm2d(128), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
            #     nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
            #     nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
            #     nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
            #     nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
            #     nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            # ]
            architecture = [
                nn.Sequential(MyConv2d(1, 128, 3, 1, 1) ),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(128, 128, 3, 1, 1) ),
                nn.Sequential(activation(), MyConv2d(128, 128, 3, 1, 1) ),
                nn.Sequential(activation(), MyConv2d(128, 256, 3, 1, 1) ),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(256, 256, 3, 1, 1)),
                nn.Sequential(activation(), MyConv2d(256, 256, 3, 1, 1)),
                nn.Sequential(activation(), MyConv2d(256, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(512, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.Flatten(), MyLinear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            ]
        
    elif dataset in ("CIFAR10", "CIFAR100"):
        if model_name == "MLP3":
            architecture = [
                nn.Sequential(MyLinear(in_features=3 * 32 * 32, out_features=512, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=512, out_features=256, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=256, out_features=128, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=128, out_features=num_classes, activation=name_activation)),
            ]

        elif model_name == "MLP4":
           architecture = [
                nn.Sequential(MyLinear(3 * 32 * 32, 256)),
                nn.Sequential(activation(), MyLinear(256, 256)),
                nn.Sequential(activation(),MyLinear(256, 256)),
                nn.Sequential(activation(),MyLinear(256, num_classes)),
            ]
        
        elif model_name == "MLP8":
            # architecture = (
            #     [nn.Sequential(MyLinear(in_features=3 * 32 * 32, out_features=256, activation=name_activation))]+
            #     [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(6)]+
            #     [nn.Sequential(activation(), MyLinear(256, num_classes, activation=name_activation))    ]    
            #     )
            architecture = (
                [nn.Sequential(MyLinear(3 * 32 * 32, 256, activation=name_activation))]+
                [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(6)]+
                [nn.Sequential(activation(), MyLinear(256, num_classes, activation=name_activation))    ]    
                )
         
        elif model_name =="MLP16":
            architecture = (
                [nn.Sequential(MyLinear(3 * 32 * 32, 256, activation=name_activation))]+
                [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(14)]+
                [nn.Sequential(activation(), MyLinear(256, num_classes, activation=name_activation ))    ]
                )
        if model_name=="VGG5":
            # architecture = [
            #     nn.Sequential(nn.Conv2d(3, 128, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), activation()),
            #     nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2 , num_classes, bias=True)),
            # ]
            architecture = [
                nn.Sequential(MyConv2d(3, 128, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2),MyConv2d(128, 256, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2),MyConv2d(256, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2),MyConv2d(512, 512, 3, 1, 1)),
                nn.Sequential( activation(), nn.Flatten(), MyLinear(512 * (img_size // 2**3)**2 , num_classes, bias=True)),
            ]
        if model_name=="VGG7":
            architecture = [
                nn.Sequential(nn.Conv2d(3, 128, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
                nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
                nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
                nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            ]
            # architecture = [
            #     nn.Sequential(MyConv2d(3, 128, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(MyConv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
            #     nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
            #     nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
            #     nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            # ]
            # architecture = [
            #     nn.Sequential(MyConv2d(3, 128, 3, 1, 1)),
            #     nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(128, 128, 3, 1, 1)),
            #     nn.Sequential(activation(), MyConv2d(128, 256, 3, 1, 1) ),
            #     nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(256, 256, 3, 1, 1)),
            #     nn.Sequential(activation(), MyConv2d(256, 512, 3, 1, 1) ),
            #     nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(512, 512, 3, 1, 1)),
            #     nn.Sequential(activation(), nn.Flatten(), MyLinear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            # ]
            
        if model_name=="VGG9":
            #  architecture = [
            #     nn.Sequential(nn.Conv2d(3, 128, 3, 1, 1), nn.BatchNorm2d(128), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
            #     nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
            #     nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
            #     nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
            #     nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
            #     nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
            #     nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            # ]
            architecture = [
                nn.Sequential(MyConv2d(3, 128, 3, 1, 1) ),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(128, 128, 3, 1, 1) ),
                nn.Sequential(activation(), MyConv2d(128, 128, 3, 1, 1) ),
                nn.Sequential(activation(), MyConv2d(128, 256, 3, 1, 1) ),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(256, 256, 3, 1, 1)),
                nn.Sequential(activation(), MyConv2d(256, 256, 3, 1, 1)),
                nn.Sequential(activation(), MyConv2d(256, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.MaxPool2d(2, 2), MyConv2d(512, 512, 3, 1, 1)),
                nn.Sequential(activation(), nn.Flatten(), MyLinear(512 * (img_size // 2**3)**2, num_classes, bias=True)),
            ]
    return architecture
