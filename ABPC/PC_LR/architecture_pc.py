import math

from torch import nn


class MyLinear(nn.Linear):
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
        if self.activation == "relu":
            nn.init.kaiming_normal_(
                self.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

        elif self.activation == "leaky_relu":
            nn.init.kaiming_normal_(
                self.weight,
                a=0.01,
                mode="fan_in",
                nonlinearity="leaky_relu"
            )

        elif self.activation in ["tanh", "sigmoid"]:
            gain = nn.init.calculate_gain(
                self.activation
            )
            nn.init.xavier_normal_(
                self.weight,
                gain=gain
            )

        elif self.activation in ["gelu", "linear"]:
            nn.init.xavier_normal_(
                self.weight,
                gain=1.0
            )

        else:
            raise ValueError(
                f"Unknown activation: {self.activation}"
            )

        if self.bias is not None:
            nn.init.zeros_(self.bias)





    
def get_architecture(dataset: str,model_name: str, name_activation: str = "gelu") -> list:
    
    print(f"Getting architecture for dataset: {dataset}, model: {model_name}, activation: {name_activation}")
    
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
    
    if dataset == "MNIST":
        
        if model_name == "MLP3":
            architecture = [
                nn.Sequential(MyLinear(in_features=28 * 28, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=256, out_features=10, activation=name_activation)),
            ]
        elif model_name == "MLP5":
            architecture = [
                nn.Sequential(MyLinear(in_features=28 * 28, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=256, out_features=10, activation=name_activation)),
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
            architecture = [
                nn.Sequential(nn.Conv2d(1, 128, 3, 1, 1), activation(),nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), activation(),nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**4)**2 , num_classes, bias=True)),
            ]
        if model_name=="VGG8":
            architecture = [
                nn.Sequential(nn.Conv2d(1, 128, 3, 1, 1), nn.BatchNorm2d(128), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
                nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
                nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**4)**2, num_classes, bias=True)),
        ]
        
    elif dataset in ("CIFAR10", "CIFAR100"):
        if model_name == "MLP3":
            architecture = [
                nn.Sequential(MyLinear(in_features=3 * 32 * 32, out_features=512, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=512, out_features=256, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=256, out_features=128, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=128, out_features=num_classes, activation=name_activation)),
            ]

        elif model_name == "MLP5":
            architecture = [
                nn.Sequential(MyLinear(in_features=3 * 32 * 32, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential(activation(), MyLinear(in_features=256, out_features=256, activation=name_activation)),
                nn.Sequential( activation(), MyLinear(in_features=256, out_features=num_classes, activation=name_activation)),
            ]
        
        elif model_name == "MLP8":
            architecture = (
                [nn.Sequential(MyLinear(in_features=3 * 32 * 32, out_features=256, activation=name_activation))]+
                [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(6)]+
                [nn.Sequential(activation(), MyLinear(256, num_classes, activation=name_activation))    ]    
                )
        elif model_name =="MLP16":
            architecture = (
                [nn.Sequential(MyLinear(in_features=3 * 32 * 32, out_features=256, activation=name_activation))]+
                [nn.Sequential(activation(), MyLinear(256, 256, activation=name_activation)) for _ in range(14)]+
                [nn.Sequential(activation(), MyLinear(256, num_classes, activation=name_activation))    ]    
                )
        if model_name=="VGG5":
            architecture = [
                nn.Sequential(nn.Conv2d(3, 128, 3, 1, 1), activation(),nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), activation()),
                nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**3)**2 , num_classes, bias=True)),
            ]
        if model_name=="VGG8":
            architecture = [
                nn.Sequential(nn.Conv2d(3, 128, 3, 1, 1), nn.BatchNorm2d(128), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), activation()),
                nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), activation()),
                nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation()),
                nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), activation(), nn.MaxPool2d(2, 2)),
                nn.Sequential(nn.Flatten(), nn.Linear(512 * (img_size // 2**4)**2, num_classes, bias=True)),
        ]

    return architecture
