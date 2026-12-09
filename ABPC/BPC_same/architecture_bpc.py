import math



from torch import nn
from torch.nn.utils import parametrize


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
        bias: bool = True,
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
        if self.activation == "relu":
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
            device=device, dtype=dtype
        )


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
        if self.activation == "relu":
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

class MyConvTranspose2d4(nn.ConvTranspose2d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups: int = 1,
        bias: bool = True,
        dilation=1,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
        activation: str = "leaky_relu",
    ):
        self.activation = activation.lower()
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,  # ★ 이 부분 추가
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype
        )

class MyConvTranspose2d3(nn.ConvTranspose2d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups: int = 1,
        bias: bool = True,
        dilation=1,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
        activation: str = "leaky_relu",
    ):
        self.activation = activation.lower()
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,  # ★ 이 부분 추가
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype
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
    
    
class MyConvTranspose2d2(nn.ConvTranspose2d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups: int = 1,
        bias: bool = True,
        dilation=1,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
        activation: str = "leaky_relu",
    ):
        self.activation = activation.lower()
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,  # ★ 이 부분 추가
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype
        )

    def reset_parameters(self):
        if self.activation == "relu":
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

class MyConvTranspose2d1(nn.ConvTranspose2d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups: int = 1,
        bias: bool = True,
        dilation=1,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
        activation: str = "leaky_relu",
    ):
        self.activation = activation.lower()
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,  # ★ 이 부분 추가
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype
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


class TransposeWeight(nn.Module):
    """Linear의 역방향에서 동일한 Parameter의 전치 view를 사용한다."""

    def forward(self, weight):
        return weight.transpose(0, 1)

    def right_inverse(self, weight):
        return weight.transpose(0, 1)


def _make_tied_linear(up):
    # 원본 MyLinear1~4 중 up과 동일한 클래스를 사용한다.
    down = type(up)(
        up.out_features, up.in_features,
        bias=up.bias is not None,
        activation=getattr(up, "activation", "leaky_relu"),
    ).to(device=up.weight.device, dtype=up.weight.dtype)

    parametrize.register_parametrization(down, "weight", TransposeWeight())
    down.parametrizations.weight.original = up.weight
    return down


def _make_tied_conv(up, MyConvTranspose2d, input_hw, output_hw, pooled):
    # 원본 VGG는 stride=1 Conv 앞에 2x2 MaxPool을 배치한다.
    # Down에서는 별도의 Upsample 없이 ConvTranspose2d가 크기를 복원한다.
    stride = tuple(s * 2 if pooled else s for s in up.stride)
    padding, output_padding = [], []
    for source, target, s, p, k, d in zip(
        output_hw, input_hw, stride, up.padding, up.kernel_size, up.dilation
    ):
        # target = (source-1)*stride - 2*padding + dilation*(kernel-1) + 1 + output_padding
        base = (source - 1) * s + d * (k - 1) + 1
        # 기존 Conv padding을 우선 사용하고, 홀수 크기에서는 자동 보정한다.
        candidates = [p] + [q for q in range(max(base - target + s, 0) // 2 + 1) if q != p]
        for q in candidates:
            op = target - base + 2 * q
            if 0 <= op < s:
                padding.append(q)
                output_padding.append(op)
                break
        else:
            raise ValueError(f"Cannot restore spatial size {source} -> {target}")

    down = MyConvTranspose2d(
        up.out_channels, up.in_channels, up.kernel_size,
        stride=stride, padding=tuple(padding),
        output_padding=tuple(output_padding), groups=up.groups,
        bias=up.bias is not None, dilation=up.dilation,
        device=up.weight.device, dtype=up.weight.dtype,
        activation=getattr(up, "activation", "leaky_relu"),
    )
    # Conv2d와 ConvTranspose2d는 역방향 채널에서 weight shape이 동일하다.
    if down.weight.shape != up.weight.shape:
        raise ValueError("Convolution weight shape mismatch")
    down.weight = up.weight
    return down


def make_architecture_down(architecture_up, activation, img_size, MyConvTranspose2d):
    """원본 MLP/VGG의 block 배치와 출력 크기를 유지하는 tied decoder."""
    records = []
    hw = (img_size, img_size)
    channels = None
    post_activation = False

    # Up의 각 block에서 weight layer와 공간 크기 정보를 기록한다.
    for block in architecture_up:
        input_hw = hw
        pooled = False
        unflatten_shape = None
        layer = None
        for module in block:
            if isinstance(module, nn.MaxPool2d):
                # 이 함수는 원본의 2x2 / stride 2 MaxPool 구조를 대상으로 한다.
                if (module.kernel_size not in (2, (2, 2))
                        or module.stride not in (2, (2, 2))
                        or module.padding not in (0, (0, 0))
                        or module.dilation not in (1, (1, 1))
                        or module.ceil_mode or module.return_indices):
                    raise ValueError("Unsupported MaxPool2d configuration")
                hw = tuple(n // 2 for n in hw)
                pooled = True
            elif isinstance(module, nn.Conv2d):
                layer = module
                channels = module.out_channels
                hw = tuple(
                    (n + 2*p - d*(k-1) - 1) // s + 1
                    for n, p, d, k, s in zip(
                        hw, module.padding, module.dilation,
                        module.kernel_size, module.stride
                    )
                )
            elif isinstance(module, nn.Flatten):
                unflatten_shape = (channels, *hw)
            elif isinstance(module, nn.Linear):
                layer = module
            elif isinstance(module, activation):
                if layer is not None:
                    post_activation = True
            else:
                raise TypeError(f"Unsupported module: {type(module).__name__}")
        if layer is None:
            raise ValueError("Each up block must contain a weight layer")
        records.append((layer, input_hw, hw, pooled, unflatten_shape))

    # 원본 MLP3는 up이 pre-activation이지만 down은 post-activation이다.
    if len(records) == 3 and all(isinstance(r[0], nn.Linear) for r in records):
        post_activation = True

    architecture_down = []
    for i, (up, input_hw, output_hw, pooled, unflatten_shape) in enumerate(reversed(records)):
        last = i == len(records) - 1
        modules = []
        # MLP3/5는 원본처럼 activation을 뒤에, 나머지는 앞에 둔다.
        if i > 0 and not post_activation:
            modules.append(activation())

        if isinstance(up, nn.Linear):
            modules.append(_make_tied_linear(up))
            if unflatten_shape is not None:
                modules.append(nn.Unflatten(1, unflatten_shape))
        else:
            modules.append(_make_tied_conv(
                up, MyConvTranspose2d, input_hw, output_hw, pooled
            ))

        if last:
            modules.append(nn.Tanh())
        elif post_activation:
            modules.append(activation())
        architecture_down.append(nn.Sequential(*modules))

    return architecture_down


def get_architecture(dataset: str, model_name: str, name_activation: str = "gelu", weight_init: str = "kaiming") -> list:
    print(f"Getting architecture for dataset: {dataset}, model: {model_name}, activation: {name_activation}")

    activations = {
        "relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh,
        "leaky_relu": nn.LeakyReLU, "sigmoid": nn.Sigmoid,
        "linear": nn.Identity,
    }
    activation = activations[name_activation]

    datasets = {"MNIST": (1, 28, 10), "CIFAR10": (3, 32, 10), "CIFAR100": (3, 32, 100)}
    in_channels, img_size, num_classes = datasets[dataset]

    # 원본 weight_init 선택과 초기화 클래스 유지
    MyLinear, MyConv2d, MyConvTranspose2d = {
        "gaussian": (MyLinear1, MyConv2d1, MyConvTranspose2d1),
        "orthogonal": (MyLinear2, MyConv2d2, MyConvTranspose2d2),
        "uniform": (MyLinear3, MyConv2d3, MyConvTranspose2d3),
    }.get(weight_init, (MyLinear4, MyConv2d4, MyConvTranspose2d4))

    mlp_models = {"MLP4", "MLP8", "MLP16"}
    if dataset == "MNIST":
        mlp_models.update({"MLP3", "MLP5"})

    if model_name in mlp_models:
        depth = int(model_name[3:])
        input_dim = in_channels * img_size ** 2
        dims = [input_dim] + [256] * (depth - 1) + [num_classes]
        # 원본 MLP4/5는 activation 인자를 생략해 기본 초기화 옵션을 사용한다.
        linear_kwargs = {} if depth in (4, 5) else {"activation": name_activation}
        architecture_up = []
        for i, (a, b) in enumerate(zip(dims, dims[1:])):
            linear = MyLinear(a, b, **linear_kwargs)
            if depth == 5:
                # 원본 MLP5: Linear -> activation
                modules = [linear] + ([activation()] if i < depth - 1 else [])
            else:
                # 나머지 MLP: activation -> Linear (첫 block 제외)
                modules = ([activation()] if i > 0 else []) + [linear]
            architecture_up.append(nn.Sequential(*modules))

    elif model_name in ("VGG5", "VGG7", "VGG9"):
        # Pooling은 0-based index의 해당 Conv 바로 앞에 배치한다.
        channels, pool_before = {
            "VGG5": ([128, 256, 512, 512], {1, 2, 3}),
            "VGG7": ([128, 128, 256, 256, 512, 512], {1, 3, 5}),
            "VGG9": ([128, 128, 128, 256, 256, 256, 512, 512], {1, 4, 7}),
        }[model_name]
        architecture_up = []
        for i, (a, b) in enumerate(zip([in_channels] + channels[:-1], channels)):
            modules = [activation()] if i > 0 else []
            if i in pool_before:
                modules.append(nn.MaxPool2d(2, 2))
            modules.append(MyConv2d(a, b, 3, 1, 1))
            architecture_up.append(nn.Sequential(*modules))
        final_size = img_size // (2 ** len(pool_before))
        architecture_up.append(nn.Sequential(
            activation(), nn.Flatten(),
            MyLinear(channels[-1] * final_size ** 2, num_classes, bias=True),
        ))
    else:
        raise ValueError(f"Unsupported dataset/model combination: {dataset}/{model_name}")

    architecture_down = make_architecture_down(
        architecture_up, activation, img_size, MyConvTranspose2d
    )
    return architecture_up, architecture_down
