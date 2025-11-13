from hyptorch.nn import ToPoincare
from networks.convnet import ConvNet, HyperConvNet
from networks.ResNet import resnet18, resnet34
from networks.ResNet12 import Res12
from networks.DenseNet import densenet121
from networks.WideResNet import wideres
from .kernels import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ProtoNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        model_name = args.model
        print(model_name)

        if model_name == "convnet":
            self.encoder = ConvNet(z_dim=args.dim)
        elif model_name == "resnet18":
            self.encoder = resnet18(remove_linear=True)
        elif model_name == "resnet34":
            self.encoder = resnet34(remove_linear=True)
        elif model_name == "densenet121":
            self.encoder = densenet121(remove_linear=True)
        elif model_name == "wideres":
            self.encoder = wideres(remove_linear=True)
        elif model_name == "resnet12":
            self.encoder = Res12()
        else:
            raise ValueError("Model not found")
        


        if args.hyperbolic:
            self.e2p = ToPoincare(c=args.c, train_c=args.train_c, train_x=args.train_x)
        

        if args.kernel == 0:
            ker = AHRad(args.c, 1, 100, args.dim, 20, 0.5)
        elif args.kernel == 2:
            ker = AHL(args.c, 100, args.dim, 1.)
        elif args.kernel == 3:
            ker = AHPoly(args.c, 100, args.dim, 0., 0.5, 1.)
        elif args.kernel == 4:
            ker = AHRBF(args.c, 100, args.dim, 0.1, 1.)
        elif args.kernel == 5:
            ker = AHLap(args.c, 100, args.dim, 0.1, 1.)
        return ker
    def forward(self, data_shot, data_query):
        proto = self.encoder(data_shot)
        if self.args.hyperbolic:
            proto = self.e2p(proto)
            if self.training:
                proto = proto.reshape(self.args.shot, self.args.way, -1).mean(dim=0)
            else:
                proto = proto.reshape(
                    self.args.shot, self.args.validation_way, -1
                ).mean(dim=0)
            proto = poincare_mean(proto, dim=0, c=self.e2p.c)
            data_query = self.e2p(self.encoder(data_query))

            if self.args.withkernel:
                logits = (
                    self.ker(data_query, proto)
                    / self.args.temperature
                )
            else:
                logits = (
                    -dist_matrix(data_query, proto, c=self.e2p.c) / self.args.temperature
                )
        else:
            if self.training:
                proto = proto.reshape(self.args.shot, self.args.way, -1).mean(dim=0)
            else:
                proto = proto.reshape(
                    self.args.shot, self.args.validation_way, -1
                ).mean(dim=0)
            data_query = self.encoder(data_query)
        
            if self.args.withkernel:
                logits = (
                    self.ker(data_query, proto)
                    / self.args.temperature
                )
            else:
                n = data_query.shape[0]
                m = proto.shape[0]
                data_query = data_query.unsqueeze(1).expand(n, m, -1)
                proto = proto.unsqueeze(0).expand(n, m, -1)
                logits = -torch.sqrt(((data_query - proto) ** 2).sum(dim=2)) / self.args.temperature
        
        return logits