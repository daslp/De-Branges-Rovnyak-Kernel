import torch
import torch.nn as nn
from torch.autograd import grad
from hyptorch.pmath import *
from copy import deepcopy
import math
import torch.nn.functional as F
import numpy as np
from torch import tensor
from torch.nn import Module


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _tensor_dot(x, y):
    res = torch.einsum("ij,kj->ik", (x, y))
    return res


class AHRad_base(nn.Module):
    def __init__(self, c, gamma, N, dim):
        super(AHRad_base, self).__init__()
        self.c = c
        self.N = N
        self.dim = dim
        self.gamma = gamma
        self.a = torch.nn.Parameter(torch.randn(N, dim))
        self.r = torch.nn.Parameter(torch.randn(N, 1))
        self.w = torch.nn.Parameter(torch.randn(N, 1))
    
    def avg_mobius(self, x):
        x_e = x.unsqueeze(1)
        r = F.sigmoid(self.r)
        w = torch.cat([self.w, self.w], dim=0).to(x.device)
        w = F.softmax(w, dim=0).unsqueeze(0)
        # print(w)
        a = torch.cat([self.a, -self.a], dim=0).to(x.device)
        r = torch.cat([r, r], dim=0).to(x.device)
        a_mobius = ((a / (a.norm(dim=-1, keepdim=True) + 1e-5)) * r / self.c ** 0.5).to(x.device)
        a_e = a_mobius.unsqueeze(0).to(x.device)
        a_norm = (a_e * a_e).sum(dim=-1, keepdim=True)
        inner = (x_e * a_e).sum(dim=-1, keepdim=True)
        s_a = torch.sqrt(1 - self.c * a_norm + 1e-8)

        Px = (inner / (a_norm + 1e-8)) * a_e
        Qx = x_e - Px

        phi = (a_e - Px - s_a * Qx) / (1 - self.c * inner + 1e-8)
        return self.c ** 0.5 * (phi * w).mean(dim=1)

    def forward(self, x, y):
        x_norm = torch.norm(x, dim=-1, keepdim=True)
        y_norm = torch.norm(y, dim=-1, keepdim=True)
        bx = self.avg_mobius(x)
        by = self.avg_mobius(y)
        bx_norm = torch.norm(bx, dim=-1, keepdim=True)
        by_norm = torch.norm(by, dim=-1, keepdim=True)
        numerator = (1 - self.gamma * _tensor_dot(bx, by)) * _tensor_dot(torch.sqrt(1 - self.c * x_norm ** 2), torch.sqrt(1 - self.c * y_norm ** 2))
        denominator = (1 - self.c * _tensor_dot(x, y)) * _tensor_dot(torch.sqrt(1 - self.gamma * bx_norm ** 2), torch.sqrt(1 - self.gamma * by_norm ** 2))
        # print(bx)
        return numerator / (denominator + 1e-8)



class AHRad(nn.Module):
    def __init__(self, c, gamma, N, dim, M, alpha):
        super(AHRad, self).__init__()
        self.c = c
        self.dbr_ker = AHRad_base(c, gamma, N, dim)
        self.M = M
        self.a = nn.Parameter(torch.randn(M))
        self.b = nn.Parameter(torch.tensor([0.]))
        self.alpha = alpha

    def forward(self, x, y):
        x = project(x, c=self.c) * self.alpha
        y = project(y, c=self.c) * self.alpha
        dbr_square = (self.dbr_ker(x, y) ** 2).unsqueeze(-1).repeat(1, 1, self.M)
        cumulative_prod = dbr_square.cumprod(dim=-1)
        return torch.tensordot(cumulative_prod.to(torch.float32), F.softplus(self.a).to(x.device), dims=([2], [0]))
    

class AHL(nn.Module):
    def __init__(self, c, N, dim, alpha):
        super(AHL, self).__init__()
        self.c = c
        self.N = N
        self.dim = dim
        self.a = torch.nn.Parameter(torch.randn(N, dim))
        self.r = torch.nn.Parameter(torch.randn(N, 1))
        self.w = torch.nn.Parameter(torch.randn(N, 1))
        self.alpha = alpha

    def avg_mobius(self, x):
        x_e = x.unsqueeze(1)
        r = F.sigmoid(self.r)
        w = torch.cat([self.w, self.w], dim=0).to(x.device)
        w = F.softmax(w, dim=0).unsqueeze(0)
        a = torch.cat([self.a, -self.a], dim=0).to(x.device)
        r = torch.cat([r, r], dim=0).to(x.device)
        a_mobius = ((a / (a.norm(dim=-1, keepdim=True) + 1e-5)) * r / self.c ** 0.5).to(x.device)
        a_e = a_mobius.unsqueeze(0).to(x.device)
        a_norm = (a_e * a_e).sum(dim=-1, keepdim=True)
        inner = (x_e * a_e).sum(dim=-1, keepdim=True)
        s_a = torch.sqrt(1 - self.c * a_norm + 1e-8)

        Px = (inner / (a_norm + 1e-8)) * a_e
        Qx = x_e - Px

        phi = (a_e - Px - s_a * Qx) / (1 - self.c * inner + 1e-8)
        return self.c ** 0.5 * (phi * w).mean(dim=1)
    
    def dBRK(self, x, y):
        bx = self.avg_mobius(x)
        by = self.avg_mobius(y)
        numerator = (1 - 0.1 * _tensor_dot(bx, by))
        denominator = (1 - self.c * _tensor_dot(x, y))
        return numerator / (denominator + 1e-5)

    
    def forward(self, x, y):
        x = project(x, c=self.c) * self.alpha
        y = project(y, c=self.c) * self.alpha
        return self.dBRK(x, y)


class AHPoly(AHL):
    def __init__(self, c, N, dim, b, d, alpha):
        super(AHPoly, self).__init__(c, N, dim, alpha)
        self.b = b
        self.d = d
    
    def forward(self, x, y):
        x = project(x, c=self.c) * self.alpha
        y = project(y, c=self.c) * self.alpha
        return (self.dBRK(x, y) + self.b) ** self.d
    

class AHRBF(AHL):
    def __init__(self, c, N, dim, tau, alpha):
        super(AHRBF, self).__init__(c, N, dim, alpha)
        self.tau = tau
    
    def forward(self, x, y):
        x = project(x, c=self.c) * self.alpha
        y = project(y, c=self.c) * self.alpha
        return -(self.dBRK(x, x).diagonal().unsqueeze(1) + self.dBRK(y, y).diagonal().unsqueeze(0)-2 * self.dBRK(x, y)) / (2 * self.tau ** 2)
    

class AHLap(AHL):
    def __init__(self, c, N, dim, tau, alpha):
        super(AHLap, self).__init__(c, N, dim, alpha)
        self.tau = tau
    
    def forward(self, x, y):
        x = project(x, c=self.c) * self.alpha
        y = project(y, c=self.c) * self.alpha
        return -(self.dBRK(x, x).diagonal().unsqueeze(1) + self.dBRK(y, y).diagonal().unsqueeze(0)-2 * self.dBRK(x, y) + 1e-5) ** 0.5 / (self.tau)
    
