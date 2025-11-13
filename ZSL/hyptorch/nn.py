import math

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

import hyptorch.pmath as pmath


class HyperbolicMLR(nn.Module):
    r"""
    Module which performs softmax classification
    in Hyperbolic space.
    """
    def __init__(self, ball_dim, n_classes, c):
        super(HyperbolicMLR, self).__init__()
        self.a_vals = nn.Parameter(torch.Tensor(n_classes, ball_dim))
        self.p_vals = nn.Parameter(torch.Tensor(n_classes, ball_dim))
        self.c = c
        self.n_classes = n_classes
        self.ball_dim = ball_dim
        self.reset_parameters()

    def forward(self, x, c=None):
        if c is None:
            c = torch.as_tensor(self.c).type_as(x)
        else:
            c = torch.as_tensor(c).type_as(x)
        p_vals_poincare = pmath.expmap0(self.p_vals, c=c)
        conformal_factor = (1 - c * p_vals_poincare.pow(2).sum(dim=1, keepdim=True))
        a_vals_poincare = self.a_vals * conformal_factor
        logits = pmath._hyperbolic_softmax(x, a_vals_poincare, p_vals_poincare, c)
        return logits


    def extra_repr(self):
        return 'Poincare ball dim={}, n_classes={}, c={}'.format(
            self.ball_dim, self.n_classes, self.c
        )


    def reset_parameters(self):
        init.kaiming_uniform_(self.a_vals, a=math.sqrt(5))
        init.kaiming_uniform_(self.p_vals, a=math.sqrt(5))


class HypLinear(nn.Module):
    def __init__(self, in_features, out_features, c, bias=True):
        super(HypLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x, c=None):
        if c is None:
            c = self.c
        mv = pmath.mobius_matvec(self.weight, x, c=c)
        if self.bias is None:
            return pmath.project(mv, c=c)
        else:
            bias = pmath.expmap0(self.bias, c=c)
            return pmath.project(pmath.mobius_add(mv, bias), c=c)


    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}, c={}'.format(
            self.in_features, self.out_features, self.bias is not None, self.c
        )


class ConcatPoincareLayer(nn.Module):
    def __init__(self, d1, d2, d_out, c):
        super(ConcatPoincareLayer, self).__init__()
        self.d1 = d1
        self.d2 = d2
        self.d_out = d_out

        self.l1 = HypLinear(d1, d_out, bias=False, c=c)
        self.l2 = HypLinear(d2, d_out, bias=False, c=c)
        self.c = c

    def forward(self, x1, x2, c=None):
        if c is None:
            c = self.c
        return pmath.mobius_add(self.l1(x1), self.l2(x2), c=c)


    def extra_repr(self):
        return 'dims {} and {} ---> dim {}'.format(
            self.d1, self.d2, self.d_out
        )


class HyperbolicDistanceLayer(nn.Module):
    def __init__(self, c):
        super(HyperbolicDistanceLayer, self).__init__()
        self.c = c

    def forward(self, x1, x2, c=None):
        if c is None:
            c = self.c
        return pmath.dist(x1, x2, c=c, keepdim=True)

    def extra_repr(self):
        return 'c={}'.format(self.c)


class ToPoincare(nn.Module):
    r"""
    Module which maps points in n-dim Euclidean space
    to n-dim Poincare ball
    """
    def __init__(self, c, train_c=False, train_x=False, ball_dim=None, riemannian=True):
        super(ToPoincare, self).__init__()
        if train_x:
            if ball_dim is None:
                raise ValueError("if train_x=True, ball_dim has to be integer, got {}".format(ball_dim))
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter('xp', None)

        if train_c:
            self.c = nn.Parameter(torch.Tensor([c,]))
        else:
            self.c = c

        self.train_x = train_x
        
        
        self.riemannian = pmath.RiemannianGradient
        self.riemannian.c = c
        
        if riemannian:
            self.grad_fix = lambda x: self.riemannian.apply(x)
        else:
            self.grad_fix = lambda x: x
            
        
    def forward(self, x):
        
        if self.train_x:
            xp = pmath.project(pmath.expmap0(self.xp, c=self.c), c=self.c)
            return self.grad_fix(pmath.project(pmath.expmap(xp, x, c=self.c), c=self.c))
        return self.grad_fix(pmath.project(pmath.expmap0(x, c=self.c), c=self.c))

    def extra_repr(self):
        return 'c={}, train_x={}'.format(self.c, self.train_x)


class FromPoincare(nn.Module):
    r"""
    Module which maps points in n-dim Poincare ball
    to n-dim Euclidean space
    """
    def __init__(self, c, train_c=False, train_x=False, ball_dim=None):

        super(FromPoincare, self).__init__()

        if train_x:
            if ball_dim is None:
                raise ValueError("if train_x=True, ball_dim has to be integer, got {}".format(ball_dim))
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter('xp', None)

        if train_c:
            self.c = nn.Parameter(torch.Tensor([c,]))
        else:
            self.c = c

        self.train_c = train_c
        self.train_x = train_x

    def forward(self, x):
        if self.train_x:
            xp = pmath.project(pmath.expmap0(self.xp, c=self.c), c=self.c)
            return pmath.logmap(xp, x, c=self.c)
        return pmath.logmap0(x, c=self.c)

    def extra_repr(self):
        return 'train_c={}, train_x={}'.format(self.train_c, self.train_x)



class HyperSetAttn(nn.Module):
    def __init__(self, in_features, d, c, bias = True):
        super(HyperSetAttn, self).__init__()
        self.in_features = in_features
        self.d = d
        self.c = c



    def forward(self, x, c = None):
        (N, K, dim) = x.size()

        # y = pmath.dist_matrix(x[0,:,], x[0,:,])
        # print(y.size())
        X = []
        for i in range(N):
            sSet = x[i,:,]          #(K, dim)
            dis = pmath.dist_matrix(sSet, sSet, c = self.c)
            weight = F.softmax(-0.1*dis, dim = -1)
            # print(weight)
            # sSet_agg = torch.mm(weight, sSet)
            sSet_agg = pmath.weight_poincare_mean(sSet, weight, dim=0, c=self.c)
            sSet_agg = sSet_agg.view(K, dim)
            X.append(sSet_agg)
            # print('Hi',sSet_agg.size())
        X = torch.stack(X, dim = 0)
        x_res = pmath.project(pmath.mobius_add(X, x))

        return x_res

# class HyperSelfattn(nn.Module):
#     """
#     self attention in hyperbolic space
#     """
#     def __init__(self, in_features, d, c, bias = True):
#         super(HyperSelfattn, self).__init__()
#         self.in_features = in_features
#         self.out_features = in_features
#         self.mid_features = in_features // d
#         self.d = d
#         self.c = c
#         self.weightQ = nn.Parameter(torch.Tensor(self.mid_features, self.in_features))
#         self.weightV = nn.Parameter(torch.Tensor(self.mid_features, self.in_features))
#         self.weightK = nn.Parameter(torch.Tensor(self.mid_features, self.in_features))
#         self.weightF = nn.Parameter(torch.Tensor(self.out_features, self.mid_features)) 



#         if bias:
#             self.biasQ = nn.Parameter(torch.Tensor(self.mid_features))
#             self.biasV = nn.Parameter(torch.Tensor(self.mid_features))
#             self.biasK = nn.Parameter(torch.Tensor(self.mid_features))
#             self.biasF = nn.Parameter(torch.Tensor(self.out_features))
#         else:
#             self.register_parameter('biasQ', None)

#         self.reset_parameters()

#     def reset_parameters(self):
#         init.kaiming_uniform_(self.weightQ, a = math.sqrt(5))
#         init.kaiming_uniform_(self.weightV, a = math.sqrt(5))
#         init.kaiming_uniform_(self.weightK, a = math.sqrt(5))
#         init.kaiming_uniform_(self.weightF, a = math.sqrt(5))
#         if self.biasQ is not None:
#             fan_in_Q, _ = init._calculate_fan_in_and_fan_out(self.weightQ)
#             fan_in_V, _ = init._calculate_fan_in_and_fan_out(self.weightV)
#             fan_in_K, _ = init._calculate_fan_in_and_fan_out(self.weightK)
#             fan_in_F, _ = init._calculate_fan_in_and_fan_out(self.weightF)

#             boundQ = 1 / math.sqrt(fan_in_Q)
#             boundV = 1 / math.sqrt(fan_in_V)
#             boundK = 1 / math.sqrt(fan_in_K)
#             boundF = 1 / math.sqrt(fan_in_F)

#             init.uniform_(self.biasQ, -boundQ, boundQ)
#             init.uniform_(self.biasV, -boundV, boundV)
#             init.uniform_(self.biasK, -boundK, boundK)
#             init.uniform_(self.biasF, -boundF, boundF)

#     def set_reimannian_metric(self, x):
#         # gE = torch.eye(self.mid_features, self.mid_features, dtype=x.dtype, device=x.device)
#         mask = torch.zeros(self.mid_features, self.mid_features, dtype=x.dtype, device=x.device) 
#         lambda_x2 = (2.0 / (1 - self.c*(x.pow(2).sum(-1, keepdim=False))))**2
#         for i in range(self.mid_features):
#             mask[i, i] = lambda_x2
#         # gD = (lambda_x) * gE 

#         return mask


#     def forward(self, x, c = None):
#         if c is None:
#             c = self.c

#         (setNum, dim) = x.size()

#         # x = pmath.project(x, c = c)

#         x_Q = pmath.mobius_matvec(self.weightQ, x, c = c)
#         x_V = pmath.mobius_matvec(self.weightV, x, c = c)
#         x_K = pmath.mobius_matvec(self.weightK, x, c = c)

#         if self.biasQ is None:
#             x_Q = pmath.project(x_Q, c = c)
#             x_V = pmath.project(x_V, c = c)
#             x_K = pmath.project(x_K, c = c)
#         else:
#             biasQ = pmath.expmap0(self.biasQ, c = c)
#             biasV = pmath.expmap0(self.biasV, c = c)
#             biasK = pmath.expmap0(self.biasK, c = c)
#             x_Q = pmath.project(pmath.mobius_add(x_Q, biasQ), c = c)
#             x_V = pmath.project(pmath.mobius_add(x_V, biasV), c = c)
#             x_K = pmath.project(pmath.mobius_add(x_K, biasK), c = c)

#         o_Q = []
#         for i in range(setNum):
#             query = x_Q[i]
#             # print('Query', query)
#             z_K = pmath.project(pmath.logmap(query, x_K))   #project the keys vector to the tangent space of query
#             gD = self.set_reimannian_metric(query) ##
#             z_norm = torch.sqrt(torch.mm(torch.mm(z_K, gD), z_K.t()))
#             # print(z_norm)
#             weight = (torch.diag(z_norm))
#             # print(weight)
#             weight = F.softmax(-weight, dim = -1)
#             # print(weight)
#             z_V = pmath.project(pmath.logmap(query, x_V))   #project the value vector to the tangent space of query
#             o_query = (torch.mm(weight.view(1, setNum), z_V)).view(-1) 
#             o_query = pmath.project(pmath.expmap(query, o_query))   #project the value vector to the manifold of query
#             o_Q.append(o_query)
#         o_Q = torch.stack(o_Q, dim = 0)

#         o_Q = pmath.mobius_matvec(self.weightF, o_Q, c = c)

#         if self.biasQ is None:
#             o_Q = pmath.project(o_Q, c = c)
#         else:
#             biasF = pmath.expmap0(self.biasF, c = c)
#             o_Q = pmath.project(pmath.mobius_add(o_Q, biasF), c = c)

#         x_res = pmath.project(pmath.mobius_add(o_Q, x))
#         # print(x_res)

#         return x_res


# class HyperSelfattn_1(nn.Module):
#     """
#     self attention in hyperbolic space
#     """
#     def __init__(self, in_features, d, c, bias = True):
#         super(HyperSelfattn_1, self).__init__()
#         self.in_features = in_features
#         self.out_features = in_features
#         self.mid_features = in_features // d
#         self.d = d
#         self.c = c
#         # self.weightQ = nn.Parameter(torch.Tensor(self.mid_features, self.in_features))
#         # self.weightV = nn.Parameter(torch.Tensor(self.mid_features, self.in_features))
#         # self.weightK = nn.Parameter(torch.Tensor(self.mid_features, self.in_features))
#         # self.weightF = nn.Parameter(torch.Tensor(self.out_features, self.mid_features)) 



#         # if bias:
#         #     self.biasQ = nn.Parameter(torch.Tensor(self.mid_features))
#         #     self.biasV = nn.Parameter(torch.Tensor(self.mid_features))
#         #     self.biasK = nn.Parameter(torch.Tensor(self.mid_features))
#         #     self.biasF = nn.Parameter(torch.Tensor(self.out_features))
#         # else:
#         #     self.register_parameter('biasQ', None)

#         # self.reset_parameters()

#     def reset_parameters(self):
#         init.kaiming_uniform_(self.weightQ, a = math.sqrt(5))
#         init.kaiming_uniform_(self.weightV, a = math.sqrt(5))
#         init.kaiming_uniform_(self.weightK, a = math.sqrt(5))
#         init.kaiming_uniform_(self.weightF, a = math.sqrt(5))
#         if self.biasQ is not None:
#             fan_in_Q, _ = init._calculate_fan_in_and_fan_out(self.weightQ)
#             fan_in_V, _ = init._calculate_fan_in_and_fan_out(self.weightV)
#             fan_in_K, _ = init._calculate_fan_in_and_fan_out(self.weightK)
#             fan_in_F, _ = init._calculate_fan_in_and_fan_out(self.weightF)

#             boundQ = 1 / math.sqrt(fan_in_Q)
#             boundV = 1 / math.sqrt(fan_in_V)
#             boundK = 1 / math.sqrt(fan_in_K)
#             boundF = 1 / math.sqrt(fan_in_F)

#             init.uniform_(self.biasQ, -boundQ, boundQ)
#             init.uniform_(self.biasV, -boundV, boundV)
#             init.uniform_(self.biasK, -boundK, boundK)
#             init.uniform_(self.biasF, -boundF, boundF)

#     def set_reimannian_metric(self, x):
#         # gE = torch.eye(self.mid_features, self.mid_features, dtype=x.dtype, device=x.device)
#         mask = torch.zeros(self.mid_features, self.mid_features, dtype=x.dtype, device=x.device) 
#         lambda_x2 = (2.0 / (1 - self.c*(x.pow(2).sum(-1, keepdim=False))))**2
#         for i in range(self.mid_features):
#             mask[i, i] = lambda_x2
#         # gD = (lambda_x) * gE 

#         return mask


#     def forward(self, x, c = None):
#         if c is None:
#             c = self.c

#         (setNum, dim) = x.size()

#         # x = pmath.project(x, c = c)
#         x = pmath.expmap0(x, c=c)

#         # x_Q = pmath.mobius_matvec(self.weightQ, x, c = c)
#         # x_V = pmath.mobius_matvec(self.weightV, x, c = c)
#         # x_K = pmath.mobius_matvec(self.weightK, x, c = c)
#         x_Q = x
#         x_V = x
#         x_K = x

#         x_Q = pmath.project(x_Q, c = c)
#         x_V = pmath.project(x_V, c = c)
#         x_K = pmath.project(x_K, c = c)

#         # if self.biasQ is None:
#         #     x_Q = pmath.project(x_Q, c = c)
#         #     x_V = pmath.project(x_V, c = c)
#         #     x_K = pmath.project(x_K, c = c)
#         # else:
#         #     biasQ = pmath.expmap0(self.biasQ, c = c)
#         #     biasV = pmath.expmap0(self.biasV, c = c)
#         #     biasK = pmath.expmap0(self.biasK, c = c)
#         #     x_Q = pmath.project(pmath.mobius_add(x_Q, biasQ), c = c)
#         #     x_V = pmath.project(pmath.mobius_add(x_V, biasV), c = c)
#         #     x_K = pmath.project(pmath.mobius_add(x_K, biasK), c = c)

#         o_Q = []
#         for i in range(setNum):
#             query = x_Q[i]
#             # print('Query', query)
#             z_K = pmath.project(pmath.logmap(query, x_K))   #project the keys vector to the tangent space of query
#             gD = self.set_reimannian_metric(query) ##
#             z_norm = torch.sqrt(torch.mm(torch.mm(z_K, gD), z_K.t()))
#             # print(z_norm)
#             weight = (torch.diag(z_norm))
#             # print(weight)
#             weight = F.softmax(-weight, dim = -1)
#             # print(weight)
#             z_V = pmath.project(pmath.logmap(query, x_V))   #project the value vector to the tangent space of query
#             o_query = (torch.mm(weight.view(1, setNum), z_V)).view(-1) 
#             o_query = pmath.project(pmath.expmap(query, o_query))   #project the value vector to the manifold of query
#             o_Q.append(o_query)
#         o_Q = torch.stack(o_Q, dim = 0)
#         o_Q = pmath.project(o_Q, c = c)

#         # o_Q = pmath.mobius_matvec(self.weightF, o_Q, c = c)

#         # if self.biasQ is None:
#         #     o_Q = pmath.project(o_Q, c = c)
#         # else:
#         #     biasF = pmath.expmap0(self.biasF, c = c)
#         #     o_Q = pmath.project(pmath.mobius_add(o_Q, biasF), c = c)

#         x_res = pmath.project(pmath.mobius_add(o_Q, x))
#         # print(x_res)

#         return x_res


