import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import BertModel, BertConfig, BertTokenizer
# from utils.modeling import BertModel as SimBertModel
# from utils.modeling import BertConfig as SimBertConfig
from transformers import BertTokenizer
from kernels import *


class SimcseModel(nn.Module):

    def __init__(self, pretrained_model, pooling, dim, args, dropout=0.3):
        super(SimcseModel, self).__init__()
        # config = SimBertConfig.from_pretrained(pretrained_model)
        config = BertConfig.from_pretrained(pretrained_model)
        config.attention_probs_dropout_prob = dropout 
        config.hidden_dropout_prob = dropout
        self.bert = BertModel.from_pretrained(pretrained_model, config=config)
        # self.bert = SimBertModel.from_pretrained(pretrained_model, config=config)
        self.pooling = pooling
        self.ker = kernelized_sim(dim, args)

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(input_ids, attention_mask, token_type_ids, output_hidden_states=True, return_dict=True)
        # return out[1]
        if self.pooling == 'cls':
            return out.last_hidden_state[:, 0]  # [batch, 768]
        if self.pooling == 'pooler':
            return out.pooler_output  # [batch, 768]
        if self.pooling == 'last-avg':
            last = out.last_hidden_state.transpose(1, 2)  # [batch, 768, seqlen]
            return torch.avg_pool1d(last, kernel_size=last.shape[-1]).squeeze(-1)  # [batch, 768]
        if self.pooling == 'first-last-avg':
            first = out.hidden_states[1].transpose(1, 2)  # [batch, 768, seqlen]
            last = out.hidden_states[-1].transpose(1, 2)  # [batch, 768, seqlen]
            first_avg = torch.avg_pool1d(first, kernel_size=last.shape[-1]).squeeze(-1)  # [batch, 768]
            last_avg = torch.avg_pool1d(last, kernel_size=last.shape[-1]).squeeze(-1)  # [batch, 768]
            avg = torch.cat((first_avg.unsqueeze(1), last_avg.unsqueeze(1)), dim=1)  # [batch, 2, 768]
            return torch.avg_pool1d(avg.transpose(1, 2), kernel_size=2).squeeze(-1)  # [batch, 768]


def kernelized_sim(dim, args):
    if args.kernel == 0:
        ker = AHRad(args.c, 1, 10, dim, 5, 0.5)
    elif args.kernel == 1:
        ker = F.cosine_similarity
    elif args.kernel == 2:
        ker = AHL(args.c, 20, dim, 0.7)
    elif args.kernel == 3:
        ker = AHPoly(args.c, 20, dim, 0., 0.5, 1.)
    elif args.kernel == 4:
        ker = AHRBF(args.c, 20, dim, 0.1, 1.)
    elif args.kernel == 5:
        ker = AHLap(args.c, 20, dim, 0.1, 1.)
    return ker
        



def simcse_sup_loss(ker, y_pred, device, args):
 
    if args.kernel == 1:
        similarities = ker(y_pred.unsqueeze(1), y_pred.unsqueeze(0), dim=-1)
    else:
        similarities = ker(y_pred, y_pred)
    
    row = torch.arange(0, y_pred.shape[0], 3)
    col = torch.arange(0, y_pred.shape[0])
    col = col[col % 3 != 0]

    similarities = similarities[row, :]
    similarities = similarities[:, col]
    if args.kernel != 16:
        similarities = (similarities - similarities.min()) / (similarities.max() - similarities.min() + 1e-8)
    

    similarities = similarities / args.lamda

    y_true = torch.arange(0, len(col), 2, device=device)
    loss = F.cross_entropy(similarities, y_true)
    return loss


