from __future__ import print_function
import sys
sys.dont_write_bytecode = True
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "1"

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import argparse
import scipy.io
import torch.optim as optim
import os.path as osp


from tensorboardX import SummaryWriter
from hyptorch.pmath import *
from utils import (
    pprint,
    set_gpu,
    ensure_path,
)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# print(device)

#### parameters
seen_class = 40
unseen_class = 10
total_class = seen_class + unseen_class


parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--save_path", type=str, default=None)
parser.add_argument("--c", type=float, default=1e-3)
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--tau", type=float, default=100)
parser.add_argument("--width", type=float, default=1.0)
parser.add_argument('--save_dir', type=str, default='./checkpoints')
parser.add_argument("--kernel", type=int, default=100)


args = parser.parse_args()
pprint(vars(args))
set_gpu(args.gpu)

if torch.cuda.is_available():
    print("CUDA IS AVAILABLE")
        

    if args.save_path is None:
        save_path1 = "AWA1_ker{}".format(args.kernel)
        save_path2 = ".".join(
            [
                "_batchsize",str(args.batch_size),
                "_epoch",str(args.epoch),
                "_c",str(args.c),
            ]
        )

    if args.tau:
        save_path2 += '-tau' + str(args.tau)
    if args.width:
        save_path2 += '-width' + str(args.width)

    if not os.path.exists(os.path.join(args.save_dir, save_path1)):
        os.makedirs(os.path.join(args.save_dir, save_path1))
    args.save_path = os.path.join(args.save_dir, save_path1, save_path2)
    ensure_path(args.save_path)

parameter_c = args.c
ker = args.kernel
batch_size = args.batch_size
epoch = args.epoch
tau = args.tau
width = args.width

############################# Data 
#### load seen train
temp = scipy.io.loadmat('./data/AWA1/seen_train.mat')
seen_feature_train = temp['feature'] #feature
print("Seen Feature Size for Training:", seen_feature_train.shape)      #(10320, 2048)

temp = scipy.io.loadmat('./data/AWA1/seen_train_label.mat')
seen_labels_train = temp['label'] #label 
seen_labels_train = np.squeeze(seen_labels_train)
print("Seen Label Size:", seen_labels_train.shape)

step_batch_size = int(len(seen_labels_train)/batch_size)-1


###### load seen test
temp = scipy.io.loadmat('./data/AWA1/seen_test.mat')
seen_feature_test = temp['feature']
print("Seen Feature Size for Test:", seen_feature_test.shape)

temp = scipy.io.loadmat('./data/AWA1/seen_test_label.mat')
seen_labels_train_test = temp['label']
seen_labels_train_test = np.squeeze(seen_labels_train_test)
print("Seen Label Size for Test:", seen_labels_train_test.shape)

###### load unseen
temp = scipy.io.loadmat('./data/AWA1/unseen_test.mat')
unseen_feature = temp['feature']
print("Unseen Feature Size:", unseen_feature.shape)

temp = scipy.io.loadmat('./data/AWA1/unseen_test_label.mat')
unseen_labels = temp['label'] 
unseen_labels = np.squeeze(unseen_labels) + seen_class
print("Unseen Label Size:", unseen_labels.shape)


############## attribute 
temp = scipy.io.loadmat('./data/AWA1/seen_attribute.mat')
seen_attribute = temp['seen_attribute'] 
print("Seen Attribute Size:", seen_attribute.shape)    

temp = scipy.io.loadmat('./data/AWA1/unseen_attribute.mat')
unseen_attribute = temp['unseen_attribute']
print("Unseen Attribute Size:", unseen_attribute.shape)

attribute = np.append(seen_attribute,unseen_attribute,axis=0)
print("All Attribute Size:", attribute.shape)   


############# model
class semantic_feature(nn.Module):
    def __init__(self, para_c, kernel):
        super(semantic_feature, self).__init__()
        self.fc1 = nn.Linear(85, 1200)
        self.fc2 = nn.Linear(1200, 2048)
        self.relu = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm1d(1200)
        self.bn2 = nn.BatchNorm1d(2048) 
        self.parameter_c = para_c
        self.constrain = F.softplus
        if kernel == 0:
            self.ker = AHRad(c=para_c, gamma=1, N=25, dim=2048, M=20, alpha=0.5)
        elif kernel == 1:
            self.ker = AHL(c=para_c, N=10, dim=2048, alpha=.5)
        elif kernel == 2:
            self.ker = AHPoly(c=para_c, N=10, dim=2048, b=1, d=1.1, alpha=.5)
        elif kernel == 3:
            self.ker = AHRBF(c=para_c, N=10, dim=2048, tau=1, alpha=.5)
        elif kernel == 4:
            self.ker = AHLap(c=para_c, N=10, dim=2048, tau=1, alpha=.5)




    def forward(self, x, x_visual=torch.tensor([])):
        x = self.relu (self.bn1(self.fc1(x)))
        x = self.relu (self.bn2(self.fc2(x)))
        x_semantic = x
        if torch.numel(x_visual) == 0: 
            return 0, x_semantic
        else:
            x = tau * self.ker(x_semantic, x_visual)
            logits = F.log_softmax(x.t(), dim = 1)
            return logits, x_semantic

Model_semantic  = semantic_feature(para_c=parameter_c, kernel=ker)

########## optimizer
optimizer = optim.Adam(Model_semantic.parameters() , lr=0.0005, betas=(0.9, 0.999),weight_decay=0.0005)


scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.2)


###################### training
Model_semantic.to(device)
arr = np.arange(len(seen_labels_train)) 
step_batch_size = int(len(seen_labels_train)/batch_size)

print("-----------------------------Training Stage--------------------------------")

with open(osp.join(args.save_path,'logger.csv'), 'w') as f:
    f.write("-----------------------------Training Stage--------------------------------\n")

last_accuracy = 0.0
last_gzsl_seen_accuracy = 0.0
last_gzsl_unseen_accuracy = 0.0
last_H = 0.0


writer = SummaryWriter(comment=args.save_path)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.01)

for j in range(0,epoch):

    np.random.shuffle(arr) 
    for i in range(0,step_batch_size):  
        temp = arr[i*batch_size:(i+1)*batch_size] 
        

        # label
        batch_y = seen_labels_train[temp] 
        batch_y = batch_y.astype(int) 
        batch_y = torch.from_numpy(batch_y)
        batch_y = batch_y.to(device)

        # visual
        batch_x_visual = seen_feature_train[temp,:] 
        batch_x_visual = torch.from_numpy(batch_x_visual) 
        batch_x_visual = batch_x_visual.to(device)       



        # semantic
        batch_x_semantic = torch.from_numpy(seen_attribute).cuda() 
        log_probs,_ =   Model_semantic(batch_x_semantic.float(), batch_x_visual.float())    

 
        loss = criterion(log_probs, batch_y)
        

        optimizer.zero_grad()  
        loss.backward(retain_graph=True)
        optimizer.step()


    print('epoch {}, loss={:.4f}'.format(j, loss.item()))
    with open(osp.join(args.save_path,'logger.csv'), 'a') as f:
        f.write('epoch {}, loss={:.4f}\n'.format(j, loss.item()))
    
    scheduler.step()

    if (j+1)%1 == 0: 
        with open(osp.join(args.save_path,'logger.csv'), 'a') as f:
            f.write("-----------------Testing-----------------\n")



        print("-----------------Testing-----------------")

        ################## Evaluation
        Model_semantic.eval()

        # ZSL
        with torch.no_grad():
            batch_x_visual = torch.from_numpy(unseen_feature).cuda()
            batch_x_semantic = torch.from_numpy(unseen_attribute).cuda() 
            logits, _ = Model_semantic(batch_x_semantic.float(), batch_x_visual.float()) 
            preds = torch.argmax(logits, dim=1)  # shape: (m,)

            correct = torch.eq(preds + seen_class, torch.from_numpy(unseen_labels).cuda()).sum().item()
            accuracy_test_ZSL = correct / len(unseen_labels)


        # Generelized ZSL
        with torch.no_grad():
            batch_x_visual = torch.from_numpy(seen_feature_test).cuda() 
            batch_x_semantic = torch.from_numpy(attribute).cuda() #atrribute，semantic
            logits, _ =   Model_semantic(batch_x_semantic.float(), batch_x_visual.float())
            preds = torch.argmax(logits, dim=1)  # shape: (m,)


            correct = torch.eq(preds, torch.from_numpy(seen_labels_train_test).cuda()).sum().item()
            accuracy_seen_test_ZSL = correct / len(seen_labels_train_test)


            batch_x_visual = torch.from_numpy(unseen_feature).cuda() 
            batch_x_semantic = torch.from_numpy(attribute).cuda() #atrribute，semantic
            logits, _ =   Model_semantic(batch_x_semantic.float(), batch_x_visual.float())
            preds = torch.argmax(logits, dim=1)  # shape: (m,)

            correct = torch.eq(preds, torch.from_numpy(unseen_labels).cuda()).sum().item()
            accuracy_unseen_test_ZSL = correct / len(unseen_labels)

            print('Zero-shot learning')
            print('ZSL',accuracy_test_ZSL)
            print('----------------------------------------------------')
            print('Generelized zero-shot learning')
            print('seen',accuracy_seen_test_ZSL)
            print('unseen',accuracy_unseen_test_ZSL)
            HM = (2*accuracy_seen_test_ZSL*accuracy_unseen_test_ZSL)/(accuracy_seen_test_ZSL+accuracy_unseen_test_ZSL)
            print('Harmonic mean',HM)

            with open(osp.join(args.save_path,'logger.csv'), 'a') as f:
                #f.write("final zsl result: {:.4f}\n".format(last_accuracy))
                f.write('Zero-shot learning\n')
                f.write("ZSL: {:.4f}\n".format(accuracy_test_ZSL))
                f.write('----------------------------------------------------\n')
                f.write('Generelized zero-shot learning\n')
                f.write("seen {:.4f}\n".format(accuracy_seen_test_ZSL))
                f.write("unseen {:.4f}\n".format(accuracy_unseen_test_ZSL))
                f.write("Harmonic mean {:.4f}\n".format(HM))

        # if accuracy_test_ZSL > last_accuracy:
        if HM > last_H:
            last_accuracy = accuracy_test_ZSL
            last_gzsl_seen_accuracy = accuracy_seen_test_ZSL
            last_gzsl_unseen_accuracy = accuracy_unseen_test_ZSL
            last_H = HM             
    writer.close()

print("-------------Finish training-------------")
print("final zsl result:", last_accuracy)
print('final gzsl result: seen=%.4f, unseen=%.4f, h=%.4f' % (last_gzsl_seen_accuracy, last_gzsl_unseen_accuracy, last_H))

with open(osp.join(args.save_path,'logger.csv'), 'a') as f:
    f.write("-------------Finish training-------------\n")
    f.write("final zsl result: {:.4f}\n".format(last_accuracy))
    f.write('final gzsl result: seen={:.4f}, unseen={:.4f}, h={:.4f}'.format(last_gzsl_seen_accuracy, last_gzsl_unseen_accuracy, last_H)) 