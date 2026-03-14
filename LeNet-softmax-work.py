import torchvision as tv
from torch.utils.data import DataLoader as DL
from torchvision import transforms as T
import torch as t
from torch import nn
import matplotlib.pyplot as plt


bath_size=128
Lr=0.3
train_num=15
wd=5e-5

def get_data(bath_size):
    trasform_type=T.Compose([
        T.ToTensor(),
        T.Normalize((0.2860,),(0.3530))
    ])
    train_data=tv.datasets.FashionMNIST(root='..\data', train=True, transform=trasform_type,download=True)
    test_data=tv.datasets.FashionMNIST(root='..\data',train=False,transform=trasform_type,download=True)
    train_DataLoader=DL(train_data,batch_size=bath_size,shuffle=True)
    test_DataLoader=DL(test_data,batch_size=bath_size,shuffle=False)
    return train_DataLoader,test_DataLoader

def init_weights(m):
    if type(m) == nn.Linear or type(m) == nn.Conv2d:
        nn.init.xavier_uniform_(m.weight)
        nn.init.constant_(m.bias, 0)

def get_model():
    net=nn.Sequential(nn.Conv2d(1,6,kernel_size=5,padding=2),nn.ReLU(),
                      nn.AvgPool2d(2,stride=2),
                      nn.Conv2d(6,16,kernel_size=5),nn.ReLU(),
                      nn.AvgPool2d(2,stride=2),nn.Flatten(),
                      nn.Linear(400,120),
                      nn.ReLU(),nn.Dropout(0.2),
                      nn.Linear(120,84),
                      nn.ReLU(),nn.Dropout(0.2),
                      nn.Linear(84,10))
    net.apply(init_weights)
    Loss=nn.CrossEntropyLoss()
    train_pro=t.optim.SGD(net.parameters(),lr=Lr,weight_decay=5e-5)
    return net,Loss,train_pro

def get_plt(x1,y1,x2,y2):
    linstye1 = dict(marker='*', markersize=7, markeredgecolor='black')
    linstye2 = dict(marker='+', markersize=7, markeredgecolor='red')
    fig,ax1=plt.subplots()
    plt.title(f"LeNet-train_lr={Lr}_bathsize={bath_size}", fontsize=25, family="Arial", fontweight="bold")
    plt.xlabel("epochs", fontsize=25, family="Arial", fontweight="bold")

    ax1.set_ylabel("*-Accurary%", fontsize=25, family="Arial", fontweight="bold")
    ax1.plot(x1,y1,**linstye1)
    ax1.tick_params(axis='y',labelcolor='black')
    ax1.grid(linewidth=1, linestyle='dotted')

    ax2=ax1.twinx()
    ax2.set_ylabel("+-Loss", fontsize=25, family="Arial", fontweight="bold")
    ax2.plot(x2,y2,**linstye2)
    ax2.tick_params(axis='y',labelcolor='black')

    plt.tight_layout()
    plt.show()

def train_eval(train_num,traDown,tetDown,net,loss,train_pro):
    Rlist=[]
    Llist=[]
    for epoch in range(train_num):
        net.train()
        for x,y in traDown:
            l=loss(net(x),y)
            train_pro.zero_grad()
            l.backward()
            train_pro.step()
        with t.no_grad():
            l=loss(net(x),y)
            print(f'{epoch+1},{float(l)}')
            Llist.append(float(l))
        with t.no_grad():
            net.eval()
            total=0.0
            Rtotal=0.0
            for x,y in tetDown:
                y_=net(x)
                _,pre=t.max(y_,dim=1)
                total+=y.size(0)
                Rtotal+=(pre==y).sum().item()
                Rl=Rtotal/total
        #if (epoch+1)%5==0 or epoch==0:
            Rlist.append(Rl*100)
            print(f'{Rl*100}%')
    return Rlist,Llist

train_loader,test_loader=get_data(bath_size)
net,Loss,train_pro=get_model()
rlist,Llist=train_eval(train_num,train_loader,test_loader,net,Loss,train_pro)
y1=rlist
y2=Llist
x1=t.arange(1,len(y1)+1,1)
x2=t.arange(1,len(y2)+1,1)
get_plt(x1,y1,x2,y2)
