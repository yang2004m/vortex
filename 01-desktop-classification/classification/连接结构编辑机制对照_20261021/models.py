import torch
from torch import nn
from torch.nn import functional as F


class Bag(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(12,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(192,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,batch):
        h=self.encoder(batch['nodes'])
        pooled=torch.cat((h.mean(1),h.amax(1)),dim=-1)
        logits=self.head(torch.cat((h,pooled[:,None].expand(-1,48,-1)),dim=-1)).squeeze(-1)
        return logits.reshape(-1,24,2).amax(-1)


class GNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(12,64),nn.ReLU())
        self.messages=nn.ModuleList([nn.Sequential(nn.Linear(134,64),nn.ReLU(),nn.Linear(64,64)) for _ in range(3)])
        self.updates=nn.ModuleList([nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.ReLU()) for _ in range(3)])
        self.head=nn.Linear(64,1)
    def forward(self,batch):
        h=self.encoder(batch['nodes'])
        index=batch['neighbors'];mask=batch['edge_mask']
        b=torch.arange(len(h),device=h.device)[:,None,None]
        for message,update in zip(self.messages,self.updates):
            near=h[b,index]
            mine=h[:,:,None,:].expand(-1,-1,2,-1)
            msg=message(torch.cat((mine,near,batch['edges']),dim=-1))*mask[:,:,:,None]
            mean=msg.sum(2)/mask.sum(2).clamp_min(1)[:,:,None]
            h=update(torch.cat((h,mean),dim=-1))
        return self.head(h).squeeze(-1).reshape(-1,24,2).amax(-1)


class PathMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.path=nn.Sequential(nn.Linear(70,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,batch):
        logits=self.path(batch['path_flat']).squeeze(-1).amax(-1)
        return logits.reshape(-1,24,2).amax(-1)


def make_model(arm,seed):
    torch.manual_seed(seed)
    if arm=='A_bag': return Bag()
    if arm=='B_gnn': return GNN()
    return PathMLP()


def objective(logits,labels,affected,arm,wrong=None):
    # logits/labels: Gx2x24, one counterfactual pair per group.
    image=logits.amax(-1)
    image_y=labels.amax(-1)
    node_loss=F.binary_cross_entropy_with_logits(logits,labels,pos_weight=logits.new_tensor(2.))
    image_loss=F.binary_cross_entropy_with_logits(image,image_y,pos_weight=logits.new_tensor(1/3))
    base=node_loss+.25*image_loss
    flip=logits.sum()*0;keep=flip
    if arm in ('D_local_edit','F_wrong_edit'):
        mask=affected if arm=='D_local_edit' else wrong
        flip=(F.softplus(1-(logits[:,0]-logits[:,1]))*mask).sum()/mask.sum().clamp_min(1)
        stable=1-mask
        keep=(((logits[:,0].sigmoid()-logits[:,1].sigmoid())**2)*stable).sum()/stable.sum().clamp_min(1)
    elif arm=='E_global_edit':
        changed=(image_y[:,0]-image_y[:,1]>.5).to(logits.dtype)
        flip=(F.softplus(1-(image[:,0]-image[:,1]))*changed).mean()
        keep=((image[:,0].sigmoid()-image[:,1].sigmoid())**2*(1-changed)).mean()
    total=base+.1*(flip+keep)
    return total,dict(node=node_loss,image=image_loss,flip=flip,keep=keep,base=base)
