import torch
import torch.nn as nn
import numpy as np
import random as rand
from torchmil.models.mil_model import MILModel

from torchmil.nn.utils import get_feat_dim
from torchmil.nn.attention.attention_pool import AttentionPool
class mydesign(MILModel):
    def __init__(
        self,
        in_shape: tuple = None,
        lambda_semantic: float = 0.5,
        lambda_diversity: float = 0.05,
        k: int = 5,
        masking_p: float = 0.5,
        multi_branch_attention_m: int = 5,
        att_dim: int = 128,
        feat_ext: torch.nn.Module = torch.nn.Identity(),
        criterion: torch.nn.Module = torch.nn.BCEWithLogitsLoss(),
        
        
    ) -> None:
        super(mydesign, self).__init__()
        
        self.criterion = criterion
        self.feat_ext = feat_ext
        feat_dim = get_feat_dim(feat_ext, in_shape)
        self.att_dim = att_dim
        self.m = multi_branch_attention_m
        self.masking_p = masking_p
        self.top_k = k
        
        self.pattern_loss = nn.BCEWithLogitsLoss()
        
        #Max pooling
        self.max_pool = nn.ModuleList([nn.Linear(feat_dim, 1) for _ in range(self.m)])
        
        self.norm = nn.LayerNorm(feat_dim)
        
        #Classifiers

        self.bag_classifier = nn.Linear(feat_dim+1, 1)
        self.pattern_classifier = nn.Linear(feat_dim, 1)
        
        #weights
        self.lambda_semantic = lambda_semantic
        self.lambda_diversity = lambda_diversity
        
        
        self.q_proj = nn.ModuleList([nn.Linear(feat_dim, att_dim) for _ in range(self.m)])
        self.k_proj = nn.ModuleList([nn.Linear(feat_dim, att_dim) for _ in range(self.m)])
     
        
    #Calculate diversity loss among patterns
    def diversity_loss(self, patterns: list[torch.Tensor]) -> torch.Tensor:
        loss = 0
        m = self.m
        for i in range(m):
            for j in range(i + 1, m):
                loss += torch.cosine_similarity(patterns[i], patterns[j], dim=1).mean()
        return torch.relu(loss / (m * (m - 1) / 2 ))
    def semantic_loss(self, pattern_logits: list[torch.Tensor], Y: torch.Tensor, B: int) -> torch.Tensor:
        logits = torch.stack(pattern_logits, dim=1).squeeze(-1)  # (B, m)
        target = Y.view(B, 1).float().expand(B, self.m)
        return self.pattern_loss(logits, target)
        
    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor = None,
        return_att: bool = False,
        return_inst_pred: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        if mask is not None:
            mask = mask.bool()
            
        X = self.feat_ext(X)
        X = self.norm(X)
        B, N, D = X.shape
        
        

        patterns = []
        all_top_x = [] 
        pattern_logits = []

        
        for i in range(self.m):
            pool_scores = self.max_pool[i](X).squeeze(-1)      
            top_idx     = torch.argmax(pool_scores, dim=1)
            max_score   = torch.max(pool_scores, dim=1).values
            top_feat    = X[torch.arange(B), top_idx].unsqueeze(1)      

            all_top_x.append(max_score)
            
            q = self.q_proj[i](top_feat)
            k = self.k_proj[i](X)
            
            
            att = torch.matmul(q, k.transpose(-2, -1)) / (self.att_dim ** 0.5)
            
            
            if(self.training):
                #scores = att.clone()         
                
                k_eff = min(self.top_k, N)
                topk_idx = torch.topk(att, k=k_eff, dim=-1).indices

                
                mask_decision = (torch.rand(B, 1,1, device=X.device) < self.masking_p)
                                
                mask_tensor = torch.zeros_like(att)
                mask_tensor.scatter_(-1, topk_idx, -1e9)

                mask_tensor = mask_tensor * mask_decision

                att = att + mask_tensor
            
            if mask is not None:
                att = att.masked_fill(mask[:, None, :] == 0, -1e4)

            att = torch.softmax(att, dim=-1)
            att_weights = att.mean(dim=1).squeeze(1)
            patterns.append(att_weights)
            
            z = torch.sum(att_weights.unsqueeze(-1) * X, dim=1)  # (B, D) — weighted pool
            pattern_logits.append(self.pattern_classifier(z))     # consistent with bag path
            
        anchor = torch.stack(all_top_x, dim=1).mean(dim=1)
        mean_att = torch.stack(patterns, dim=1).mean(dim=1)     

        # normalize
        mean_att = mean_att / (mean_att.sum(dim=1, keepdim=True) + 1e-8)

        # weighted pooling
        z_bag = torch.sum(mean_att.unsqueeze(-1) * X, dim=1) 
        #bag_feature = torch.cat([z_bag, anchor.unsqueeze(1)], dim=1)
        bag_feature = torch.cat([z_bag, anchor.unsqueeze(-1)], dim=1)
        y = self.bag_classifier(bag_feature).squeeze(dim=-1)
        
        return y, pattern_logits, patterns
    def compute_loss(
        self, X: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor = None
    ) -> tuple[torch.Tensor, dict]:
        Y_pred, patern_logits, patterns= self.forward(X, mask=mask, return_att=False, return_inst_pred=False)
        semantic_loss = self.semantic_loss(patern_logits,Y,X.shape[0])
        diversity_loss = self.diversity_loss(patterns)
        bag_loss = self.criterion(Y_pred.view_as(Y).float(), Y.float())
        total_loss = (
            bag_loss + 
            self.lambda_semantic * semantic_loss + 
            self.lambda_diversity * diversity_loss
        )
        
        return Y_pred, {
            "loss": total_loss,
            "bag_loss": bag_loss,
            "semantic_loss": self.lambda_semantic * semantic_loss,
            "div_loss": self.lambda_diversity * diversity_loss,
        }
        
    def predict(
        self, X: torch.Tensor, mask: torch.Tensor = None, return_inst_pred: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Y_pred, _ , _ = self.forward(X, mask=mask, return_att=False, return_inst_pred=return_inst_pred)
        return Y_pred