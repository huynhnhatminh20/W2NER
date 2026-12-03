import torch
from torch import nn


class RelationClassifier(nn.Module):
    def __init__(self, word_dim, grid_dim, classes=7, biaffine_dim=512, mlp_dim=384, dropout=.33):
        super().__init__()
        def projection(inp, out):
            return nn.Sequential(nn.Dropout(dropout), nn.Linear(inp, out), nn.GELU(), nn.Dropout(dropout))
        self.subject = projection(word_dim, biaffine_dim)
        self.object = projection(word_dim, biaffine_dim)
        self.bilinear = nn.Parameter(torch.empty(classes, biaffine_dim, biaffine_dim))
        nn.init.xavier_normal_(self.bilinear)
        self.affine_subject = nn.Linear(biaffine_dim, classes, bias=False)
        self.affine_object = nn.Linear(biaffine_dim, classes)
        self.grid_head = nn.Sequential(projection(grid_dim, mlp_dim), nn.Linear(mlp_dim, classes))

    def forward(self, words, grid):
        subject, obj = self.subject(words), self.object(words)
        bilinear = torch.einsum('bih,rhk,bjk->bijr', subject, self.bilinear, obj)
        affine = self.affine_subject(subject)[:, :, None] + self.affine_object(obj)[:, None, :]
        return bilinear + affine + self.grid_head(grid)
