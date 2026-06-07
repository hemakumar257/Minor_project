import torch
import torch.nn as nn
import torch.nn.functional as F

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5, device='cuda'):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
        self.device = device
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=-1)

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        """
        z_i, z_j: Output of projection head (batch_size, projection_dim)
        """
        batch_size = z_i.shape[0]
        N = 2 * batch_size
        
        # L2 Normalize
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        z = torch.cat((z_i, z_j), dim=0) # (2N, D)
        
        # Similarity matrix
        sim = torch.matmul(z, z.T) / self.temperature # (2N, 2N)
        
        # Positives
        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)
        
        # Cat positives
        positives = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        
        # Negatives
        mask = self.mask_correlated_samples(batch_size).to(self.device)
        negatives = sim[mask].reshape(N, -1)
        
        # Targets (0 because positive is at index 0)
        labels = torch.zeros(N).to(self.device).long()
        logits = torch.cat((positives, negatives), dim=1)
        
        loss = self.criterion(logits, labels)
        return loss / N

if __name__ == "__main__":
    t_i = torch.randn(8, 128)
    t_j = torch.randn(8, 128)
    loss_fn = NTXentLoss(device='cpu')
    loss = loss_fn(t_i, t_j)
    print(f"Test Loss: {loss.item()}")
