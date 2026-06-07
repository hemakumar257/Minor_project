import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=11, stride=2, padding=5):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))

class HybridPPGEncoder(nn.Module):
    def __init__(self, input_channels=1, hidden_dim=256):
        super(HybridPPGEncoder, self).__init__()
        
        # 1. 1D CNN Backbone (64 -> 128 -> 256)
        self.cnn = nn.Sequential(
            CNNBlock(input_channels, 64, kernel_size=15, stride=2, padding=7),
            CNNBlock(64, 128, kernel_size=11, stride=2, padding=5),
            CNNBlock(128, hidden_dim, kernel_size=7, stride=2, padding=3),
        )
        
        # 2. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=8, 
            dim_feedforward=512,
            dropout=0.2,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # 3. Global Pooling
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x: (B, 1, 512)
        x = self.cnn(x) # (B, 256, T_reduced)
        
        # Reshape for transformer: (B, C, T) -> (B, T, C)
        x = x.transpose(1, 2)
        x = self.transformer(x)
        
        # Reshape back for pooling: (B, T, C) -> (B, C, T)
        x = x.transpose(1, 2)
        features = self.avg_pool(x).squeeze(-1) # (B, 256)
        return features

class SimCLRModel(nn.Module):
    """
    SimCLR wrapper with a 2-layer projection head.
    """
    def __init__(self, encoder, feature_dim=256, projection_dim=128):
        super(SimCLRModel, self).__init__()
        self.encoder = encoder
        
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim)
        )

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return h, z

class DownstreamPPGModel(nn.Module):
    """
    Downstream task wrapper.
    """
    def __init__(self, encoder, feature_dim=256, num_tasks=3):
        super(DownstreamPPGModel, self).__init__()
        self.encoder = encoder
        
        # Regression (BP)
        self.bp_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
        # Classification (Stress/Activity)
        self.clf_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 4) # Adjust for specific task
        )

    def forward(self, x, task='regression'):
        features = self.encoder(x)
        if task == 'regression':
            return self.bp_head(features)
        return self.clf_head(features)

class MultiTaskHead(nn.Module):
    """
    Multi-task head with 4 independent tasks:
    - SBP (regression)
    - DBP (regression)
    - Stress (binary classification)
    - Activity (8-class classification)
    """
    def __init__(self, encoder, feature_dim=256):
        super(MultiTaskHead, self).__init__()
        self.encoder = encoder
        
        # SBP head (regression)
        self.sbp_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # DBP head (regression)
        self.dbp_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # Stress head (binary classification)
        self.stress_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)  # Binary classification (output logit)
        )
        
        # Activity head (8-class classification)
        self.activity_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 8)
        )

    def forward(self, x):
        """
        Forward pass through multi-task head.
        
        Args:
            x: Input tensor (B, 1, 512)
        
        Returns:
            sbp: (B, 1) - Systolic BP prediction
            dbp: (B, 1) - Diastolic BP prediction
            stress: (B, 1) - Stress classification logits
            activity: (B, 8) - Activity classification logits
        """
        if len(x.shape) == 3:  # If raw signal is passed, encode it
            features = self.encoder(x)
        else:  # If features are already extracted
            features = x
        
        sbp = self.sbp_head(features)
        dbp = self.dbp_head(features)
        stress = self.stress_head(features)
        activity = self.activity_head(features)
        
        return sbp, dbp, stress, activity

if __name__ == "__main__":
    encoder = HybridPPGEncoder()
    model = SimCLRModel(encoder)
    
    test_input = torch.randn(8, 1, 512)
    h, z = model(test_input)
    
    print(f"Features (h) shape: {h.shape}")
    print(f"Projection (z) shape: {z.shape}")
