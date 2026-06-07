import torch
import torch.nn as nn
from model import HybridPPGEncoder

class MultiTaskPPGModel(nn.Module):
    def __init__(self, encoder, feature_dim=256, num_activity_classes=8):
        super(MultiTaskPPGModel, self).__init__()
        self.encoder = encoder
        
        # Regression heads
        self.sbp_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        self.dbp_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # Classification heads
        self.stress_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1) # Binary classification
        )
        self.activity_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_activity_classes)
        )

    def forward(self, x):
        features = self.encoder(x)
        
        sbp = self.sbp_head(features)
        dbp = self.dbp_head(features)
        stress = self.stress_head(features)
        activity = self.activity_head(features)
        
        return {
            'sbp': sbp.squeeze(-1),
            'dbp': dbp.squeeze(-1),
            'stress': stress.squeeze(-1),
            'activity': activity
        }

def load_pretrained_multitask_model(pretrained_path='models/pretrained_encoder.pt', freeze_encoder=True):
    encoder = HybridPPGEncoder()
    try:
        state_dict = torch.load(pretrained_path, map_location='cpu')
        # Filter out SimCLR projection head if present
        encoder_state = {k.replace('encoder.', ''): v for k, v in state_dict.items() if 'projector' not in k}
        encoder.load_state_dict(encoder_state, strict=False)
        print(f"Pretrained encoder loaded from {pretrained_path}")
    except Exception as e:
        print(f"Could not load pretrained encoder: {e}. Using random initialization.")
        
    if freeze_encoder:
        for param in encoder.parameters():
            param.requires_grad = False
            
    model = MultiTaskPPGModel(encoder)
    return model
