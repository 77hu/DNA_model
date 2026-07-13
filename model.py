import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_size=2):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(pool_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.gelu(x)
        x = self.pool(x)
        return x

class GeneExpressionModel(nn.Module):
    def __init__(self, num_classes=3, seq_len=5000):
        super(GeneExpressionModel, self).__init__()
        
        # Stem: Initial convolution
        # Input: (B, 4, 5000)
        self.stem = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2)  # -> (B, 64, 2500)
        )
        
        # Conv Tower: Extract local features and downsample
        # Total downsampling: 2 (stem) * 2 * 2 * 1 = 8
        self.tower = nn.Sequential(
            ConvBlock(64, 128, kernel_size=5, pool_size=2),   # -> (B, 128, 1250)
            ConvBlock(128, 192, kernel_size=5, pool_size=2),  # -> (B, 192, 625)
            ConvBlock(192, 256, kernel_size=5, pool_size=1)   # -> (B, 256, 625) (No pooling)
        )
        
        # Transformer: Capture long-range interactions
        # Input to transformer needs to be (B, SeqLen, Dim) -> (B, 625, 256)
        # So we need to permute conv output (B, Dim, SeqLen)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, 
            nhead=4, 
            dim_feedforward=625, 
            dropout=0.2, 
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # Classification Head
        self.head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x, return_embedding=False):
        # x: (B, 4, L)
        
        x = self.stem(x)
        x = self.tower(x)
        # x is now (B, C, L_new) -> (B, 256, 281)
        
        # Prepare for transformer: (B, L, C)
        x = x.permute(0, 2, 1) # -> (B, 281, 256)
        
        x = self.transformer(x) # -> (B, 281, 256)
        
        if return_embedding:
            return x

        # Global Average Pooling
        x = torch.mean(x, dim=1) # -> (B, 256)
        
        logits = self.head(x) # -> (B, num_classes)
        
        return logits

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test model
    model = GeneExpressionModel()
    dummy_input = torch.randn(4, 4, 5000)
    output = model(dummy_input)
    print(f"Model output shape: {output.shape}")
    print(f"Total parameters: {model.get_parameter_count():,}")
    
    if torch.cuda.is_available():
        model = model.cuda()
        dummy_input = dummy_input.cuda()
        output = model(dummy_input)
        print("CUDA forward pass successful")
