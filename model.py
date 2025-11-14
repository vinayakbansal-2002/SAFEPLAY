import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import mc3_18 

class BasicBlock(nn.Module):
    """
    ResNet Basic Block (used in ResNet-18 and ResNet-34).
    """
    expansion = 1  # Output channel multiplier

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample  

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = F.relu(out)
        return out


class ResNet18(nn.Module):
    """
    ResNet-18 Model.
    """
    def __init__(self, input_channels=1):
        super(ResNet18, self).__init__()
        self.in_channels = 64

        # Initial convolutional layer
        self.conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

        # Fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling
        self.fc = nn.Linear(512 * BasicBlock.expansion, 256)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        """
        Create a ResNet layer made of 'blocks' BasicBlocks.
        """
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels, out_channels * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # ResNet layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global Average Pooling and Fully Connected
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


class Cross_Attention(nn.Module):
    def __init__(self, video_model, audio_model,num_classes, embed_dim=256):
        super(Cross_Attention, self).__init__()
        self.video_model = video_model
        self.audio_model = audio_model

        # Both encoders output 256-dim
        self.video_proj = nn.Linear(256, embed_dim)
        self.audio_proj = nn.Linear(256, embed_dim)

        # Key–Query–Value attention projections
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj   = nn.Linear(embed_dim, embed_dim)
        self.value_proj = nn.Linear(embed_dim, embed_dim)

        # Output classifier
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        a, v = x  # a: audio input, v: video input

        # Extract backbone features
        audio_features = self.audio_model(a)   # (B, 256)
        video_features = self.video_model(v)   # (B, 256)

        # Project to common embedding space
        audio_embed = self.audio_proj(audio_features)  # (B, D)
        video_embed = self.video_proj(video_features)  # (B, D)

        # Compute Query (video), Key/Value (audio)
        Q = self.query_proj(video_embed).unsqueeze(1)  # (B, 1, D)
        K = self.key_proj(audio_embed).unsqueeze(1)    # (B, 1, D)
        V = self.value_proj(audio_embed).unsqueeze(1)  # (B, 1, D)

        # Attention
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / (K.size(-1) ** 0.5)  # (B, 1, 1)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.bmm(attn_weights, V).squeeze(1)  # (B, D)

        # Fuse attended audio with video (residual)
        fused = video_embed + attn_output

        # Classification head
        output = self.fc(fused)  # (B, 1)

        return output


video_model = mc3_18(pretrained=True)  # r3d_18 is ResNet-18 3D

video_model.fc = nn.Linear(video_model.fc.in_features, 256)  # Fine-tune last layer

audio_model=ResNet18()


    
model = Cross_Attention(video_model=video_model, audio_model=audio_model,num_classes=1)