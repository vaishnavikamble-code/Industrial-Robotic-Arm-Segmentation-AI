
import torch
import torch.nn as nn


# ==========================================
# 1. CONVOLUTION BLOCK
# ==========================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


# ==========================================
# 2. CUSTOM CNN - U-NET
# ==========================================

class CustomCNN(nn.Module):

    def __init__(self, in_channels=3, out_channels=1):

        super().__init__()

        # Encoder
        self.encoder1 = ConvBlock(in_channels, 32)
        self.encoder2 = ConvBlock(32, 64)
        self.encoder3 = ConvBlock(64, 128)
        self.encoder4 = ConvBlock(128, 256)

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Bottleneck
        self.bottleneck = ConvBlock(256, 512)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(
            512, 256, kernel_size=2, stride=2
        )
        self.decoder4 = ConvBlock(512, 256)

        self.upconv3 = nn.ConvTranspose2d(
            256, 128, kernel_size=2, stride=2
        )
        self.decoder3 = ConvBlock(256, 128)

        self.upconv2 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.decoder2 = ConvBlock(128, 64)

        self.upconv1 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.decoder1 = ConvBlock(64, 32)

        # Final segmentation layer
        self.final_conv = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        e4 = self.encoder4(
            self.pool(e3)
        )

        # Bottleneck
        b = self.bottleneck(
            self.pool(e4)
        )

        # Decoder
        d4 = self.upconv4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.decoder4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.decoder3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.decoder2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.decoder1(d1)

        # Raw logits; sigmoid is applied during inference
        output = self.final_conv(d1)

        return output


# ==========================================
# 3. MODEL TEST
# ==========================================

if __name__ == "__main__":

    model = CustomCNN()

    sample_input = torch.randn(
        1, 3, 256, 256
    )

    with torch.no_grad():

        output = model(sample_input)

    print("Custom CNN model created successfully!")

    print("Input shape:", sample_input.shape)

    print("Output shape:", output.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Total parameters:", total_parameters)
