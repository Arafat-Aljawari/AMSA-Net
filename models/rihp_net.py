import torch
import torch.nn as nn
import torch.nn.functional as F

class RCSF(nn.Module):
    def __init__(self, in_bands, embed_dim, use_freq_domain=False):
        super().__init__()
        self.use_freq_domain = use_freq_domain
        self.in_bands = in_bands
        self.embed_dim = embed_dim
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.spectral_conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool1d(in_bands)
        )
        self.rot_code_gen = nn.Sequential(
            nn.Linear(64 * in_bands, embed_dim), 
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )

        self.spectral_transformer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, in_bands * 2) # Predicts 2 params (scale, bias) per band
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, # Change d_model to 64 to match the output channels of spectral_conv
            nhead=4, 
            dim_feedforward=64 * 4, # Update dim_feedforward as well
            batch_first=True
        )
        self.spectral_transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.project = nn.Linear(in_bands, embed_dim)

    def forward(self, x):
        b, c, h, w = x.shape
        pooled = self.pool(x).view(b, 1, c) # (B, 1, C)

        spectral_features = self.spectral_conv(pooled) # (B, 64, C)

        rot_code = self.rot_code_gen(spectral_features.view(b, -1))

        transform_params = self.spectral_transformer(rot_code) # (B, C * 2)
        scale = transform_params[:, :c].unsqueeze(-1).unsqueeze(-1) # (B, C, 1, 1)
        bias = transform_params[:, c:].unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        
        transformed_x = x * scale + bias
        
        attn_input = spectral_features.permute(0, 2, 1) # (B, C, 64)
        attn_out = self.spectral_transformer_encoder(attn_input) # (B, C, 64)
        
        fused_features = transformed_x.mean(dim=[2, 3]) # (B, C)
        fused_features = fused_features + attn_out.mean(dim=2) # (B, C)
        
        fused = self.project(fused_features) # (B, embed_dim)
        
        return transformed_x, fused, rot_code


class BiDirectionalRotationGating(nn.Module):
    """
    h_rot = sig(MLP_r(r)) ⊙ h  +  sig(MLP_h(h)) ⊙ r
    Shapes: h, r ∈ R^D
    """
    def __init__(self, dim):
        super().__init__()
        self.mlp_r = nn.Sequential(
            nn.Linear(dim, dim//2), nn.ReLU(inplace=True), nn.Linear(dim//2, dim), nn.Sigmoid()
        )
        self.mlp_h = nn.Sequential(
            nn.Linear(dim, dim//2), nn.ReLU(inplace=True), nn.Linear(dim//2, dim), nn.Sigmoid()
        )

    def forward(self, h, r):
        gr = self.mlp_r(r)
        gh = self.mlp_h(h)
        return gr * h + gh * r


class SpectralSqueeze2D(nn.Module):
    """Reduce spectral channels to few 2D channels for the spatial equivariant block."""
    def __init__(self, in_ch, out_ch=8):
        super().__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):  # x: (B, C, H, W)
        return self.squeeze(x)


class E2CNNHarmonicHead(nn.Module):
    """
    E2CNN backbone → regular reps (no group pooling) → fiberwise RFFT (orientation axis)
    → magnitude (invariant) → harmonic weighting conditioned by rot_code → embed_dim.
    Assumes the last feature FieldType is a pure stack of regular reps (so channels = nfields * N).
    """
    def __init__(self, in_ch_2d=8, base_ch=32, embed_dim=128, N=8):
        super().__init__()
        self.N = N
        self.embed_dim = embed_dim

        try:
            from e2cnn import gspaces, nn as e2nn
        except Exception as e:
            raise RuntimeError("E2CNN is required for E2CNNHarmonicHead. Install with `pip install e2cnn`.") from e

        self.gspaces = gspaces
        self.e2nn = e2nn
        self.r2_act = gspaces.Rot2dOnR2(N)

        in_type  = e2nn.FieldType(self.r2_act, in_ch_2d * [self.r2_act.trivial_repr])
        reg1     = e2nn.FieldType(self.r2_act, base_ch   * [self.r2_act.regular_repr])
        reg2     = e2nn.FieldType(self.r2_act, (2*base_ch) * [self.r2_act.regular_repr])

        self.lift  = e2nn.R2Conv(in_type, reg1, kernel_size=5, padding=2, bias=False)
        self.bn1   = e2nn.InnerBatchNorm(reg1)
        self.act1  = e2nn.ReLU(reg1, inplace=True)  # ok in practice; for strictness you can switch to gated NL.

        self.conv2 = e2nn.R2Conv(reg1, reg2, kernel_size=3, padding=1, bias=False)
        self.bn2   = e2nn.InnerBatchNorm(reg2)
        self.act2  = e2nn.ReLU(reg2, inplace=True)

        self.out_type = reg2  # pure regular reps; channel dim = nfields * N

        self.M = self.N // 2 + 1

        self.head_main = nn.Sequential(
            nn.Linear((2*base_ch) * self.M, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim)
        )
        self.head_res  = nn.Linear(2*base_ch, embed_dim)

        self.harm_gate = nn.Sequential(
            nn.Linear(embed_dim, max(32, self.M)), nn.ReLU(inplace=True),
            nn.Linear(max(32, self.M), self.M)
        )

    def forward(self, x2d, rot_code):
        x = self.e2nn.GeometricTensor(x2d, self.lift.in_type)
        x = self.lift(x); x = self.bn1(x); x = self.act1(x)
        x = self.conv2(x); x = self.bn2(x); x = self.act2(x)

        t = x.tensor
        B, Ctot, H, W = t.shape
        assert Ctot % self.N == 0, "Output channels must be multiple of N (regular reps)."
        nfields = Ctot // self.N

        t = t.view(B, nfields, self.N, H, W)

        t_gap = t.mean(dim=[3, 4])

        t_fft = torch.fft.rfft(t_gap, dim=2)
        t_mag = torch.abs(t_fft)  # invariant magnitudes

        w = self.harm_gate(rot_code)          # (B, M)
        w = torch.softmax(w, dim=1)           # (B, M)

        t_w = (t_mag * w.unsqueeze(1)).sum(dim=2)

        z_main = self.head_main(t_mag.reshape(B, nfields * self.M))
        z_res  = self.head_res(t_w)
        return z_main + z_res   # (B, embed_dim)


class FinalClassifier(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64), # New layer
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.fc(x)


class RIHPNet(nn.Module):
    """
    V4 = RCSF (spectral) + SpectralSqueeze2D + E2CNNHarmonicHead (spatial, invariant & informative)
       + BiDirectionalRotationGating + FinalClassifier
    """
    def __init__(self, num_bands, num_classes, embed_dim=128, in2d_ch=8, Nrot=8, base_ch=32):
        super().__init__()
        self.rcsf = RCSF(num_bands, embed_dim, use_freq_domain=False)
        self.squeeze2d = SpectralSqueeze2D(in_ch=num_bands, out_ch=in2d_ch)
        self.e2_harm = E2CNNHarmonicHead(in_ch_2d=in2d_ch, base_ch=base_ch,
                                         embed_dim=embed_dim, N=Nrot)
        self.rot_gate = BiDirectionalRotationGating(dim=embed_dim)
        self.classifier = FinalClassifier(in_dim=embed_dim, num_classes=num_classes)

    def forward(self, x):
        _, z_rcsf, rot_code = self.rcsf(x)          # (B, D), (B, D)
        x2d = self.squeeze2d(x)                     # (B, in2d_ch, H, W)
        z_spat = self.e2_harm(x2d, rot_code)        # (B, D) invariant via harmonic fiber pooling
        h = z_rcsf + z_spat
        h_rot = self.rot_gate(h, rot_code)
        return self.classifier(h_rot)
