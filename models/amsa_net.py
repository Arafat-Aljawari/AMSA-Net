import tensorflow as tf
from tensorflow.keras import layers, Model

def resize_3d_tensor(tensor, target_h, target_w):
    """
    Resizes a 5D tensor (B, d, h, w, c) to target height and width.
    The tensor is reshaped into 4D (B*d, h, w, c), resized using bilinear interpolation,
    and then reshaped back to 5D.
    """
    shape = tf.shape(tensor)
    B, d = shape[0], shape[1]
    # Convert to 4D tensor
    tensor_reshaped = tf.reshape(tensor, (-1, tensor.shape[2], tensor.shape[3], tensor.shape[4]))
    tensor_resized = tf.image.resize(tensor_reshaped, size=(target_h, target_w), method='bilinear')
    # Reshape back to 5D
    return tf.reshape(tensor_resized, (B, d, target_h, target_w, tensor.shape[4]))

# Helper function for the Lambda layer that resizes the skip connection.
@tf.keras.utils.register_keras_serializable(package="AMSA")
def resize_skip_func(inputs):
    """
    Wrapper function for the Lambda layer to resize a skip connection tensor.
    """
    skip, target = inputs
    target_shape = tf.shape(target)
    target_h = target_shape[2]
    target_w = target_shape[3]
    return resize_3d_tensor(skip, target_h, target_w)

# ---------------------------
# Improved Adaptive Multi-Scale Attention Block
# ---------------------------
@tf.keras.utils.register_keras_serializable(package="AMSA")
class Dynamic_Spectrum_Aware_Attention_Block(layers.Layer):
    """
    A custom Keras layer that implements a dynamic multi-scale attention mechanism.
    It combines global, local, and patch-based features using a dynamic gating network.
    """
    def __init__(self, num_heads, key_dim, mlp_dim, dropout_rate=0.1, patch_size=2, **kwargs):
        super(Dynamic_Spectrum_Aware_Attention_Block, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout_rate
        self.patch_size = patch_size

        # Global branch: multi-head self-attention
        self.global_mha = layers.MultiHeadAttention(
            num_heads=self.num_heads, key_dim=self.key_dim, dropout=self.dropout_rate
        )
        # Local branch: depthwise convolution to capture local context efficiently
        self.conv_local = layers.DepthwiseConv2D(kernel_size=3, padding='same')

        # Patch branch: multi-head self-attention applied within non-overlapping patches
        self.patch_mha = layers.MultiHeadAttention(
            num_heads=self.num_heads, key_dim=self.key_dim, dropout=self.dropout_rate
        )

        # Dynamic gating network to learn how to combine the three branches
        self.gate_conv = layers.Conv3D(filters=3, kernel_size=(1, 3, 3), padding='same', activation=None)

        # Dropout layers
        self.dropout_global = layers.Dropout(self.dropout_rate)
        self.dropout_local = layers.Dropout(self.dropout_rate)
        self.dropout_patch = layers.Dropout(self.dropout_rate)

        # Second normalization and MLP for the residual connection
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = tf.keras.Sequential([
            layers.Dense(self.mlp_dim, activation=tf.nn.gelu),
            layers.Dropout(self.dropout_rate),
            layers.Dense(self.key_dim)
        ])

        # Learnable scaling factor for the residual connection
        self.gamma = self.add_weight(name="gamma", shape=(1,), initializer="zeros", trainable=True)

    def get_config(self):
        """Ensures the layer can be saved and loaded properly."""
        config = super(Dynamic_Spectrum_Aware_Attention_Block, self).get_config()
        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "mlp_dim": self.mlp_dim,
            "dropout_rate": self.dropout_rate,
            "patch_size": self.patch_size
        })
        return config

    def patch_attention(self, x):
        """
        Applies self-attention within non-overlapping patches on a 2D feature map.
        Input x: Tensor of shape (B, H, W, C)
        Returns a tensor of the same shape.
        """
        shape = tf.shape(x)
        B, H, W = shape[0], shape[1], shape[2]
        C = x.shape[-1]
        patch_size = self.patch_size

        # Compute required padding so H and W are divisible by patch_size
        pad_H = (patch_size - (H % patch_size)) % patch_size
        pad_W = (patch_size - (W % patch_size)) % patch_size
        x_padded = tf.pad(x, paddings=[[0, 0], [0, pad_H], [0, pad_W], [0, 0]])
        H_padded = H + pad_H
        W_padded = W + pad_W

        new_H = tf.math.floordiv(H_padded, patch_size)
        new_W = tf.math.floordiv(W_padded, patch_size)

        # Reshape into patches: (B, new_H, patch_size, new_W, patch_size, C)
        x_patches = tf.reshape(x_padded, (B, new_H, patch_size, new_W, patch_size, C))
        x_patches = tf.transpose(x_patches, perm=[0, 1, 3, 2, 4, 5])
        patches_seq = tf.reshape(x_patches, (-1, patch_size * patch_size, C))

        # Apply self-attention within each patch
        patches_attn = self.patch_mha(patches_seq, patches_seq)

        # Reshape back to (B, new_H, new_W, patch_size, patch_size, C)
        patches_attn = tf.reshape(patches_attn, (B, new_H, new_W, patch_size, patch_size, C))
        patches_attn = tf.transpose(patches_attn, perm=[0, 1, 3, 2, 4, 5])

        # Reshape to (B, H_padded, W_padded, C) and remove extra padding
        output_padded = tf.reshape(patches_attn, (B, H_padded, W_padded, C))
        output = output_padded[:, :H, :W, :]
        return output

    def call(self, inputs):
        # Input shape: (B, d, h, w, c)
        shape = tf.shape(inputs)
        B, d, h, w = shape[0], shape[1], shape[2], shape[3]
        c = inputs.shape[-1]

        # ----- Global Branch -----
        # Reshape to 2D tensor for multi-head attention
        seq_len = d * h * w
        x_global = tf.reshape(inputs, (B, seq_len, c))
        global_out = self.global_mha(x_global, x_global)
        global_out = tf.reshape(global_out, (B, d, h, w, c))
        global_out = self.dropout_global(global_out)

        # ----- Local Branch -----
        # Reshape to 4D tensor for depthwise convolution
        x_local = tf.reshape(inputs, (B * d, h, w, c))
        local_out = self.conv_local(x_local)
        local_out = tf.reshape(local_out, (B, d, h, w, c))
        local_out = self.dropout_local(local_out)

        # ----- Patch Branch -----
        # Reshape to 4D tensor for patch attention
        x_patch = tf.reshape(inputs, (B * d, h, w, c))
        patch_out = self.patch_attention(x_patch)
        patch_out = tf.reshape(patch_out, (B, d, h, w, c))
        patch_out = self.dropout_patch(patch_out)

        # ----- Dynamic Gating -----
        # Predict 3 gates (one for each branch) and apply softmax
        gate = self.gate_conv(inputs)
        gate = tf.nn.softmax(gate, axis=-1)
        gate_global, gate_local, gate_patch = tf.split(gate, num_or_size_splits=3, axis=-1)

        # Fuse branch outputs using the adaptive gating weights.
        fused = gate_global * global_out + gate_local * local_out + gate_patch * patch_out

        # Apply the learnable scaling factor before the residual connection.
        x = inputs + self.gamma * fused

        # ----- MLP and Second Residual -----
        # Add a second residual connection with an MLP for feature refinement
        y = self.norm2(x)
        y = self.mlp(y)
        return x + y

# ---------------------------
# Improved Net Model using the Adaptive_Multiscale_Attention_Net Block
# ---------------------------
def Adaptive_Multiscale_Attention_Net(WS, k, num_classes, num_heads=4, mlp_dim=128, num_layers=2, dropout_rate=0.3):
    """
    Constructs the Adaptive Multiscale Attention Network (AMANet).

    Args:
        WS (int): The spatial window size.
        k (int): The number of spectral bands.
        num_classes (int): The number of classification classes.
        num_heads (int): Number of attention heads.
        mlp_dim (int): Dimension of the MLP layer in the attention block.
        num_layers (int): Number of encoder/decoder layers.
        dropout_rate (float): Dropout rate.

    Returns:
        keras.Model: The compiled AMANet model.
    """
    # Input shape: (WS, WS, k, 1) where WS can change (e.g., WS=2)
    input_shape = (WS, WS, k, 1)
    inputs = layers.Input(shape=input_shape)
    
    # Initial 3D convolution to extract spatial-spectral features.
    x = layers.Conv3D(filters=32, kernel_size=(3, 3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(pool_size=(1, 2, 2), padding='same')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Encoder path
    encoder_outputs = []
    for _ in range(num_layers):
        x = layers.Conv3D(filters=32, kernel_size=(3, 3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        encoder_outputs.append(x) # Save the output for the skip connection
        # Pool only if spatial dimensions allow
        if x.shape[2] is not None and x.shape[3] is not None and x.shape[2] > 1 and x.shape[3] > 1:
            x = layers.MaxPooling3D(pool_size=(1, 2, 2), padding='same')(x)
    
    # Bottleneck: Apply the improved adaptive multi-scale attention block
    x = Dynamic_Spectrum_Aware_Attention_Block(
        num_heads=num_heads, key_dim=32, mlp_dim=mlp_dim, 
        dropout_rate=dropout_rate, patch_size=2
    )(x)
    
    # Decoder path: upsample and concatenate encoder outputs 
    for enc_output in reversed(encoder_outputs):
        x = layers.UpSampling3D(size=(1, 2, 2))(x)
        
        # If spatial dimensions don't match, resize the skip connection.
        if (x.shape[2] != enc_output.shape[2]) or (x.shape[3] != enc_output.shape[3]):
            enc_output = layers.Lambda(resize_skip_func)([enc_output, x])
        
        x = layers.Concatenate()([x, enc_output])
        x = layers.Conv3D(filters=32, kernel_size=(3, 3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
    
    # Global pooling and classification head
    x = layers.GlobalAveragePooling3D()(x)
    x = layers.Dense(mlp_dim, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    # Output layer with softmax activation
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    
    return Model(inputs=inputs, outputs=outputs, name='Adaptive_Multiscale_Attention_Net')

AMSA_Net = Adaptive_Multiscale_Attention_Net
