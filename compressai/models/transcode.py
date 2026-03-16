
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import GDN, MaskedConv2d

from .utils import conv, deconv, update_registered_buffers

import math
from click import prompt
import torch
import torch.nn as nn
from compressai.models import CompressionModel
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import RSTB, MultistageMaskedConv2d
from timm.models.layers import trunc_normal_
import torch.nn.functional as F
from numpy import ceil
from compressai.layers import (
    AttentionBlock,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)

from .utils import conv, deconv, update_registered_buffers, Demultiplexer, Multiplexer
from collections import OrderedDict

# From Balle's tensorflow compression examples
SCALES_MIN = 0.11
SCALES_MAX = 256
SCALES_LEVELS = 64


class ScaleHyperprior_TIC_Tran(CompressionModel):
    r"""Scale Hyperprior model from J. Balle, D. Minnen, S. Singh, S.J. Hwang,
    N. Johnston: `"Variational Image Compression with a Scale Hyperprior"
    <https://arxiv.org/abs/1802.01436>`_ Int. Conf. on Learning Representations
    (ICLR), 2018.

    Args:
        N (int): Number of channels
        M (int): Number of channels in the expansion layers (last layer of the
            encoder and last layer of the hyperprior decoder)
    """

    def __init__(self, N, M, input_resolution=(256,256), **kwargs):
        super().__init__(entropy_bottleneck_channels=N, **kwargs)

        self.g_a = nn.Sequential(
            conv(3, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, M),
        )

        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        depths = depths[::-1]
        num_heads = num_heads[::-1]

        # self.g_s = nn.Sequential(
        #     deconv(M, N),
        #     GDN(N, inverse=True),
        #     deconv(N, N),
        #     GDN(N, inverse=True),
        #     deconv(N, N),
        #     GDN(N, inverse=True),
        #     deconv(N, 3),
        # )

        self.g_s0 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config=  None
        )
        self.g_s1 = deconv(M, N, kernel_size=3, stride=2)
        self.g_s2 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config=  None
        )
        self.g_s3 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s4 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[4],
                        num_heads=num_heads[4],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= None
        )
        self.g_s5 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s6 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[5],
                        num_heads=num_heads[5],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= None
        )
        self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

        self.h_a = nn.Sequential(
            conv(M, N, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
            conv(N, N),
            nn.ReLU(inplace=True),
            conv(N, N),
        )

        self.h_s = nn.Sequential(
            deconv(N, N),
            nn.ReLU(inplace=True),
            deconv(N, N),
            nn.ReLU(inplace=True),
            conv(N, M, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
        )

        self.gaussian_conditional = GaussianConditional(None)
        self.N = int(N)
        self.M = int(M)

    @property
    def downsampling_factor(self) -> int:
        return 2 ** (4 + 2)

    def g_s(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x, attn = self.g_s0(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        x = self.g_s1(x)
        x, attn = self.g_s2(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_s3(x)
        x, attn = self.g_s4(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_s5(x)
        x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_s7(x)
        return x, attns


    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        y = self.g_a(x)
        z = self.h_a(torch.abs(y))
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales_hat = self.h_s(z_hat)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat)
        # x_hat = self.g_s(y_hat)
        x_hat, _ = self.g_s(y_hat, x_size)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }

    def load_state_dict(self, state_dict, strict=True):
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        super().load_state_dict(state_dict, strict=strict)

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["g_a.0.weight"].size(0)
        M = state_dict["g_a.6.weight"].size(0)
        net = cls(N, M)
        net.load_state_dict(state_dict)
        return net

    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force)
        return updated

    def compress(self, x):
        y = self.g_a(x)
        z = self.h_a(torch.abs(y))

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        scales_hat = self.h_s(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_strings = self.gaussian_conditional.compress(y, indexes)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        scales_hat = self.h_s(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_hat = self.gaussian_conditional.decompress(strings[0], indexes, z_hat.dtype)
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


class TIC_HP_Tran(nn.Module):
    """
    Modified from TIC (Lu et al., "Transformer-based Image Compression," DCC2022.)
    """
    def __init__(self, N=128, M=192, prompt_config=None, input_resolution=(256,256), in_channel=3):
        super().__init__()

        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        if prompt_config is not None:
            architect = prompt_config.ARCHITECT
        else:
            architect = None


        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 

        self.g_a0 = conv(in_channel, N, kernel_size=5, stride=2)
        self.g_a1 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[0],
                        num_heads=num_heads[0],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )
        self.g_a2 = conv(N, N, kernel_size=3, stride=2)
        self.g_a3 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[1],
                        num_heads=num_heads[1],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )
        self.g_a4 = conv(N, N, kernel_size=3, stride=2)
        self.g_a5 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )
        self.g_a6 = conv(N, M, kernel_size=3, stride=2)
        self.g_a7 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )

        self.h_a0 = conv(M, N, kernel_size=3, stride=2)
        self.h_a1 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//32, input_resolution[1]//32),
                         depth=depths[4],
                         num_heads=num_heads[4],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'encoder']) and prompt_config.HYPERPRIOR  else None
        )
        self.h_a2 = conv(N, N, kernel_size=3, stride=2)
        self.h_a3 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//64, input_resolution[1]//64),
                         depth=depths[5],
                         num_heads=num_heads[5],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'encoder']) and prompt_config.HYPERPRIOR else None
        )

        depths = depths[::-1]
        num_heads = num_heads[::-1]
        self.h_s0 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//64, input_resolution[1]//64),
                         depth=depths[0],
                         num_heads=num_heads[0],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'decoder']) and prompt_config.HYPERPRIOR else None
        )
        self.h_s1 = deconv(N, N, kernel_size=3, stride=2)
        self.h_s2 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//32, input_resolution[1]//32),
                         depth=depths[1],
                         num_heads=num_heads[1],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'decoder']) and prompt_config.HYPERPRIOR else None
        )
        self.h_s3 = deconv(N, M*2, kernel_size=3, stride=2)

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)
        

        self.g_s = nn.Sequential(
            deconv(M, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )

        # self.g_s0 = RSTB(dim=M,
        #                 input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
        #                 depth=depths[2],
        #                 num_heads=num_heads[2],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s1 = deconv(M, N, kernel_size=3, stride=2)
        # self.g_s2 = RSTB(dim=N,
        #                 input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
        #                 depth=depths[3],
        #                 num_heads=num_heads[3],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s3 = deconv(N, N, kernel_size=3, stride=2)
        # self.g_s4 = RSTB(dim=N,
        #                 input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
        #                 depth=depths[4],
        #                 num_heads=num_heads[4],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s5 = deconv(N, N, kernel_size=3, stride=2)
        # self.g_s6 = RSTB(dim=N,
        #                 input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
        #                 depth=depths[5],
        #                 num_heads=num_heads[5],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

        self.apply(self._init_weights)   

    def g_a(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = x.shape[2:4]
        x = self.g_a0(x)
        x, attn = self.g_a1(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_a2(x)
        x, attn = self.g_a3(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_a4(x)
        x, attn = self.g_a5(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_a6(x)
        x, attn = self.g_a7(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        return x, attns

    # def g_s(self, x, x_size=None):
    #     attns = []
    #     if x_size is None:
    #         x_size = (x.shape[2]*16, x.shape[3]*16)
    #     x, attn = self.g_s0(x, (x_size[0]//16, x_size[1]//16))
    #     attns.append(attn)
    #     x = self.g_s1(x)
    #     x, attn = self.g_s2(x, (x_size[0]//8, x_size[1]//8))
    #     attns.append(attn)
    #     x = self.g_s3(x)
    #     x, attn = self.g_s4(x, (x_size[0]//4, x_size[1]//4))
    #     attns.append(attn)
    #     x = self.g_s5(x)
    #     x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
    #     attns.append(attn)
    #     x = self.g_s7(x)
    #     return x, attns

    def h_a(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x = self.h_a0(x)
        x, _ = self.h_a1(x, (x_size[0]//32, x_size[1]//32))
        x = self.h_a2(x)
        x, _ = self.h_a3(x, (x_size[0]//64, x_size[1]//64))
        return x

    def h_s(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2]*64, x.shape[3]*64)
        x, _ = self.h_s0(x, (x_size[0]//64, x_size[1]//64))
        x = self.h_s1(x)
        x, _ = self.h_s2(x, (x_size[0]//32, x_size[1]//32))
        x = self.h_s3(x)
        return x

    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        y, attns_a = self.g_a(x, x_size)
        z = self.h_a(y, x_size)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        gaussian_params = self.h_s(z_hat, x_size)
        
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)

        # x_hat, attns_s = self.g_s(y_hat, x_size)
        x_hat = self.g_s(y_hat)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "attn_a": attns_a,
            # "attn_s": attns_s,
            'y_hat': y_hat
        }

    def update(self, scale_table=None, force=False):
        """Updates the entropy bottleneck(s) CDF values.

        Needs to be called once after training to be able to later perform the
        evaluation with an actual entropy coder.

        Args:
            scale_table (bool): (default: None)  
            force (bool): overwrite previous values (default: False)

        Returns:
            updated (bool): True if one of the EntropyBottlenecks was updated.

        """
        if scale_table is None:
            scale_table = get_scale_table()
        self.gaussian_conditional.update_scale_table(scale_table, force=force)

        updated = False
        for m in self.children():
            if not isinstance(m, EntropyBottleneck):
                continue
            rv = m.update(force=force)
            updated |= rv
        return updated

    def load_state_dict(self, state_dict, strict=True):
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        update_registered_buffers(
            self.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
        )
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        super().load_state_dict(state_dict, strict=strict)

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["g_a0.weight"].size(0)
        M = state_dict["g_a6.weight"].size(0)
        net = cls(N, M)
        net.load_state_dict(state_dict)
        return net

    def compress(self, x):
        x_size = (x.shape[2], x.shape[3])
        y, attns_a = self.g_a(x, x_size)
        z = self.h_a(y, x_size)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        gaussian_params = self.h_s(z_hat, x_size)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_strings = self.gaussian_conditional.compress(y, indexes, means=means_hat)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        gaussian_params = self.h_s(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_hat = self.gaussian_conditional.decompress(
            strings[0], indexes, means=means_hat
        )
        x_hat, attns_s = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}

class SFMA(nn.Module):
    def __init__(self, in_dim=128, middle_dim=64,adapt_factor=1):
        super().__init__()
        self.factor = adapt_factor
        self.s_down1 = nn.Conv2d(in_dim, middle_dim, 1, 1, 0)
        self.s_down2 = nn.Conv2d(in_dim, middle_dim, 1, 1, 0)
        self.s_dw = nn.Conv2d(middle_dim, middle_dim, 5, 1, 2, groups=middle_dim)
        self.s_relu = nn.ReLU(inplace=True)
        self.s_up = nn.Conv2d(middle_dim, in_dim, 1, 1, 0)
       
        self.f_down = nn.Conv2d(in_dim, middle_dim, 1, 1, 0)
        self.f_relu1 = nn.ReLU(inplace=True)
        self.f_relu2 = nn.ReLU(inplace=True)
        self.f_up = nn.Conv2d(middle_dim, in_dim, 1, 1, 0)
        self.f_dw = nn.Conv2d(middle_dim, middle_dim, 3, 1, 1, groups=middle_dim)
        self.f_inter = nn.Conv2d(middle_dim, middle_dim, 1, 1, 0)
        self.sg = nn.Sigmoid()
    
    def forward(self, x):
        '''
        input: 
        x: intermediate feature 
        output:
        x_tilde: adapted feature
        '''
        _, _, H, W = x.shape

        y = torch.fft.rfft2(self.f_down(x), dim=(2, 3), norm='backward')
        y_amp = torch.abs(y)
        y_phs = torch.angle(y)
        # we only modulate the amplitude component for better training stability
        y_amp_modulation = self.f_inter(self.f_relu1(self.f_dw(y_amp)))
        y_amp = y_amp * self.sg(y_amp_modulation)
        y_real = y_amp * torch.cos(y_phs)
        y_img = y_amp * torch.sin(y_phs)
        y = torch.complex(y_real, y_img)
        y = torch.fft.irfft2(y, s=(H, W), norm='backward')
        
        f_modulate = self.f_up(self.f_relu2(y))
        s_modulate = self.s_up(self.s_relu(self.s_dw(self.s_down1(x)) * self.s_down2(x)))
        x_tilde = x + (s_modulate + f_modulate)*self.factor
        return x_tilde 

class SFTLayer(nn.Module):
    def __init__(self, cond_channel=192, feat_channel=192, residual=False):
        super(SFTLayer, self).__init__()
        self.SFT_scale_conv0 = nn.Conv2d(cond_channel, cond_channel, 1)
        self.SFT_scale_conv1 = nn.Conv2d(cond_channel, feat_channel, 1)
        self.SFT_shift_conv0 = nn.Conv2d(cond_channel, cond_channel, 1)
        self.SFT_shift_conv1 = nn.Conv2d(cond_channel, feat_channel, 1)
        self.residual = residual

    def forward(self, x):
        # x[0]: fea; x[1]: cond
        scale = self.SFT_scale_conv1(F.leaky_relu(self.SFT_scale_conv0(x), 0.1, inplace=True))
        shift = self.SFT_shift_conv1(F.leaky_relu(self.SFT_shift_conv0(x), 0.1, inplace=True))
        if self.residual:
            return x[0] * (scale + 1) + shift + x[0]
        return x * (scale + 1) + shift

class SFTResblk(nn.Module):
    def __init__(self, x_nc, prior_nc, ks=3):
        super().__init__()
        self.conv_0 = nn.Conv2d(x_nc, prior_nc, kernel_size=3, padding=1)
        self.conv_1 = nn.Conv2d(prior_nc, prior_nc, kernel_size=3, padding=1)

        self.norm_0 = SFTLayer(x_nc, x_nc)
        self.norm_1 = SFTLayer(prior_nc, prior_nc)

        if x_nc != prior_nc:
            self.conv_2 = nn.Conv2d(x_nc, prior_nc, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        dx = self.conv_0(self.actvn(self.norm_0(x)))
        dx = self.conv_1(self.actvn(self.norm_1(dx)))
        if hasattr(self, 'conv_2'):
            x = self.conv_2(x)
        out = x + dx

        return out

    def actvn(self, x):
        return F.leaky_relu(x, 2e-1)



class ScaleHyperprior_TIC_Tran_adapter(CompressionModel):
    r"""Scale Hyperprior model from J. Balle, D. Minnen, S. Singh, S.J. Hwang,
    N. Johnston: `"Variational Image Compression with a Scale Hyperprior"
    <https://arxiv.org/abs/1802.01436>`_ Int. Conf. on Learning Representations
    (ICLR), 2018.

    Args:
        N (int): Number of channels
        M (int): Number of channels in the expansion layers (last layer of the
            encoder and last layer of the hyperprior decoder)
    """

    def __init__(self, N, M, input_resolution=(256,256), **kwargs):
        super().__init__(entropy_bottleneck_channels=N, **kwargs)

        self.g_a = nn.Sequential(
            conv(3, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, M),
        )

        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        depths = depths[::-1]
        num_heads = num_heads[::-1]

        # self.g_s = nn.Sequential(
        #     deconv(M, N),
        #     GDN(N, inverse=True),
        #     deconv(N, N),
        #     GDN(N, inverse=True),
        #     deconv(N, N),
        #     GDN(N, inverse=True),
        #     deconv(N, 3),
        # )

        self.adapter = SFTResblk(M, M, ks=3)

        self.g_s0 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config=  None
        )
        self.g_s1 = deconv(M, N, kernel_size=3, stride=2)
        self.g_s2 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config=  None
        )
        self.g_s3 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s4 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[4],
                        num_heads=num_heads[4],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= None
        )
        self.g_s5 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s6 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[5],
                        num_heads=num_heads[5],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= None
        )
        self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

        self.h_a = nn.Sequential(
            conv(M, N, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
            conv(N, N),
            nn.ReLU(inplace=True),
            conv(N, N),
        )

        self.h_s = nn.Sequential(
            deconv(N, N),
            nn.ReLU(inplace=True),
            deconv(N, N),
            nn.ReLU(inplace=True),
            conv(N, M, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
        )

        self.gaussian_conditional = GaussianConditional(None)
        self.N = int(N)
        self.M = int(M)

    @property
    def downsampling_factor(self) -> int:
        return 2 ** (4 + 2)

    def g_s(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x, attn = self.g_s0(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        x = self.g_s1(x)
        x, attn = self.g_s2(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_s3(x)
        x, attn = self.g_s4(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_s5(x)
        x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_s7(x)
        return x, attns


    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        y = self.g_a(x)
        z = self.h_a(torch.abs(y))
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales_hat = self.h_s(z_hat)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat)
        y_hat_adapted = self.adapter(y_hat)
        # x_hat = self.g_s(y_hat)
        x_hat, _ = self.g_s(y_hat_adapted, x_size)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "y_hat": y_hat_adapted
        }

    def load_state_dict(self, state_dict, strict=True):
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        super().load_state_dict(state_dict, strict=strict)

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["g_a.0.weight"].size(0)
        M = state_dict["g_a.6.weight"].size(0)
        net = cls(N, M)
        net.load_state_dict(state_dict)
        return net

    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force)
        return updated

    def compress(self, x):
        y = self.g_a(x)
        z = self.h_a(torch.abs(y))

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        scales_hat = self.h_s(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_strings = self.gaussian_conditional.compress(y, indexes)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        scales_hat = self.h_s(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_hat = self.gaussian_conditional.decompress(strings[0], indexes, z_hat.dtype)
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


class TIC_HP_Tran_adapter(nn.Module):
    """
    Modified from TIC (Lu et al., "Transformer-based Image Compression," DCC2022.)
    """
    def __init__(self, N=128, M=192, prompt_config=None, input_resolution=(256,256), in_channel=3):
        super().__init__()

        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        if prompt_config is not None:
            architect = prompt_config.ARCHITECT
        else:
            architect = None


        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 

        self.g_a0 = conv(in_channel, N, kernel_size=5, stride=2)
        self.g_a1 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[0],
                        num_heads=num_heads[0],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )
        self.g_a2 = conv(N, N, kernel_size=3, stride=2)
        self.g_a3 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[1],
                        num_heads=num_heads[1],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )
        self.g_a4 = conv(N, N, kernel_size=3, stride=2)
        self.g_a5 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )
        self.g_a6 = conv(N, M, kernel_size=3, stride=2)
        self.g_a7 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if architect in ['both', 'encoder'] else None
        )

        self.h_a0 = conv(M, N, kernel_size=3, stride=2)
        self.h_a1 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//32, input_resolution[1]//32),
                         depth=depths[4],
                         num_heads=num_heads[4],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'encoder']) and prompt_config.HYPERPRIOR  else None
        )
        self.h_a2 = conv(N, N, kernel_size=3, stride=2)
        self.h_a3 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//64, input_resolution[1]//64),
                         depth=depths[5],
                         num_heads=num_heads[5],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'encoder']) and prompt_config.HYPERPRIOR else None
        )

        depths = depths[::-1]
        num_heads = num_heads[::-1]
        self.h_s0 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//64, input_resolution[1]//64),
                         depth=depths[0],
                         num_heads=num_heads[0],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'decoder']) and prompt_config.HYPERPRIOR else None
        )
        self.h_s1 = deconv(N, N, kernel_size=3, stride=2)
        self.h_s2 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//32, input_resolution[1]//32),
                         depth=depths[1],
                         num_heads=num_heads[1],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,
                        prompt_config= prompt_config if (architect in ['both', 'decoder']) and prompt_config.HYPERPRIOR else None
        )
        self.h_s3 = deconv(N, M*2, kernel_size=3, stride=2)

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)
        

        self.adapter = SFTResblk(M, M, ks=3)

        self.g_s = nn.Sequential(
            deconv(M, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )

        # self.g_s0 = RSTB(dim=M,
        #                 input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
        #                 depth=depths[2],
        #                 num_heads=num_heads[2],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s1 = deconv(M, N, kernel_size=3, stride=2)
        # self.g_s2 = RSTB(dim=N,
        #                 input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
        #                 depth=depths[3],
        #                 num_heads=num_heads[3],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s3 = deconv(N, N, kernel_size=3, stride=2)
        # self.g_s4 = RSTB(dim=N,
        #                 input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
        #                 depth=depths[4],
        #                 num_heads=num_heads[4],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s5 = deconv(N, N, kernel_size=3, stride=2)
        # self.g_s6 = RSTB(dim=N,
        #                 input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
        #                 depth=depths[5],
        #                 num_heads=num_heads[5],
        #                 window_size=window_size,
        #                 mlp_ratio=mlp_ratio,
        #                 qkv_bias=qkv_bias, qk_scale=qk_scale,
        #                 drop=drop_rate, attn_drop=attn_drop_rate,
        #                 drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
        #                 norm_layer=norm_layer,
        #                 use_checkpoint=use_checkpoint,
        #                 prompt_config= prompt_config if architect in ['both', 'decoder'] else None
        # )
        # self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

        self.apply(self._init_weights)   

    def g_a(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = x.shape[2:4]
        x = self.g_a0(x)
        x, attn = self.g_a1(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_a2(x)
        x, attn = self.g_a3(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_a4(x)
        x, attn = self.g_a5(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_a6(x)
        x, attn = self.g_a7(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        return x, attns

    # def g_s(self, x, x_size=None):
    #     attns = []
    #     if x_size is None:
    #         x_size = (x.shape[2]*16, x.shape[3]*16)
    #     x, attn = self.g_s0(x, (x_size[0]//16, x_size[1]//16))
    #     attns.append(attn)
    #     x = self.g_s1(x)
    #     x, attn = self.g_s2(x, (x_size[0]//8, x_size[1]//8))
    #     attns.append(attn)
    #     x = self.g_s3(x)
    #     x, attn = self.g_s4(x, (x_size[0]//4, x_size[1]//4))
    #     attns.append(attn)
    #     x = self.g_s5(x)
    #     x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
    #     attns.append(attn)
    #     x = self.g_s7(x)
    #     return x, attns

    def h_a(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x = self.h_a0(x)
        x, _ = self.h_a1(x, (x_size[0]//32, x_size[1]//32))
        x = self.h_a2(x)
        x, _ = self.h_a3(x, (x_size[0]//64, x_size[1]//64))
        return x

    def h_s(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2]*64, x.shape[3]*64)
        x, _ = self.h_s0(x, (x_size[0]//64, x_size[1]//64))
        x = self.h_s1(x)
        x, _ = self.h_s2(x, (x_size[0]//32, x_size[1]//32))
        x = self.h_s3(x)
        return x

    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        y, attns_a = self.g_a(x, x_size)
        z = self.h_a(y, x_size)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        gaussian_params = self.h_s(z_hat, x_size)
        
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)

        y_hat_adapted = self.adapter(y_hat)

        # x_hat, attns_s = self.g_s(y_hat, x_size)
        x_hat = self.g_s(y_hat_adapted)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "attn_a": attns_a,
            # "attn_s": attns_s,
            'y_hat': y_hat_adapted
        }

    def update(self, scale_table=None, force=False):
        """Updates the entropy bottleneck(s) CDF values.

        Needs to be called once after training to be able to later perform the
        evaluation with an actual entropy coder.

        Args:
            scale_table (bool): (default: None)  
            force (bool): overwrite previous values (default: False)

        Returns:
            updated (bool): True if one of the EntropyBottlenecks was updated.

        """
        if scale_table is None:
            scale_table = get_scale_table()
        self.gaussian_conditional.update_scale_table(scale_table, force=force)

        updated = False
        for m in self.children():
            if not isinstance(m, EntropyBottleneck):
                continue
            rv = m.update(force=force)
            updated |= rv
        return updated

    def load_state_dict(self, state_dict, strict=True):
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        update_registered_buffers(
            self.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
        )
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        super().load_state_dict(state_dict, strict=strict)

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["g_a0.weight"].size(0)
        M = state_dict["g_a6.weight"].size(0)
        net = cls(N, M)
        net.load_state_dict(state_dict)
        return net

    def compress(self, x):
        x_size = (x.shape[2], x.shape[3])
        y, attns_a = self.g_a(x, x_size)
        z = self.h_a(y, x_size)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        gaussian_params = self.h_s(z_hat, x_size)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_strings = self.gaussian_conditional.compress(y, indexes, means=means_hat)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        gaussian_params = self.h_s(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_hat = self.gaussian_conditional.decompress(
            strings[0], indexes, means=means_hat
        )
        x_hat, attns_s = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


class HP_enc(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.g_a = nn.Sequential(
            conv(in_channel, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, M),
        )
    def g_enc(self, x, x_size=None):
        x = self.g_a(x)
        return x

class HP_enc_sfma(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.encoder_sfma  = nn.Sequential(
            SFMA(N),
            SFMA(N),
            SFMA(N)   
        )
        self.g_a = nn.Sequential(
            conv(in_channel, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, N),
            GDN(N),
            conv(N, M),
        )
    def g_enc(self, x, x_size=None):
        for i in range(2):
            x = self.g_a[i](x)
        x = self.encoder_sfma[2](x)
        for i in range(2,4):
            x = self.g_a[i](x)
        x = self.encoder_sfma[1](x)
        for i in range(4,6):
            x = self.g_a[i](x)
        x = self.encoder_sfma[0](x)
        for i in range(6,7):
            x = self.g_a[i](x)
        return x

class HP_dec(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.g_s = nn.Sequential(
            deconv(M, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )
    def g_dec(self, x, x_size=None):
        x = self.g_s(x)
        return x

class HP_dec_sfma(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.decoder_sfma  = nn.Sequential(
            SFMA(N),
            SFMA(N),
            SFMA(N)   
        )

        self.g_s = nn.Sequential(
            deconv(M, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )
    def g_dec(self, x, x_size=None):
        for i in range(2):
            x = self.g_s[i](x)
        x = self.decoder_sfma[2](x)
        for i in range(2,4):
            x = self.g_s[i](x)
        x = self.decoder_sfma[1](x)
        for i in range(4,6):
            x = self.g_s[i](x)
        x = self.decoder_sfma[0](x)
        for i in range(6,7):
            x = self.g_s[i](x)
        return x

class HP_ent(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.h_a = nn.Sequential(
            conv(M, N, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
            conv(N, N),
            nn.ReLU(inplace=True),
            conv(N, N),
        )

        self.h_s = nn.Sequential(
            deconv(N, N),
            nn.ReLU(inplace=True),
            deconv(N, N),
            nn.ReLU(inplace=True),
            conv(N, M, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
        )

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)

    def h_enc(self, x, x_size=None):
        x = self.h_a(torch.abs(x))
        return x

    def h_dec(self, x, x_size=None):
        x = self.h_s(x)
        return x

class cheng2020_enc(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.g_a = nn.Sequential(
                ResidualBlockWithStride(3, N, stride=2),
                ResidualBlock(N, N),
                ResidualBlockWithStride(N, N, stride=2),
                AttentionBlock(N),
                ResidualBlock(N, N),
                ResidualBlockWithStride(N, N, stride=2),
                ResidualBlock(N, N),
                conv3x3(N, N, stride=2),
                AttentionBlock(N),
            )
    def g_enc(self, x, x_size=None):
        x = self.g_a(x)
        return x
    
class cheng2020_dec(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.g_s = nn.Sequential(
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )

    def g_dec(self, x, x_size=None):
        x = self.g_s(x)
        return x
 
class cheng2020_dec_sfma(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        
        self.decoder_sfma  = nn.Sequential(
            SFMA(N),
            SFMA(N),
            SFMA(N)   
        )

        self.g_s = nn.Sequential(
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )

    def g_dec(self, x, x_size=None):
        for i in range(3):
            x = self.g_s[i](x)
        x = self.decoder_sfma[2](x)
        for i in range(3,6):
            x = self.g_s[i](x)
        x = self.decoder_sfma[1](x)
        for i in range(6,8):
            x = self.g_s[i](x)
        x = self.decoder_sfma[0](x)
        for i in range(8,10):
            x = self.g_s[i](x)
        return x

class cheng2020_ent(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.h_a = nn.Sequential(
                conv3x3(N, N),
                nn.LeakyReLU(inplace=True),
                conv3x3(N, N),
                nn.LeakyReLU(inplace=True),
                conv3x3(N, N, stride=2),
                nn.LeakyReLU(inplace=True),
                conv3x3(N, N),
                nn.LeakyReLU(inplace=True),
                conv3x3(N, N, stride=2),
            )

        self.h_s = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N, N, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N * 3 // 2),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N * 3 // 2, N * 3 // 2, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N * 3 // 2, N * 2),
        )

        self.entropy_parameters = nn.Sequential(
            nn.Conv2d(M * 12 // 3, M * 10 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(M * 10 // 3, M * 8 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(M * 8 // 3, M * 6 // 3, 1),
        )

        self.context_prediction = MaskedConv2d(
            M, 2 * M, kernel_size=5, padding=2, stride=1
        )

        self.gaussian_conditional = GaussianConditional(None)
        self.entropy_bottleneck = EntropyBottleneck(M)

    def h_enc(self, x, x_size=None):
        x = self.h_a(x)
        return x

    def h_dec(self, x, x_size=None):
        x = self.h_s(x)
        return x

class TIC_enc(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 

        self.g_a0 = conv(in_channel, N, kernel_size=5, stride=2)
        self.g_a1 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[0],
                        num_heads=num_heads[0],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_a2 = conv(N, N, kernel_size=3, stride=2)
        self.g_a3 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[1],
                        num_heads=num_heads[1],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_a4 = conv(N, N, kernel_size=3, stride=2)
        self.g_a5 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_a6 = conv(N, M, kernel_size=3, stride=2)
        self.g_a7 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
    def g_enc(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = x.shape[2:4]
        x = self.g_a0(x)
        x, attn = self.g_a1(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_a2(x)
        x, attn = self.g_a3(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_a4(x)
        x, attn = self.g_a5(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_a6(x)
        x, attn = self.g_a7(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        return x


class TIC_enc_SFMA(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        
        self.encoder_sfma  = nn.Sequential(
            SFMA(N),
            SFMA(N),
            SFMA(N)   
        )

        self.g_a0 = conv(in_channel, N, kernel_size=5, stride=2)
        self.g_a1 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[0],
                        num_heads=num_heads[0],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_a2 = conv(N, N, kernel_size=3, stride=2)
        self.g_a3 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[1],
                        num_heads=num_heads[1],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_a4 = conv(N, N, kernel_size=3, stride=2)
        self.g_a5 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_a6 = conv(N, M, kernel_size=3, stride=2)
        self.g_a7 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
    def g_enc(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = x.shape[2:4]
        x = self.g_a0(x)
        x = self.encoder_sfma[0](x)
        x, attn = self.g_a1(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_a2(x)
        x = self.encoder_sfma[1](x)
        x, attn = self.g_a3(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_a4(x)
        x = self.encoder_sfma[2](x)
        x, attn = self.g_a5(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_a6(x)
        x, attn = self.g_a7(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        return x


class TIC_dec(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        depths = depths[::-1]
        num_heads = num_heads[::-1]

        self.g_s0 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s1 = deconv(M, N, kernel_size=3, stride=2)
        self.g_s2 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s3 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s4 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[4],
                        num_heads=num_heads[4],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s5 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s6 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[5],
                        num_heads=num_heads[5],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

    def g_dec(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x, attn = self.g_s0(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        x = self.g_s1(x)
        x, attn = self.g_s2(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_s3(x)
        x, attn = self.g_s4(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_s5(x)
        x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_s7(x)
        return x


class TIC_dec_SFMA(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        self.decoder_sfma  = nn.Sequential(
            SFMA(N),
            SFMA(N),
            SFMA(N)   
        )

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        depths = depths[::-1]
        num_heads = num_heads[::-1]

        self.g_s0 = RSTB(dim=M,
                        input_resolution=(input_resolution[0]//16, input_resolution[1]//16),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s1 = deconv(M, N, kernel_size=3, stride=2)
        self.g_s2 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//8, input_resolution[1]//8),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s3 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s4 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//4, input_resolution[1]//4),
                        depth=depths[4],
                        num_heads=num_heads[4],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s5 = deconv(N, N, kernel_size=3, stride=2)
        self.g_s6 = RSTB(dim=N,
                        input_resolution=(input_resolution[0]//2, input_resolution[1]//2),
                        depth=depths[5],
                        num_heads=num_heads[5],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

    def g_dec(self, x, x_size=None):
        attns = []
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x, attn = self.g_s0(x, (x_size[0]//16, x_size[1]//16))
        attns.append(attn)
        x = self.g_s1(x)
        x = self.decoder_sfma[2](x)
        x, attn = self.g_s2(x, (x_size[0]//8, x_size[1]//8))
        attns.append(attn)
        x = self.g_s3(x)
        x = self.decoder_sfma[1](x)
        x, attn = self.g_s4(x, (x_size[0]//4, x_size[1]//4))
        attns.append(attn)
        x = self.g_s5(x)
        x = self.decoder_sfma[0](x)
        x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
        attns.append(attn)
        x = self.g_s7(x)
        return x
    
class TIC_dec_VTM(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        depths = depths[::-1]
        num_heads = num_heads[::-1]

        self.embed = nn.Sequential(conv(12, M//2, kernel_size=1, stride=1),
                                   nn.LeakyReLU(inplace=True),
                                   conv(M//2, M, kernel_size=3, stride=2),
                                      nn.LeakyReLU(inplace=True))

        self.g_s0 = RSTB(dim=M,
                        input_resolution=(input_resolution[0], input_resolution[1]),
                        depth=depths[2],
                        num_heads=num_heads[2],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s1 = deconv(M, N, kernel_size=3, stride=1)
        self.g_s2 = RSTB(dim=N,
                        input_resolution=(input_resolution[0], input_resolution[1]),
                        depth=depths[3],
                        num_heads=num_heads[3],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s3 = deconv(N, N, kernel_size=3, stride=1)
        self.g_s4 = RSTB(dim=N,
                        input_resolution=(input_resolution[0], input_resolution[1]),
                        depth=depths[4],
                        num_heads=num_heads[4],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s5 = deconv(N, N, kernel_size=3, stride=1)
        self.g_s6 = RSTB(dim=N,
                        input_resolution=(input_resolution[0], input_resolution[1]),
                        depth=depths[5],
                        num_heads=num_heads[5],
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop=drop_rate, attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer,
                        use_checkpoint=use_checkpoint
        )
        self.g_s7 = deconv(N, 3, kernel_size=5)

    def g_dec(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2], x.shape[3])
        x = self.embed(x)
        x, attn = self.g_s0(x, (x_size[0]//2, x_size[1]//2))
        x = self.g_s1(x)
        x, attn = self.g_s2(x, (x_size[0]//2, x_size[1]//2))
        x = self.g_s3(x)
        x, attn = self.g_s4(x, (x_size[0]//2, x_size[1]//2))
        x = self.g_s5(x)
        x, attn = self.g_s6(x, (x_size[0]//2, x_size[1]//2))
        x = self.g_s7(x)
        return x

class TIC_ent(nn.Module):
    def __init__(self, N=128, M=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        depths = [2, 4, 6, 2, 2, 2]
        num_heads = [8, 8, 8, 16, 16, 16]
        window_size = 8
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        use_checkpoint= False

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 

        self.h_a0 = conv(M, N, kernel_size=3, stride=2)
        self.h_a1 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//32, input_resolution[1]//32),
                         depth=depths[4],
                         num_heads=num_heads[4],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:4]):sum(depths[:5])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint,)
        self.h_a2 = conv(N, N, kernel_size=3, stride=2)
        self.h_a3 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//64, input_resolution[1]//64),
                         depth=depths[5],
                         num_heads=num_heads[5],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:5]):sum(depths[:6])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint
                         )

        depths = depths[::-1]
        num_heads = num_heads[::-1]
        self.h_s0 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//64, input_resolution[1]//64),
                         depth=depths[0],
                         num_heads=num_heads[0],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:0]):sum(depths[:1])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint)
        self.h_s1 = deconv(N, N, kernel_size=3, stride=2)
        self.h_s2 = RSTB(dim=N,
                         input_resolution=(input_resolution[0]//32, input_resolution[1]//32),
                         depth=depths[1],
                         num_heads=num_heads[1],
                         window_size=window_size//2,
                         mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:1]):sum(depths[:2])],
                         norm_layer=norm_layer,
                         use_checkpoint=use_checkpoint)
        self.h_s3 = deconv(N, M*2, kernel_size=3, stride=2)

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)

    def h_enc(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2]*16, x.shape[3]*16)
        x = self.h_a0(x)
        x, _ = self.h_a1(x, (x_size[0]//32, x_size[1]//32))
        x = self.h_a2(x)
        x, _ = self.h_a3(x, (x_size[0]//64, x_size[1]//64))
        return x

    def h_dec(self, x, x_size=None):
        if x_size is None:
            x_size = (x.shape[2]*64, x.shape[3]*64)
        x, _ = self.h_s0(x, (x_size[0]//64, x_size[1]//64))
        x = self.h_s1(x)
        x, _ = self.h_s2(x, (x_size[0]//32, x_size[1]//32))
        x = self.h_s3(x)
        return x

class LRMAdapter(nn.Module):
    def __init__(self, M_a=192, M_b=192):
        super().__init__()
        self.adapter = SFTResblk(M_a, M_b, ks=3)

    def forward(self, x):
        x = self.adapter(x)
        return x

codecmap = {
    'tic_hp': {
        'enc': TIC_enc,
        'dec': TIC_dec,
        'ent': TIC_ent
    },
    'tic_hp_sfma': {
        'enc': TIC_enc_SFMA,
        'dec':  TIC_dec_SFMA,
    },
    'bmshj2018-hyperprior': {
        'enc': HP_enc,
        'dec': HP_dec,
        'ent': HP_ent
    },
    'bmshj2018-hyperprior_sfma': {
        'enc': HP_enc_sfma,
        'dec': HP_dec_sfma,
    },
    'cheng2020-attn': {
        'enc': cheng2020_enc,
        'dec': cheng2020_dec,
        'ent': cheng2020_ent
    },
    'cheng2020-attn_sfma': {
        'dec': cheng2020_dec_sfma,
    },
    'tic_hp_vtm':{
        'dec': TIC_dec_VTM
    }
}

class Transcode_Adapter(nn.Module):
    def __init__(self, enc='bmshj2018-hyperprior', dec='bmshj2018-hyperprior', ent='bmshj2018-hyperprior', adapter='LRM',
                  N_a=128, M_a=192, N_b=128, M_b=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.enc = codecmap[enc]['enc'](N_a, M_a, input_resolution, in_channel)
        self.ent = codecmap[ent]['ent'](N_a, M_a, input_resolution, in_channel)
        self.dec = codecmap[dec]['dec'](N_b, M_b, input_resolution, in_channel)
        if adapter == 'LRM':
            self.adapter = LRMAdapter(M_a, M_b)
        elif adapter == 'LRMx4':
            self.adapter = nn.Sequential(
                LRMAdapter(M_a, M_b),
                LRMAdapter(M_b, M_b),
                LRMAdapter(M_b, M_b),
                LRMAdapter(M_b, M_b),
            )
        elif adapter == 'LRMupsam':
            self.adapter = nn.Sequential(
                LRMAdapter(M_a, M_b),
                deconv(M_b, N_b, kernel_size=3, stride=2),
                nn.LeakyReLU(inplace=True),
            )
        elif adapter == 'None':
            self.adapter = nn.Identity()
        else:
            raise ValueError(f"Adapter {adapter} not supported")

        self.enc.apply(self._init_weights)   
        self.dec.apply(self._init_weights)   
        self.ent.apply(self._init_weights)   


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        y = self.enc.g_enc(x, x_size)
        z = self.ent.h_enc(y, x_size)
        z_hat, z_likelihoods = self.ent.entropy_bottleneck(z)
        gaussian_params = self.ent.h_dec(z_hat, x_size)

        if hasattr(self.ent, 'context_prediction'):
            y_hat = self.ent.gaussian_conditional.quantize(
                y, "noise" if self.training else "dequantize"
            )
            ctx_params = self.ent.context_prediction(y_hat)
            gaussian_params = self.ent.entropy_parameters(
                torch.cat((gaussian_params, ctx_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            _, y_likelihoods = self.ent.gaussian_conditional(y, scales_hat, means=means_hat)
        elif gaussian_params.shape[1] == y.shape[1]*2:
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            y_hat, y_likelihoods = self.ent.gaussian_conditional(y, scales_hat, means=means_hat)
        elif gaussian_params.shape[1] == y.shape[1]:
            scales_hat = gaussian_params
            y_hat, y_likelihoods = self.ent.gaussian_conditional(y, scales_hat)
        else:
            raise ValueError("gaussian_params shape is not correct")
        
        y_hat_adapted = self.adapter(y_hat)
        x_hat = self.dec.g_dec(y_hat_adapted, x_size)

        return {
            "x_hat": x_hat,
            'y_hat': y_hat_adapted,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods}
        }
    
    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.ent.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def update(self, scale_table=None, force=False):
        """Updates the entropy bottleneck(s) CDF values.

        Needs to be called once after training to be able to later perform the
        evaluation with an actual entropy coder.

        Args:
            scale_table (bool): (default: None)  
            force (bool): overwrite previous values (default: False)

        Returns:
            updated (bool): True if one of the EntropyBottlenecks was updated.

        """
        if scale_table is None:
            scale_table = get_scale_table()
        self.gaussian_conditional.update_scale_table(scale_table, force=force)

        updated = False
        for m in self.children():
            if not isinstance(m, EntropyBottleneck):
                continue
            rv = m.update(force=force)
            updated |= rv
        return updated

    def load_state_dict(self, part, state_dict, strict=True):
        """
        part: str
            The part of the model to load the state dict for. {'enc', 'dec', 'ent', 'whole'}
        """
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        if part == 'whole':
            ent_params = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith('ent'):
                    ent_params[k[4:]] = v
            update_registered_buffers(
            self.ent.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            ent_params,
            )
            update_registered_buffers(
                self.ent.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                ent_params,
            )
            super().load_state_dict(state_dict, strict=strict)

        elif part == 'enc':
            new_state_dict = OrderedDict()
            
            for k, v in state_dict.items():
                if k in list(self.enc.state_dict().keys()):
                    new_state_dict[k] = v
            self.enc.load_state_dict(new_state_dict, strict=strict)

        elif part == 'dec':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.dec.state_dict().keys()):
                    new_state_dict[k] = v
            self.dec.load_state_dict(new_state_dict, strict=strict)
        
        elif part == 'ent':
            update_registered_buffers(
            self.ent.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
            )
            update_registered_buffers(
                self.ent.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                state_dict,
            )
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.ent.state_dict().keys()):
                    new_state_dict[k] = v
            self.ent.load_state_dict(new_state_dict, strict=strict)

        elif part =='adapter':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.adapter.state_dict().keys()):
                    new_state_dict[k] = v
                if k.startswith('adapter.adapter.'):
                    new_state_dict[k[8:]] = v
            self.adapter.load_state_dict(new_state_dict, strict=strict)

   
class Transcode_Adapter_Encode(nn.Module):
    def __init__(self, enc='bmshj2018-hyperprior', dec='bmshj2018-hyperprior', ent='bmshj2018-hyperprior', ent_dec='bmshj2018-hyperprior', adapter='LRM',
                  N_a=128, M_a=192, N_b=128, M_b=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.enc = codecmap[enc]['enc'](N_a, M_a, input_resolution, in_channel)
        self.ent = codecmap[ent]['ent'](N_a, M_a, input_resolution, in_channel)
        self.dec = codecmap[dec]['dec'](N_b, M_b, input_resolution, in_channel)
        if adapter == 'LRM':
            self.adapter = LRMAdapter(M_a, M_b)
        elif adapter == 'None':
            self.adapter = nn.Identity()
        else:
            raise ValueError(f"Adapter {adapter} not supported")

        self.ent_dec = codecmap[ent_dec]['ent'](N_b, M_b, input_resolution, in_channel)

        self.enc.apply(self._init_weights)   
        self.dec.apply(self._init_weights)   
        self.ent.apply(self._init_weights)   
        self.ent_dec.apply(self._init_weights)   


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        y = self.enc.g_enc(x, x_size)
        z = self.ent.h_enc(y, x_size)
        z_hat, z_likelihoods = self.ent.entropy_bottleneck(z)
        gaussian_params = self.ent.h_dec(z_hat, x_size)
        
        if hasattr(self.ent, 'context_prediction'):
            y_hat = self.ent.gaussian_conditional.quantize(
                y, "noise" if self.training else "dequantize"
            )
            ctx_params = self.ent.context_prediction(y_hat)
            gaussian_params = self.ent.entropy_parameters(
                torch.cat((gaussian_params, ctx_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            _, y_likelihoods = self.ent.gaussian_conditional(y, scales_hat, means=means_hat)
        elif gaussian_params.shape[1] == y.shape[1]*2:
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            y_hat, y_likelihoods = self.ent.gaussian_conditional(y, scales_hat, means=means_hat)
        elif gaussian_params.shape[1] == y.shape[1]:
            scales_hat = gaussian_params
            y_hat, y_likelihoods = self.ent.gaussian_conditional(y, scales_hat)
        else:
            raise ValueError("gaussian_params shape is not correct")
        
        y_hat_adapted = self.adapter(y_hat)

        z_adapted = self.ent_dec.h_enc(y_hat_adapted, x_size)
        z_adapted_hat, z_adapted_likelihoods = self.ent_dec.entropy_bottleneck(z_adapted)
        gaussian_params = self.ent_dec.h_dec(z_adapted_hat, x_size)
        
        if hasattr(self.ent_dec, 'context_prediction'):
            y_hat_adapted = self.ent_dec.gaussian_conditional.quantize(
                y, "noise" if self.training else "dequantize"
            )
            ctx_params = self.ent_dec.context_prediction(y_hat_adapted)
            gaussian_params = self.ent_dec.entropy_parameters(
                torch.cat((gaussian_params, ctx_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            _, y_likelihoods = self.ent_dec.gaussian_conditional(y, scales_hat, means=means_hat)
        elif gaussian_params.shape[1] == y_hat_adapted.shape[1]*2:
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            y_adapted_hat, y_adapted_likelihoods = self.ent_dec.gaussian_conditional(y_hat_adapted, scales_hat, means=means_hat)
        elif gaussian_params.shape[1] == y_hat_adapted.shape[1]:
            scales_hat = gaussian_params
            y_adapted_hat, y_adapted_likelihoods = self.ent_dec.gaussian_conditional(y_hat_adapted, scales_hat)
        else:
            raise ValueError("gaussian_params shape is not correct")


        x_hat_store = self.dec.g_dec(y_adapted_hat, x_size)
        x_hat = self.dec.g_dec(y_hat_adapted, x_size)

        return {
            "x_hat": x_hat,
            "x_hat_store": x_hat_store,
            'y_hat': y_hat_adapted,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            'y_adapted_hat': y_adapted_hat,
            "likelihoods_adapted": {"y": y_adapted_likelihoods, "z": z_adapted_likelihoods}
        }
    
    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.ent.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def update(self, scale_table=None, force=False):
        """Updates the entropy bottleneck(s) CDF values.

        Needs to be called once after training to be able to later perform the
        evaluation with an actual entropy coder.

        Args:
            scale_table (bool): (default: None)  
            force (bool): overwrite previous values (default: False)

        Returns:
            updated (bool): True if one of the EntropyBottlenecks was updated.

        """
        if scale_table is None:
            scale_table = get_scale_table()
        self.gaussian_conditional.update_scale_table(scale_table, force=force)

        updated = False
        for m in self.children():
            if not isinstance(m, EntropyBottleneck):
                continue
            rv = m.update(force=force)
            updated |= rv
        return updated

    def load_state_dict(self, part, state_dict, strict=True):
        """
        part: str
            The part of the model to load the state dict for. {'enc', 'dec', 'ent', 'whole'}
        """
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        if part == 'whole':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith('ent.'):
                    new_state_dict[k[4:]] = v
            update_registered_buffers(
            self.ent.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            new_state_dict,
            )
            update_registered_buffers(
                self.ent.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                new_state_dict,
            )
            super().load_state_dict(state_dict, strict=strict)

        elif part == 'enc':
            new_state_dict = OrderedDict()
            
            for k, v in state_dict.items():
                if k in list(self.enc.state_dict().keys()):
                    new_state_dict[k] = v
            self.enc.load_state_dict(new_state_dict, strict=strict)

        elif part == 'dec':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.dec.state_dict().keys()):
                    new_state_dict[k] = v
            self.dec.load_state_dict(new_state_dict, strict=strict)
        
        elif part == 'ent':
            update_registered_buffers(
            self.ent.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
            )
            update_registered_buffers(
                self.ent.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                state_dict,
            )
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.ent.state_dict().keys()):
                    new_state_dict[k] = v
            self.ent.load_state_dict(new_state_dict, strict=strict)
            
        elif part == 'ent_dec':
            update_registered_buffers(
            self.ent_dec.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
            )
            update_registered_buffers(
                self.ent_dec.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                state_dict,
            )
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.ent_dec.state_dict().keys()):
                    new_state_dict[k] = v
            self.ent_dec.load_state_dict(new_state_dict, strict=strict)


        elif part =='adapter':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.adapter.state_dict().keys()):
                    new_state_dict[k] = v
                if k.startswith('adapter.adapter.'):
                    new_state_dict[k[8:]] = v
            self.adapter.load_state_dict(new_state_dict, strict=strict)


class Adapter_JPEG(nn.Module):
    def __init__(self, M_b=192):
        super().__init__()
        self.conv_y = nn.Sequential(conv3x3(1, M_b//6, 2), nn.LeakyReLU(inplace=True))
        self.conv_uv = nn.Sequential(conv3x3(2, M_b//6, 1), nn.LeakyReLU(inplace=True))
        self.conv_yuv = nn.Sequential(
            conv3x3(M_b//3, M_b//3, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(M_b//3, M_b//3, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(M_b//3, M_b//3*2, 2),
            nn.LeakyReLU(inplace=True),
            SFTResblk(M_b//3*2, M_b, ks=3)
            )
        
    
    def forward(self, y, uv):
        y = self.conv_y(y)
        uv = self.conv_uv(uv)
        x = torch.cat((y, uv), dim=1)
        return self.conv_yuv(x)
        

class Adapter_VTM(nn.Module):
    def __init__(self, M_b=192):
        super().__init__()
        self.conv_yuv = nn.Sequential(
            conv3x3(12, M_b//6, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(M_b//6, M_b//3, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(M_b//3, M_b//3, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(M_b//3, M_b//3*2, 2),
            nn.LeakyReLU(inplace=True),
            SFTResblk(M_b//3*2, M_b, ks=3)
            )
        
    
    def forward(self, coeff):
        return self.conv_yuv(coeff)
        
    

class Adapter_JPEG_lightweight(nn.Module):
    def __init__(self, M_b=192):
        super().__init__()
        self.conv_y = nn.Sequential(nn.PixelUnshuffle(2),
                                    nn.Conv2d(4, M_b//6, 1),
                                    nn.LeakyReLU(),
                                    conv3x3(M_b//6, M_b//6, 2), 
                                    nn.LeakyReLU(inplace=True))
        self.conv_uv = nn.Sequential(nn.PixelUnshuffle(2),
                                    nn.Conv2d(8, M_b//6, 1),
                                    nn.LeakyReLU(),
                                    conv3x3(M_b//6, M_b//6, 1), 
                                    nn.LeakyReLU(inplace=True))
        self.conv_yuv = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(M_b//3*4, M_b//3, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            conv3x3(M_b//3, M_b//3*2, 2),
            nn.LeakyReLU(inplace=True),
            )
        self.conv_0 = nn.Conv2d(M_b//3*2, M_b, kernel_size=3, padding=1)
        self.conv_1 = nn.Conv2d(M_b, M_b, kernel_size=3, padding=1)
        self.norm_0 = SFTLayer(M_b//3*2, M_b//3*2)
        self.norm_1 = SFTLayer(M_b, M_b)
        
    
    def forward(self, y, uv):
        y = self.conv_y(y)
        uv = self.conv_uv(uv)
        x = torch.cat((y, uv), dim=1)
        x = self.conv_yuv(x)
        dx = self.conv_0(F.leaky_relu(self.norm_0(x), 2e-1))
        dx = self.conv_1(F.leaky_relu(self.norm_1(dx), 2e-1))
        return dx
        
 
class Transcode_Adapter_JPEG(nn.Module):
    def __init__(self, dec='bmshj2018-hyperprior', adapter='LRM',
                N_b=128, M_b=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.dec = codecmap[dec]['dec'](N_b, M_b, input_resolution, in_channel)
        if adapter == 'LRM':
            self.adapter = Adapter_JPEG(M_b)
        elif adapter == 'LRM_lightweight':
            self.adapter = Adapter_JPEG_lightweight(M_b)
        elif adapter == 'None':
            self.adapter = nn.Identity()
        else:
            raise ValueError(f"Adapter {adapter} not supported")

        self.dec.apply(self._init_weights)   

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, cy, cuv):
        x_size = (cy.shape[2], cy.shape[3])
        
        y_hat_adapted = self.adapter(cy, cuv)
        x_hat = self.dec.g_dec(y_hat_adapted, x_size)

        return {
            "x_hat": x_hat,
            'y_hat': y_hat_adapted
        }
    
    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.ent.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def load_state_dict(self, part, state_dict, strict=True):
        """
        part: str
            The part of the model to load the state dict for. {'enc', 'dec', 'ent', 'whole'}
        """
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        if part == 'whole':
            # ent_params = OrderedDict()
            # for k, v in state_dict.items():
            #     if k.startswith('ent'):
            #         ent_params[k[4:]] = v
            # update_registered_buffers(
            # self.ent.entropy_bottleneck,
            # "entropy_bottleneck",
            # ["_quantized_cdf", "_offset", "_cdf_length"],
            # ent_params,
            # )
            # update_registered_buffers(
            #     self.ent.gaussian_conditional,
            #     "gaussian_conditional",
            #     ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            #     ent_params,
            # )
            super().load_state_dict(state_dict, strict=strict)

        elif part == 'dec':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.dec.state_dict().keys()):
                    new_state_dict[k] = v
            self.dec.load_state_dict(new_state_dict, strict=strict)
        
        elif part =='adapter':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.adapter.state_dict().keys()):
                    new_state_dict[k] = v
                if k.startswith('adapter.adapter.'):
                    new_state_dict[k[8:]] = v
            self.adapter.load_state_dict(new_state_dict, strict=strict)

 
class Transcode_Adapter_VTM(nn.Module):
    def __init__(self, dec='bmshj2018-hyperprior', adapter='LRM',
                N_b=128, M_b=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.dec = codecmap[dec]['dec'](N_b, M_b, input_resolution, in_channel)
        if adapter == 'LRM':
            self.adapter = Adapter_VTM(M_b)
        elif adapter == 'None':
            self.adapter = nn.Identity()
        else:
            raise ValueError(f"Adapter {adapter} not supported")

        self.dec.apply(self._init_weights)   

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, coeff):
        x_size = (coeff.shape[2], coeff.shape[3])
        
        y_hat_adapted = self.adapter(coeff)
        x_hat = self.dec.g_dec(y_hat_adapted, x_size)

        return {
            "x_hat": x_hat,
            'y_hat': y_hat_adapted
        }
    
    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.ent.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def load_state_dict(self, part, state_dict, strict=True):
        """
        part: str
            The part of the model to load the state dict for. {'enc', 'dec', 'ent', 'whole'}
        """
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        if part == 'whole':
            ent_params = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith('ent'):
                    ent_params[k[4:]] = v
            update_registered_buffers(
            self.ent.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            ent_params,
            )
            update_registered_buffers(
                self.ent.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                ent_params,
            )
            super().load_state_dict(state_dict, strict=strict)

        elif part == 'dec':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.dec.state_dict().keys()):
                    new_state_dict[k] = v
            self.dec.load_state_dict(new_state_dict, strict=strict)
        
        elif part =='adapter':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.adapter.state_dict().keys()):
                    new_state_dict[k] = v
                if k.startswith('adapter.adapter.'):
                    new_state_dict[k[8:]] = v
            self.adapter.load_state_dict(new_state_dict, strict=strict)


class Transcode_Adapter_JPEGAI(nn.Module):
    def __init__(self, dec='bmshj2018-hyperprior', adapter='LRM',
                N_b=128, M_b=192, input_resolution=(256,256), in_channel=3):
        super().__init__()
        self.dec = codecmap[dec]['dec'](N_b, M_b, input_resolution, in_channel)
        if adapter == 'LRM':
            self.adapter = LRMAdapter(256, M_b)
        elif adapter == 'None':
            self.adapter = nn.Identity()
        else:
            raise ValueError(f"Adapter {adapter} not supported")

        self.dec.apply(self._init_weights)   

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, y):
        x_size = (y.shape[2]*16, y.shape[3]*16)
        
        y_hat_adapted = self.adapter(y)
        x_hat = self.dec.g_dec(y_hat_adapted, x_size)

        return {
            "x_hat": x_hat,
            'y_hat': y_hat_adapted
        }
    
    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.ent.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def load_state_dict(self, part, state_dict, strict=True):
        """
        part: str
            The part of the model to load the state dict for. {'enc', 'dec', 'ent', 'whole'}
        """
        # Dynamically update the entropy bottleneck buffers related to the CDFs
        if part == 'whole':
            # ent_params = OrderedDict()
            # for k, v in state_dict.items():
            #     if k.startswith('ent'):
            #         ent_params[k[4:]] = v
            # update_registered_buffers(
            # self.ent.entropy_bottleneck,
            # "entropy_bottleneck",
            # ["_quantized_cdf", "_offset", "_cdf_length"],
            # ent_params,
            # )
            # update_registered_buffers(
            #     self.ent.gaussian_conditional,
            #     "gaussian_conditional",
            #     ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            #     ent_params,
            # )
            super().load_state_dict(state_dict, strict=strict)

        elif part == 'dec':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.dec.state_dict().keys()):
                    new_state_dict[k] = v
            self.dec.load_state_dict(new_state_dict, strict=strict)
        
        elif part =='adapter':
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k in list(self.adapter.state_dict().keys()):
                    new_state_dict[k] = v
                if k.startswith('adapter.adapter.'):
                    new_state_dict[k[8:]] = v
            self.adapter.load_state_dict(new_state_dict, strict=strict)

 