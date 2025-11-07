import torch
from torch import nn
from timm.models.vision_transformer import trunc_normal_

from .patch import PatchEmbedding
from .mask import MaskGenerator
from .positional_encoding import PositionalEncoding
from .transformer_layers import TransformerLayers
import torch.nn.functional as F

def unshuffle(shuffled_tokens):
    dic = {}
    for k, v, in enumerate(shuffled_tokens):
        dic[v] = k
    unshuffle_index = []
    for i in range(len(shuffled_tokens)):
        unshuffle_index.append(dic[i])
    return unshuffle_index

class Conv_linear(nn.Module):
    def __init__(self, input_dim=0, hidden_dim=768, num_linear_layers=5):
        super(Conv_linear, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        if num_linear_layers > 1:
            self.linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_linear_layers)])

    def forward(self, x):
        x = self.linear1(x)
        x = nn.GELU()(x)
        if hasattr(self, 'linears'):
            for i in range(len(self.linears)):
                x = self.linears[i](x)
                x = nn.GELU()(x)
        return x

# class patch_2_embedding(nn.Module):
#     def __init__(self, embed_dim=768, patch_idm=96, droupout=0.1):
#         super(patch_2_embedding, self).__init__()
#         # self.embed_projection = nn.Linear(embed_dim, patch_idm)
#         self.patch_projection = nn.Linear(patch_idm, patch_idm)
#         self.dropout = nn.Dropout(droupout)
#         self.trans_layer = Conv_linear(96, 768, 1)
#
#     def forward(self, patches, embeddings, llm):
#         """
#         :param patches: 输入的 patches, 形状为 [B, V, P, D] -> [6, 307, 336, 96]
#         :param embeddings: 输入的 embeddings, 形状为 [100, 768]
#         :return: 每个 patch 的类别索引, 形状为 [B, V, P]
#         """
#         B, V, P, D = patches.shape  # B: batch size, V: variate数量, P: patch数量, D: patch长度
#         E = embeddings.shape[0]  # 类别数（0到99）
#         # print(patches.shape) # [6, 307, 336, 96]
#         patches = patches.reshape(-1, D)  # [B*V*P, 96]
#
#         patches = self.trans_layer(patches) # [B*V*P, 768]
#         # from [B*V*P, 768] to [B*V, P, 768]
#         patches = patches.reshape(B*V, P, -1) # [1842, 336, 768]
#         # 分别对每个batch的每个variate的每个patch进行llm
#         outputs = []
#         for i in range(0, patches.size(0), B):
#             # 取出当前 batch 的数据
#             batch = patches[i: i + B]  # [batch_size, P, D]
#             # 传入 llm 计算
#             output, _ = llm(inputs_embeds=batch)  # 假设 llm 输出 [batch_size * P, output_dim]
#
#             outputs.append(output.detach())  # 将输出保存到 outputs 中
#         outputs = torch.cat(outputs, dim=0)  # 拼接在第一个维度上
#         outputs = outputs.reshape(B, V, P, -1)  # [B, V, P, 768]
#
#         # Step 1: 线性投影 embeddings 和 patches
#         # projected_embeddings = self.embed_projection(embeddings)  # [100, 96]
#         embeddings = F.normalize(embeddings, dim=-1)  # 归一化
#
#         # patches = self.patch_projection(patches)  # [B, V, P, 96]
#         patches_outputs = F.normalize(outputs, dim=-1)  # 归一化
#
#         # Step 2: 计算余弦相似度
#         # 将 patches reshape 为 [B*V*P, D]，方便与 projected_embeddings 计算相似度
#         # patches_reshaped = patches.view(-1, D)  # [B*V*P, 96]
#         similarity = torch.matmul(patches_outputs, embeddings.T)  # [B*V*P, 100]
#
#         # Step 3: 找到每个 patch 最相似的类别
#         patch_classes = torch.argmax(similarity, dim=-1)  # [B*V*P]
#
#         # Step 4: reshape 回 [B, V, P]
#         patch_classes = patch_classes.view(B, V, P)
#         similarity = similarity.view(B, V, P, E)
#
#         return patch_classes, similarity

class patch_2_embedding(nn.Module):
    def __init__(self, embed_dim=768, patch_idm=96, droupout=0.1):
        super(patch_2_embedding, self).__init__()
        self.embed_projection = nn.Linear(embed_dim, patch_idm)
        self.patch_projection = nn.Linear(patch_idm, patch_idm)
        self.dropout = nn.Dropout(droupout)

    def forward(self, patches, embeddings):
        """
        :param patches: 输入的 patches, 形状为 [B, V, P, D] -> [6, 307, 336, 96]
        :param embeddings: 输入的 embeddings, 形状为 [100, 768]
        :return: 每个 patch 的类别索引, 形状为 [B, V, P]
        """
        B, V, P, D = patches.shape  # B: batch size, V: variate数量, P: patch数量, D: patch长度
        E = embeddings.shape[0]  # 类别数（0到99）

        # Step 1: 线性投影 embeddings 和 patches
        projected_embeddings = self.embed_projection(embeddings)  # [100, 96]
        projected_embeddings = F.normalize(projected_embeddings, dim=-1)  # 归一化

        patches = self.patch_projection(patches)  # [B, V, P, 96]
        patches = F.normalize(patches, dim=-1)  # 归一化

        # Step 2: 计算余弦相似度
        # 将 patches reshape 为 [B*V*P, D]，方便与 projected_embeddings 计算相似度
        patches_reshaped = patches.view(-1, D)  # [B*V*P, 96]
        similarity = torch.matmul(patches_reshaped, projected_embeddings.T)  # [B*V*P, 100]
        # Step 3: 找到每个 patch 最相似的类别
        patch_classes = torch.argmax(similarity, dim=-1)  # [B*V*P]
        # Step 4: reshape 回 [B, V, P]
        patch_classes = patch_classes.view(B, V, P)
        similarity = similarity.view(B, V, P, E)

        return patch_classes, similarity

class TSFormer(nn.Module):
    """An efficient unsupervised pre-training model for Time Series based on transFormer blocks. (TSFormer)"""

    def __init__(self, patch_size, in_channel, embed_dim, num_heads, mlp_ratio, dropout, num_token, mask_ratio, encoder_depth, decoder_depth, mode="pre-train", embed_path=None):
        super().__init__()
        assert mode in ["pre-train", "forecasting"], "Error mode."
        self.patch_size = patch_size
        self.in_channel = in_channel
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_token = num_token
        self.mask_ratio = mask_ratio
        self.encoder_depth = encoder_depth
        self.mode = mode
        self.mlp_ratio = mlp_ratio

        self.selected_feature = 0
        # patch_2_embedding
        if embed_path != None:
            self.patch_2_embedding = patch_2_embedding()
            self.out_patch_2_embedding = patch_2_embedding()
            self.word_embeddings = torch.load(embed_path)
            self.word_embeddings = self.word_embeddings.to("cuda")

        # norm layers
        self.encoder_norm = nn.LayerNorm(embed_dim)
        self.decoder_norm = nn.LayerNorm(embed_dim)

        # encoder specifics
        # # patchify & embedding
        self.patch_embedding = PatchEmbedding(patch_size, in_channel, embed_dim, norm_layer=None)

        # # positional encoding
        self.positional_encoding = PositionalEncoding(embed_dim, dropout=dropout)
        # # masking
        self.mask = MaskGenerator(num_token, mask_ratio)
        # encoder
        self.encoder = TransformerLayers(embed_dim, encoder_depth, mlp_ratio, num_heads, dropout)

        # decoder specifics
        # transform layer
        self.enc_2_dec_emb = nn.Linear(embed_dim, embed_dim, bias=True)
        # # mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        # # decoder
        self.decoder = TransformerLayers(embed_dim, decoder_depth, mlp_ratio, num_heads, dropout)

        # # prediction (reconstruction) layer
        self.output_layer = nn.Linear(embed_dim, patch_size)

        self.initialize_weights()

    def initialize_weights(self):
        # positional encoding
        nn.init.uniform_(self.positional_encoding.position_embedding, -.02, .02)
        # mask token
        trunc_normal_(self.mask_token, std=.02)

    # def encoding(self, long_term_history, llm, mask=True):
    def encoding(self, long_term_history, mask=True):
        """Encoding process of TSFormer: patchify, positional encoding, mask, Transformer layers.

        Args:
            long_term_history (torch.Tensor): Very long-term historical MTS with shape [B, N, 1, P * L],
                                                which is used in the TSFormer.
                                                P is the number of segments (patches).
            mask (bool): True in pre-training stage and False in forecasting stage.

        Returns:
            torch.Tensor: hidden states of unmasked tokens
            list: unmasked token index
            list: masked token index
        """

        batch_size, num_nodes, _, _ = long_term_history.shape # [6, 307, 1, 4032]

        # patchify and embed input
        patches = self.patch_embedding(long_term_history)     # B, N, d, P
        # print(patches.shape) # [6, 307, 96, 336]
        patches = patches.transpose(-1, -2)         # B, N, P, d
        # print(patches.shape) # [6, 307, 336, 96]

        # classes, _ = self.patch_2_embedding(patches, self.word_embeddings, llm) # [6, 307, 336]
        classes, similarity = self.patch_2_embedding(patches, self.word_embeddings) # [6, 307, 336]

        # positional embedding
        patches = self.positional_encoding(patches)


        # mask
        if mask:
            unmasked_token_index, masked_token_index = self.mask()
            encoder_input = patches[:, :, unmasked_token_index, :]
        else:
            unmasked_token_index, masked_token_index = None, None
            encoder_input = patches

        # encoding
        hidden_states_unmasked = self.encoder(encoder_input)
        hidden_states_unmasked = self.encoder_norm(hidden_states_unmasked).view(batch_size, num_nodes, -1, self.embed_dim)

        return hidden_states_unmasked, unmasked_token_index, masked_token_index, classes, similarity

    def decoding(self, hidden_states_unmasked, masked_token_index):
        """Decoding process of TSFormer: encoder 2 decoder layer, add mask tokens, Transformer layers, predict.

        Args:
            hidden_states_unmasked (torch.Tensor): hidden states of masked tokens [B, N, P*(1-r), d].
            masked_token_index (list): masked token index

        Returns:
            torch.Tensor: reconstructed data
        """
        batch_size, num_nodes, _, _ = hidden_states_unmasked.shape #[6, 307, 84, 96]
        # encoder 2 decoder layer
        hidden_states_unmasked = self.enc_2_dec_emb(hidden_states_unmasked) #[6, 307, 84, 96]

        # add mask tokens
        hidden_states_masked = self.positional_encoding(
            self.mask_token.expand(batch_size, num_nodes, len(masked_token_index), hidden_states_unmasked.shape[-1]),
            index=masked_token_index
            )

        hidden_states_full = torch.cat([hidden_states_unmasked, hidden_states_masked], dim=-2)   # B, N, P, d

        # decoding
        hidden_states_full = self.decoder(hidden_states_full)

        hidden_states_full = self.decoder_norm(hidden_states_full)

        # prediction (reconstruction)
        reconstruction_full = self.output_layer(hidden_states_full.view(batch_size, num_nodes, -1, self.embed_dim)) # [6, 307, 336, 12]

        return reconstruction_full

    def get_reconstructed_masked_tokens(self, reconstruction_full, real_value_full, unmasked_token_index, masked_token_index):
        """Get reconstructed masked tokens and corresponding ground-truth for subsequent loss computing.

        Args:
            reconstruction_full (torch.Tensor): reconstructed full tokens.
            real_value_full (torch.Tensor): ground truth full tokens.
            unmasked_token_index (list): unmasked token index.
            masked_token_index (list): masked token index.

        Returns:
            torch.Tensor: reconstructed masked tokens.
            torch.Tensor: ground truth masked tokens.
        """
        # get reconstructed masked tokens
        batch_size, num_nodes, _, _ = reconstruction_full.shape
        reconstruction_masked_tokens = reconstruction_full[:, :, len(unmasked_token_index):, :]     # B, N, r*P, d
        reconstruction_masked_tokens = reconstruction_masked_tokens.view(batch_size, num_nodes, -1).transpose(1, 2)     # B, r*P*d, N

        label_full = real_value_full.permute(0, 3, 1, 2).unfold(1, self.patch_size, self.patch_size)[:, :, :, self.selected_feature, :].transpose(1, 2)  # B, N, P, L
        label_masked_tokens = label_full[:, :, masked_token_index, :].contiguous() # B, N, r*P, d
        label_masked_tokens = label_masked_tokens.view(batch_size, num_nodes, -1).transpose(1, 2)  # B, r*P*d, N

        return reconstruction_masked_tokens, label_masked_tokens

    # def forward(self, history_data: torch.Tensor, future_data: torch.Tensor = None, batch_seen: int = None, epoch: int = None, llm=None, **kwargs) -> torch.Tensor:
    def forward(self, history_data: torch.Tensor, future_data: torch.Tensor = None, batch_seen: int = None, epoch: int = None, **kwargs) -> torch.Tensor:
        """feed forward of the TSFormer.
            TSFormer has two modes: the pre-training mode and the forecasting mode,
                                    which are used in the pre-training stage and the forecasting stage, respectively.

        Args:
            history_data (torch.Tensor): very long-term historical time series with shape B, L * P, N, 1.

        Returns:
            pre-training:
                torch.Tensor: the reconstruction of the masked tokens. Shape [B, L * P * r, N, 1]
                torch.Tensor: the ground truth of the masked tokens. Shape [B, L * P * r, N, 1]
                dict: data for plotting.
            forecasting:
                torch.Tensor: the output of TSFormer of the encoder with shape [B, N, L, 1].
        """
        # reshape
        # history_data = history_data.permute(0, 2, 3, 1)     # B, N, 1, L * P
        # feed forward

        if self.mode == "pre-train":
            # encoding
            # history_data [6, 307, 1, 4032] history_data分块后 [6, 307, 96, 336]
            # hidden_states_unmasked, unmasked_token_index, masked_token_index, classes = self.encoding(history_data, llm)
            hidden_states_unmasked, unmasked_token_index, masked_token_index, classes, _ = self.encoding(history_data)

            # classes [6, 307, 336]
            # decoding
            reconstruction_full = self.decoding(hidden_states_unmasked, masked_token_index)

            # for subsequent loss computing
            reconstruction_masked_tokens, label_masked_tokens = self.get_reconstructed_masked_tokens(reconstruction_full, history_data, unmasked_token_index, masked_token_index)
            # print(reconstruction_masked_tokens.shape) # [6, 3024, 307]
            # print(label_masked_tokens.shape) # [6, 3024, 307]
            # print(reconstruction_full.shape) # [6, 307, 336, 12]
            reconstruction_full = reconstruction_full.reshape(reconstruction_full.shape[0], reconstruction_full.shape[1],
                                                              reconstruction_full.shape[2] * reconstruction_full.shape[3])
            reconstruction_full = reconstruction_full.unsqueeze(-1) # [6, 307, 4032, 1]
            reconstruction_full = reconstruction_full.permute(0, 1, 3, 2) # [6, 307, 1, 4032]
            reconstruction_full_emb = self.patch_embedding(reconstruction_full) # [6, 307, 96, 336]
            reconstruction_full_emb = reconstruction_full_emb.transpose(-1, -2)  # B, N, P, d

            _, classes_pred = self.out_patch_2_embedding(reconstruction_full_emb, self.word_embeddings)
            # _, classes_pred = self.patch_2_embedding(reconstruction_full_emb, self.word_embeddings)
            return reconstruction_masked_tokens, label_masked_tokens, classes, classes_pred
        else:
            hidden_states_full, _, _, classes, _ = self.encoding(history_data, mask=False)

            return hidden_states_full, classes
