# -*- coding:utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _default_cheb_polynomial_cos(K: int) -> np.ndarray:
    x = [np.cos((j + 0.5) * np.pi / (K + 1)) for j in range(K)]
    cos_cheb = np.zeros((K, K), dtype=np.float32)
    for j in range(K):
        cos_cheb[j, 0] = 1.0
        if K > 1:
            cos_cheb[j, 1] = x[j]
        for i in range(2, K):
            cos_cheb[j, i] = 2.0 * x[j] * cos_cheb[j, i - 1] - cos_cheb[j, i - 2]
    return cos_cheb


try:
    from lib.utils import scaled_Laplacian, cheb_polynomial, cheb_polynomial_cos
except ImportError:
    cheb_polynomial_cos = _default_cheb_polynomial_cos


class Spatial_Attention_layer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """
    def __init__(self, DEVICE, in_features, out_features, alpha, concat=True):
        super(Spatial_Attention_layer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat
        
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(2 * out_features, 1))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h):
        Wh = torch.matmul(h, self.W)                            # h.shape: (N, in_features), Wh.shape: (N, out_features)
        e = self._prepare_attentional_mechanism_input(Wh)       # e (b, N, N)
        attention = torch.sigmoid(e)
        attention = F.softmax(attention, dim=1)             
        h_prime = torch.matmul(attention, Wh)               
        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        e = Wh1 + Wh2.permute(0,2,1)
        return self.leakyrelu(e)




class Spatial_Transformer_layer(nn.Module):
    '''
    Compute the output base on the asigned weight of Spatial Attention layer
    '''
    def __init__(self, DEVICE, in_channels, out_features, nheads = 1, alpha = 0.2):

        super(Spatial_Transformer_layer, self).__init__()
        self.nheads = int(nheads)
        self.D = out_features // nheads         # output of each attention head
        self.attentions = nn.ModuleList(
            [Spatial_Attention_layer(DEVICE, in_channels, self.D, alpha) for _ in range(nheads)]
        )
        self.out_att = Spatial_Attention_layer(DEVICE, nheads * self.D, out_features, alpha, concat = False)

    def forward(self, x):
        '''
        :param x: (batch_size, N, F * T)
        :return:  (batch_size, N, F * T)
        '''
        x = torch.cat([att(x) for att in self.attentions], dim=2)
        x = F.relu(self.out_att(x))    
        return x





class Temporal_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, out_channels, num_of_timesteps):
        super(Temporal_Attention_layer, self).__init__()
        self.U1 = nn.Parameter(torch.empty(in_channels, out_channels))
        self.U2 = nn.Parameter(torch.empty(out_channels))
        self.U3 = nn.Parameter(torch.empty(in_channels))
        self.be = nn.Parameter(torch.empty(1, num_of_timesteps, num_of_timesteps))
        self.Ve = nn.Parameter(torch.empty(num_of_timesteps, num_of_timesteps))

    def forward(self, x):
        '''
        :param x: (batch_size, N, F_in, T)
        :return: (B, T, T)
        '''
        _, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 1, 2), self.U1), self.U2)
        rhs = torch.matmul(self.U3, x)  # (F)(B,N,F,T)->(B, N, T)
        product = torch.matmul(lhs, rhs)  # (B,T,N)(B,N,T)->(B,T,T)
        E = torch.matmul(self.Ve, torch.sigmoid(product + self.be))  # (B, T, T)
        E_normalized = F.softmax(E, dim=1)

        return E_normalized             # (B, T, T)



class cheb_interpolation_conv(nn.Module):
    '''
    K-order chebyshev graph convolution with interpolation (ChebNet II)
    '''

    def __init__(self, DEVICE, K, cheb_poly_xj, in_channels, out_channels):
        '''
        :param K: int
        :param in_channles: int, num of channels in the input sequence
        :param out_channels: int, num of channels in the output sequence
        '''
        super(cheb_interpolation_conv, self).__init__()
        self.K = K
        if isinstance(cheb_poly_xj, torch.Tensor):
            self.register_buffer("cheb_poly_xj", cheb_poly_xj.clone().detach().float())
        else:
            self.register_buffer("cheb_poly_xj", torch.as_tensor(cheb_poly_xj, dtype=torch.float32))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = DEVICE
        self.Gamma = nn.ParameterList(
            [nn.Parameter(torch.empty(in_channels, out_channels)) for _ in range(K)]
        )

    @staticmethod
    def _build_l_tilde_coo(
        num_nodes: int,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        diag: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble coalesced `(N, N)` sparse COO `L_tilde` for deterministic zero-gather SpMM."""
        dev = diag.device
        dt = diag.dtype
        diag_idx = torch.arange(num_nodes, device=dev, dtype=torch.long)
        diag_pairs = torch.stack([diag_idx, diag_idx], dim=0)
        if edge_index.numel() > 0:
            src = edge_index[0]
            dst = edge_index[1]
            idx_all = torch.cat([diag_pairs, torch.stack([dst, src], dim=0)], dim=1)
            val_all = torch.cat([diag, edge_weight], dim=0)
        else:
            idx_all = diag_pairs
            val_all = diag
        if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
            with torch.sparse.check_sparse_tensor_invariants(False):
                return torch.sparse_coo_tensor(
                    idx_all, val_all, size=(num_nodes, num_nodes), device=dev, dtype=dt
                ).coalesce()
        return torch.sparse_coo_tensor(
            idx_all, val_all, size=(num_nodes, num_nodes), device=dev, dtype=dt
        ).coalesce()

    @staticmethod
    def _sparse_l_tilde_matmul(
        signal_bt_n_f: torch.Tensor,
        l_tilde_coo: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `L_tilde @ X` via deterministic cuSPARSE/CPU SpMM for `X: (B_T, N, F_in)`."""
        bt, num_nodes, f_in = signal_bt_n_f.shape
        if num_nodes == 0:
            return signal_bt_n_f
        x_2d = signal_bt_n_f.permute(1, 0, 2).reshape(num_nodes, bt * f_in)
        y_2d = torch.sparse.mm(l_tilde_coo, x_2d)
        return y_2d.view(num_nodes, bt, f_in).permute(1, 0, 2).contiguous()

    def forward(self, x, cheb_polynomials):
        '''
        Chebyshev graph convolution operation (supports both dense `[T_0..T_{K-1}]` and sparse
        `(edge_index, edge_weight, diag)` scaled Laplacian with bit-equivalent 3-term recurrence).
        :param x: (batch_size, N, F_in, T)
        :return: (batch_size, N, F_out, T)
        '''
        batch_size, num_of_vertices, in_channels, num_of_timesteps = x.shape

        # Precompute `lhs_k = sum_{j=0}^{K-1} Gamma[j] * T_k(x_j)` of shape `(K, F_in, F_out)`.
        gamma_stack = torch.stack([g for g in self.Gamma], dim=0)  # (K, F_in, F_out)
        tk_xj = self.cheb_poly_xj.to(device=x.device, dtype=x.dtype)  # (K, K): [j, k]
        lhs_all = torch.einsum("jio,jk->kio", gamma_stack, tk_xj)  # (K, F_in, F_out)

        is_sparse_tuple = (
            isinstance(cheb_polynomials, tuple)
            and len(cheb_polynomials) == 3
            and isinstance(cheb_polynomials[0], torch.Tensor)
            and cheb_polynomials[0].ndim == 2
            and cheb_polynomials[0].shape[0] == 2
            and (cheb_polynomials[1].ndim == 1)
        )

        if is_sparse_tuple:
            ei, ew, diag = cheb_polynomials
            ei = ei.to(device=x.device, dtype=torch.long)
            ew = ew.to(device=x.device, dtype=x.dtype)
            diag = diag.to(device=x.device, dtype=x.dtype)
            l_tilde_coo = self._build_l_tilde_coo(num_of_vertices, ei, ew, diag)

            # Vectorize across `(B * T, N, F_in)` for fast, deterministic sparse Chebyshev recurrence.
            x_btnf = x.permute(0, 3, 1, 2).reshape(
                batch_size * num_of_timesteps, num_of_vertices, in_channels
            )
            t_prev2 = x_btnf  # T_0(L_tilde) X = X
            acc = torch.matmul(t_prev2, lhs_all[0])
            if self.K >= 2:
                t_prev1 = self._sparse_l_tilde_matmul(x_btnf, l_tilde_coo)  # T_1(L_tilde) X = L_tilde X
                acc = acc + torch.matmul(t_prev1, lhs_all[1])
                for k in range(2, self.K):
                    t_curr = 2.0 * self._sparse_l_tilde_matmul(t_prev1, l_tilde_coo) - t_prev2
                    acc = acc + torch.matmul(t_curr, lhs_all[k])
                    t_prev2, t_prev1 = t_prev1, t_curr

            out = acc.view(batch_size, num_of_timesteps, num_of_vertices, self.out_channels).permute(
                0, 2, 3, 1
            )
            return F.relu((2.0 / float(self.K + 1)) * out)

        outputs = []
        for time_step in range(num_of_timesteps):
            graph_signal = x[:, :, :, time_step]  # (b, N, F_in)
            output = torch.zeros(
                (batch_size, num_of_vertices, self.out_channels),
                device=x.device,
                dtype=x.dtype,
            )
            for k in range(self.K):
                T_k = cheb_polynomials[k].to(device=x.device, dtype=x.dtype)
                rhs = graph_signal.permute(0, 2, 1).matmul(T_k).permute(0, 2, 1)
                output = output + rhs.matmul(lhs_all[k])
            outputs.append(output.unsqueeze(-1))

        return F.relu((2.0 / float(self.K + 1)) * torch.cat(outputs, dim=-1))


class COAT_block(nn.Module):

    def __init__(
        self,
        DEVICE,
        in_channels,
        K,
        nb_chev_filter,
        nb_time_filter,
        time_strides,
        cheb_poly_xj,
        num_of_timesteps,
        n_heads: int = 3,
    ):
        super(COAT_block, self).__init__()

        self.nb_chev_filter = nb_chev_filter
        self.nb_time_filter = nb_time_filter
        self.n_heads = int(n_heads)

        self.cheb_conv_inter = cheb_interpolation_conv(DEVICE, K, cheb_poly_xj, in_channels, nb_chev_filter)
        self.SAt = Spatial_Transformer_layer(
            DEVICE,
            nb_chev_filter * num_of_timesteps,
            nb_chev_filter * num_of_timesteps,
            nheads=self.n_heads,
            alpha=0.1,
        )
        

        self.time_conv = nn.Conv2d(nb_chev_filter, nb_time_filter, kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1))
        self.TAt = Temporal_Attention_layer(DEVICE, nb_time_filter, nb_time_filter, num_of_timesteps)

        self.residual_conv = nn.Conv2d(in_channels, nb_time_filter, kernel_size=(1, 1), stride=(1, time_strides))

        self.ln = nn.LayerNorm(nb_time_filter)  


        self.backcast_conv = nn.Conv2d(nb_chev_filter, nb_time_filter, kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1))
        self.forcast_conv = nn.Conv2d(nb_chev_filter, nb_time_filter, kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1))

    def forward(self, x, cheb_polynomials ):
        '''
        :param x: (batch_size, N, F_in, T)
        :return: (batch_size, N, nb_time_filter, T)
        '''
        batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        # GCN
        spatial_gcn = self.cheb_conv_inter(x, cheb_polynomials)     # (b,N,F,T)

        # STransformer
        gcn_SAt = self.SAt(spatial_gcn.reshape(batch_size, num_of_vertices, -1)).reshape(batch_size, num_of_vertices, self.nb_chev_filter, num_of_timesteps)      # (b,N,F,T) -> (b,N,F*T) -> (b,N,F*T) -> (b,N,F,T)

        # TCN
        temporal_conv = self.time_conv(gcn_SAt.permute(0, 2, 1, 3))        # (b,F,N,T)
        temporal_conv = temporal_conv.permute(0, 2, 1, 3)           # (b,F,N,T) -> (b,N,F,T)
  
        # TTransformer
        temporal_At = self.TAt(temporal_conv)       # (b,N,F,T) -> (b,T,T)
        tcn_TAt = torch.matmul(temporal_conv.reshape(batch_size, -1, num_of_timesteps), temporal_At).reshape(batch_size, num_of_vertices, self.nb_time_filter, num_of_timesteps)   # (b,N,F,T)

        # residual shortcut
        x_residual = self.residual_conv(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)  
        result = self.ln(F.relu(x_residual + tcn_TAt).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        
        # (b,N,F,T)->(b,T,N,F) -ln-> (b,T,N,F)->(b,N,F,T)

        # Backcast and Forecast
        # (b,N,F,T) -> (b,F,N,T) -> (b,N,F,T)
        backcast = self.backcast_conv(result.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        forecast = self.forcast_conv(result.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) 

        # return result
        return backcast, forecast        



class COAT_submodule(nn.Module):

    def __init__(
        self,
        DEVICE,
        nb_block,
        in_channels,
        K,
        nb_chev_filter,
        nb_time_filter,
        time_strides,
        cheb_poly_xj,
        num_for_predict,
        len_input,
        n_heads: int = 3,
    ):
        super(COAT_submodule, self).__init__()

        self.BlockList = nn.ModuleList(
            [
                COAT_block(
                    DEVICE,
                    in_channels,
                    K,
                    nb_chev_filter,
                    nb_time_filter,
                    time_strides,
                    cheb_poly_xj,
                    len_input,
                    n_heads=n_heads,
                )
            ]
        )

        self.BlockList.extend(
            [
                COAT_block(
                    DEVICE,
                    nb_time_filter,
                    K,
                    nb_chev_filter,
                    nb_time_filter,
                    1,
                    cheb_poly_xj,
                    len_input // time_strides,
                    n_heads=n_heads,
                )
                for _ in range(nb_block - 1)
            ]
        )

        self.final_conv = nn.Conv2d(
            int(len_input / time_strides), num_for_predict, kernel_size=(1, nb_time_filter)
        )
        self.nb_time_filter = nb_time_filter
        self.DEVICE = DEVICE
        if DEVICE is not None:
            self.to(DEVICE)

    def forward(self, x, cheb_polynomials):
        '''
        :param x: (B, N_nodes, F_in, T_in)
        :return: (B, N_nodes, T_out)
        '''
        z = torch.zeros(
            (x.shape[0], x.shape[1], self.nb_time_filter, x.shape[3]),
            device=x.device,
            dtype=x.dtype,
        )
        
        for i, block in enumerate(self.BlockList):

            x_l, h = block(x , cheb_polynomials)     # x_l : backcast, z : forecast, 
            if x.shape[2] != x_l.shape[2] and x.shape[2] != 1:
                x_proj = block.residual_conv(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
                x = x_proj - x_l
            else:
                x = x - x_l
            z = z + h

        output = self.final_conv(z.permute(0, 3, 1, 2))[:, :, :, -1].permute(0, 2, 1)

        return output

    def feature(self, x, cheb_polynomials):
        '''
        :param x: (B, N_nodes, F_in, T_in)
        :return: (B, N_nodes, F, T_in)
        '''
        z = torch.zeros(
            (x.shape[0], x.shape[1], self.nb_time_filter, x.shape[3]),
            device=x.device,
            dtype=x.dtype,
        )

        for block in self.BlockList:

            x_l, h = block(x , cheb_polynomials)     # x_l : backcast, z : forecast, 
            if x.shape[2] != x_l.shape[2] and x.shape[2] != 1:
                x_proj = block.residual_conv(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
                x = x_proj - x_l
            else:
                x = x - x_l
            z = z + h

        return z



def make_model(
    DEVICE,
    nb_block,
    in_channels,
    K,
    nb_chev_filter,
    nb_time_filter,
    time_strides,
    num_for_predict,
    len_input,
    n_heads: int = 3,
):
    Tk_xj = cheb_polynomial_cos(K)
    cheb_poly_xj = torch.from_numpy(Tk_xj).float()
    if DEVICE is not None:
        cheb_poly_xj = cheb_poly_xj.to(DEVICE)

    model = COAT_submodule(
        DEVICE,
        nb_block,
        in_channels,
        K,
        nb_chev_filter,
        nb_time_filter,
        time_strides,
        cheb_poly_xj,
        num_for_predict,
        len_input,
        n_heads=n_heads,
    )

    for name, p in model.named_parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        elif name.endswith(".ln.weight"):
            nn.init.ones_(p)
        elif name.endswith(".bias"):
            nn.init.zeros_(p)
        else:
            nn.init.normal_(p, mean=0.0, std=0.02)

    return model
