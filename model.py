import torch 
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32 #Number of heads for the queries
    n_kv_heads: Optional[int] = None #Number of heads for the K and V
    vocab_size: int = -1 #This will be set when we load the tokenizer
    multiple_of: int = 256 # Used to round FFN hidden size to a multiple (for hardware efficiency)
    ffn_dim_multiplier: Optional[float] = None # Multiplier for the hidden size of the feed forward network
    norm_eps: float = 1e-5

    #Needed for KV Cache
    # Maximum batch size and sequence length supported by KV cache
    max_batch_size: int = 32
    max_seq_len: int = 2048

    device: str = None




#input is the dim//n_heads which becomes head_dim, seq_len is the max_seq_len * 2. Why 2? 
def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device: str, theta: float = 10000.0):
    #the paper mentions that the dim must be even
    assert head_dim % 2 == 0, "dim must be even"

    # Build the theta parameter
    # According the formula theta_1 = 10000 ^ (-2(i-1)/dim) for i = [1,2,...dim/2] 
    # Shape: (head_dim/2)
    theta_numerator = torch.arange(0,head_dim,2).float() #start from zero so that we don't have to do i-1
    # Shape: (Head_Dim/2)
    theta = 1.0 / (theta ** (theta_numerator / head_dim)).to(device)

    # Construct the positions (the 'm' parameter)
    # Shape: (seq_len)
    m = torch.arange(seq_len).float().to(device)
    
    # we need to multiply each theta with each position using outer product

    # Shape: (Seq_len) outer product * (head_dim/2) -> (Seq_len, head_dim/2)
    # so for each position we will have a vector of size head_dim/2
    freqs = torch.outer(m, theta).float() 
    # [m1, m2, m3, ...] * [theta_1, theta_2, theta_3, ...] -> [m1*theta_1, m1*theta_2, m1*theta_3, ...m1*theta_d/2
    #                                                          m2*theta_1, m2*theta_2, m2*theta_3, ...m2*theta_d/2
    #                                                          ...        ...        ...        ...        
    #                                                          mN*theta_1, mN*theta_2, mN*theta_3, ...mN*theta_d/2]
    
    # we need to create the complex frequencies. Why?
    # We can compute complex numbers in the polar form c = R * exp(i*m*theta), where R = 1 as follows:
    # (Seq_Len, Head_Dim/2) -> (Seq_Len, Head_Dim/2)
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)

    return freqs_complex
    
    
def apply_rotary_embeddings(x: torch.Tensor, freqs_complex: torch.Tensor, device:str):
    # (B, Seq_Len, H, Head_Dim) - > (B, Seq_Len, H, Head_Dim/2)
    x_complex  = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))

    # (Seq_Len, Head_Dim/2) -> (1, Seq_Len, 1, Head_Dim/2)  (adding batch and head dimensions)
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
    # (B, Seq_Len, H, Head_Dim/2) * (1, Seq_Len, 1, Head_Dim/2) -> (B, Seq_Len, H, Head_Dim/2)
    x_rotated = x_complex * freqs_complex
    # (B, Seq_len, H, Head_dim/2) -> (B, Seq_len, H, Head_dim/2, 2)
    x_out = torch.view_as_real(x_rotated)
    # (B, Seq_len, H, Head_dim/2, 2) -> (B, Seq_len, H, Head_dim)
    x_out = x_out.reshape(*x.shape)
    return x_out


def repeat_kv(x: torch.Tensor, n_rep: int):
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    else: 
        # (B, Seq_Len, N_KV_Heads, Head_Dim)
        return (x[:, :, :, None, :]
        .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
        .reshape(batch_size,  seq_len, n_kv_heads * n_rep, head_dim))

class SelfAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        # Indicates the number of heads for the key and values
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        # Indicates the number of heads for the queries
        self.n_heads_q = args.n_heads
        # Indicates how many times the key and values should be repeated to mathc the head of the queries
        self.n_rep = self.n_heads_q // self.n_kv_heads
        # Indicates the dimension of each head
        self.head_dim = args.dim // self.n_heads_q

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias = False)
        self.wk = nn.Linear(args.dim, args.n_kv_heads * self.head_dim, bias = False)
        self.wv = nn.Linear(args.dim, args.n_kv_heads * self.head_dim, bias = False)
        self.wout = nn.Linear(args.n_heads * self.head_dim, args.dim, bias = False)


        self.caches_k = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim)).to(args.device)
        self.caches_v = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim)).to(args.device)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        batch_size, seq_len, _ = x.shape

        # Apply the Wq, Wk, Wv matrices to queries, keys and values
        # (B ,1, Dim) -> (B, 1, H_Q * head_dim)
        xq = self.wq(x)
        # (B ,1, Dim) -> (B, 1, H_KV * head_dim)
        xk = self.wk(x)
        xv = self.wv(x)

        # (B , 1, H_Q * Head_Dim) -> (B, 1, H_Q, Head_Dim)
        xq = xq.view(batch_size, seq_len, self.n_heads_q, self.head_dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        # (B , 1, H_KV * Head_Dim) -> (B, 1, H_KV, Head_Dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # Apply the rotary embeddings to queries and keys but not to values
        xq = apply_rotary_embeddings(xq, freqs_complex, device)
        xk = apply_rotary_embeddings(xk, freqs_complex, device)

        # Replace the entry in the cache for this token
        self.cache_k[:batch_size, start_pos:start_pos+seq_len] = xk
        self.cache_v[:batch_size, start_pos:start_pos+seq_len] = xv

        # Retrieve all the cached keys and values so far
        # (B, Seq_len_KV, H_KV, Head_Dim) 
        keys = self.cache_k[:batch_size, 0:start_pos+seq_len]
        values = self.cache_v[:batch_size, 0:start_pos+seq_len]


        # Repeat the heads of the K and V to reach the number of heads of the Q
        keys = repeat_kv(keys, self.n_rep)
        values = repeat_kv(values, self.n_rep)

        # (B, Seq_len, H_Q, Head_Dim) -> (B, H_Q, Seq_len, Head_Dim)
        xq = xq.transpose(1,2)
        # (B, Seq_len, H_KV, Head_Dim) -> (B, H_KV, Seq_len, Head_Dim)
        keys = keys.transpose(1,2)
        # (B, Seq_len, H_KV, Head_Dim) -> (B, H_KV, Seq_len, Head_Dim)
        values = values.transpose(1,2)

        # (B, H_Q, 1, Head_Dim) @ (B, H_K, Head_Dim, Seq_Len_KV) -> (B, H_Q, 1, Seq_len)
        scores = torch.matmul(xq, keys.transpose(-1,-2)) / (self.head_dim ** 0.5)
        scores = F.softmax(scores, dim = -1)

       # (B, H_Q, 1, Seq_len) @ (B, H_K, Seq_len_KV, Head_Dim) -> (B, H_Q, 1, Head_Dim)
       output = torch.matmul(scores, values)

       # (B, H_Q, 1, Head_Dim) -> (B, 1, H_Q, Head_Dim) -> (B, 1, Dim)
       output = (output.transpose(1,2).contiguous().view(batch_size, seq_len, -1))

       return self.wout(output)


class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        hidden_dim = args.dim * 4
        hidden_dim = int(2*hidden_dim/3) 
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * args.dim)
        # Round the hidden dimension to the nearest multiple of of multiple_of parameter
        hidden_dim  = args.multiple_of * ((hidden + args.multiple_of -1 )//args.multiple_of)
        
        self.w1 = nn.Linear(args.dim, hidden_dim, bias = False)
        self.w2 = nn.Linear(hidden_dim, args.dim, bias = False)
        self.w3 = nn.Linear(args.dim, hidden_dim, bias = False)

    def forward(self, x: torch.Tensor):
        swish = F.silu(self.w1(x))
        x_V  = self.w3(x)
        x = swish * x_V
        x = self.w2(x)
        return x

class EncoderBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.n_heads = args.n_heads
        self.head_dim = args.dim // self.n_heads

        self.attention = SelfAttention(args)
        self.feed_forward = FeedForward(args)

        # Normalization before the self attention
        self.attention_norm = RMSNorm(args.dim, eps = args.norm_eps)
        # Normalization before the feed forward

        self.ffn_norm = RMSNorm(args.dim, eps = args.norm_eps)
    
    def forward(self,x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        h = x + self.attention.forward(self.attention_norm(x), start_pos, freqs_complex)
        output = h + self.feed_forward.forward(self.ffn_norm(h))
        return output

        
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        #the gamma parameter
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor):
        # (B, Seq_len, Dim) 
        # rsqrt: 1 / sqrt(x)
        return x * rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor):

        return self.weight * self._norm(x)


#This is the main transformer class, skeleton of the model
class Transformer(nn.Module):

    def __init__(self, args: ModelArgs) -> None: #model args are the arguments for the model like dim, n_layers, n_heads, etc
        super().__init__()

        assert args.vocab_size != -1, "Vocab size must be set"

        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers =args.n_layers
        self.tok_embeddings = nn.Embedding(self.vocab_size, args.dim) #we create embedding for each token in the vocabulary of dimension args.dim

        self.layers = nn.ModuleList() #create a list of transformer blocks
        for _ in range(args.n_layers): #append each transformer block to the list
            self.layers.append(EncoderBlock(args)) #passing the model args to each transformer block


        self.norm = RMSNorm(args.dim, eps = args.norm_eps)
        self.output = nn.Linear(args.dim, self.vocab_size, bias = False)

        #Precompute the frequencies for the positional encoding (m, theta)
        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim // self.args.n_heads, self.args.max_seq_len *2, device = self.args.device )

    def forward(self, tokens:torch.Tensor, start_pos: int):
        #tokens: (B, Seq_Len)
        #sequence length should be 1 since we need to use only the last token for KV cache
        batch_size, seq_len = tokens.shape
        assert seq_len == 1, "Only one token at a time can be processed (KV cache)"

        # (B, Seq_Len) -> (B, Seq_Len, Dim)
        h = self.tok_embeddings(tokens) # we create embedding for each token

        # Retrieve precomputed RoPE frequencies for current token position(s)
        freqs_complex = self.freqs_complex[start_pos:start_pos + seq_len]

        # Consecutively apply all the transformer blocks
        for layer in self.layers:
            h = layer(h, start_pos, freqs_complex) # h is the previous hidden state, start_pos is the current position, freqs_complex is the positional encoding
        h = self.norm(h) #apply layer norm to the hidden state

        output = self.output(h).float()
        return output
