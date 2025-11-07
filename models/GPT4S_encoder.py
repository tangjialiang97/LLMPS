# 原版
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers import GPT2Tokenizer
from einops import rearrange
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
from peft import get_peft_model, LoraConfig, TaskType
from models.GPT2_arch import AccustumGPT2Model
from models.Attention import MultiHeadAttention
from models.cnn import Res2Net1D
from models.revin import RevIN
from encoder import TSFormer
from math import sqrt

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

class Model(nn.Module):
    def __init__(self, configs, device):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=configs.r,
            lora_alpha=configs.lora_alpha,
            lora_dropout=configs.lora_dropout,
            target_modules=["c_attn"]
        )
        self.description = 'The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment.'
        self.task_name = configs.task_name
        self.is_first = True
        self.log_fine_name = configs.log_fine_name
        self.gpt2 = AccustumGPT2Model.from_pretrained('your_model_path/gpt2',
                                                      output_attentions=True,
                                                      output_hidden_states=True)  # loads a pretrained GPT-2 base model
        self.gpt2_text = AccustumGPT2Model.from_pretrained('your_model_path/gpt2',
                                                           output_attentions=True,
                                                           output_hidden_states=True)  # loads a pretrained GPT-2 base model


        self.rev_in = RevIN(configs.enc_in)
        # print('config' , configs)
        self.task_type = configs.model_id
        print('model_id ', self.task_type)
        self.gpt2.h = self.gpt2.h[:configs.gpt_layers]
        self.gpt2_text.h = self.gpt2_text.h[:configs.gpt_layers]
        self.gpt2 = get_peft_model(self.gpt2, peft_config)
        self.tokenizer = GPT2Tokenizer.from_pretrained(
            'your_model_path/gpt2',
            trust_remote_code=True,
            local_files_only=True
        )
        for i, (name, param) in enumerate(self.gpt2.named_parameters()):
            if 'ln' in name or 'wpe' in name or 'lora' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        for i, (name, param) in enumerate(self.gpt2_text.named_parameters()):
            if 'wpe' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        if 'randomInit' in self.task_type:
            # torch.nn.init.xavier_uniform_(self.linear.weight)
            for i, (name, param) in enumerate(self.gpt2.named_parameters()):
                if 'h.5.attn.c_attn.weight' == name:
                    print(param)
            del self.gpt2
            self.gpt2 = GPT2Model(GPT2Config())
            self.gpt2.h = self.gpt2.h[:configs.gpt_layers]

            for i, (name, param) in enumerate(self.gpt2.named_parameters()):
                if 'h.5.attn.c_attn.weight' == name:  print(param)
                param.requires_grad = True

        self.time_proj = nn.ModuleList(
            [nn.Linear(configs.d_model, configs.d_model, bias=False) for _ in range(configs.gpt_layers + 1)])

        self.text_proj = nn.ModuleList(
            [nn.Linear(configs.d_model, configs.d_model, bias=False) for _ in range(configs.gpt_layers + 1)])
        word_embedding = torch.tensor(torch.load(configs.word_embedding_path)).to(device=device)
        self.in_layer = Conv_linear(configs.seq_len, configs.d_model, 1)

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.out_layer = nn.Linear(configs.d_model, configs.pred_len)
        elif self.task_name == 'classification':
            self.out_layer = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)
        elif self.task_name == 'imputation':
            self.out_layer = nn.Linear(configs.d_model, configs.seq_len)
        elif self.task_name == 'anomaly_detection':
            self.out_layer = nn.Linear(configs.d_model, configs.seq_len)

        for layer in (self.gpt2_text, self.gpt2, self.in_layer, self.out_layer, self.time_proj, self.text_proj):
            layer.to(device=device)
            layer.train()


        if 'llm_to_enc_conv_gpt' in self.task_type:
            self.ts_encoder = TSFormer(patch_size=24, in_channel=1, embed_dim=96,
                                       num_heads=4, mlp_ratio=4, dropout=0.1, num_token=4032 / 24,
                                       mask_ratio=0.75, encoder_depth=4, decoder_depth=1, mode='forecasting',
                                       embed_path='your_model_path/clean_word_embeddings.pt')
            ts_encoder_path = configs.ts_encoder_path
            self.word_embedding = torch.tensor(torch.load('your_model_path/clean_word_embeddings.pt')).to(device=device)
            self.related_words = torch.load('your_model_path/clean_related_words.pt')

            del self.in_layer
            self.in_layer = Conv_linear(configs.seq_len, configs.d_model, 1)

            self.basic_conv = Res2Net1D(configs.enc_in, 64, 2, 16)
            self.basic_conv.to(device=device)
            self.basic_conv.train()

            self.ts_encoder.load_state_dict(torch.load(ts_encoder_path)['model_state_dict'])
            self.ts_encoder.to(device=device)
            self.ts_encoder.eval()
            self.in_layer.to(device=device)
            self.in_layer.train()



        self.cnt = 0

    def forecast(self, x):

        B, L, M = x.shape

        x = self.rev_in(x, 'norm')

        x = rearrange(x, 'b l m -> b m l')

       
        outputs_time1 = self.in_layer(x)
   

        if 'llm_to_enc_conv_gpt' in self.task_type:
            if self.is_first: print('Orig--', self.task_type); self.is_first = False
            BS, NS, LS = x.shape
            x = x.reshape(BS, NS, 1, LS)
            outputs_text1 = self.ts_encoder(x)
           
            outputs_text1 = outputs_text1.reshape(outputs_text1.shape[0], outputs_text1.shape[1], outputs_text1.shape[2]*outputs_text1.shape[3])
            outputs_time1 = self.basic_conv(outputs_time1) 
            outputs_time, intermidiate_feat_time = self.gpt2(inputs_embeds=outputs_time1)
        
            outputs_text, intermidiate_feat_text = self.gpt2_text(inputs_embeds=outputs_text1)
        
            # residue connection
            outputs_time += outputs_time1
            outputs_text += outputs_text1
    
            outputs_time = self.out_layer(outputs_time[:, -M:, :])
            outputs_text = self.out_layer(outputs_text[:, -M:, :])
        
            outputs_time = rearrange(outputs_time, 'b m l -> b l m')
            outputs_text = rearrange(outputs_text, 'b m l -> b l m')
        
            outputs_time = self.rev_in(outputs_time, 'denorm')
            outputs_text = self.rev_in(outputs_text, 'denorm')
            outputs_time = (outputs_time + outputs_text) / 2
            return {
                'outputs_text': outputs_text,
                'outputs_time': outputs_time,
                'intermidiate_time': intermidiate_feat_time,
                'intermidiate_text': intermidiate_feat_text,
            }