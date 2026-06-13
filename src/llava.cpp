#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_resize2.h"

#include <iostream>
#include <fstream>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h> 
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// ----------------------------------------------------------------------------
// 1. Configuration & State
// ----------------------------------------------------------------------------
struct Config {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
    int vit_dim, vit_hidden_dim, vit_layers, vit_heads, image_size, patch_size, num_patches;
    int quant_type; // 0 = FP32, 1 = INT8
};

// Unified weight structure to handle both FP32 and INT8
struct MatMulWeight {
    void* data;       // float* if FP32, int8_t* if INT8
    float* scales;    // nullptr if FP32, per-row scales if INT8
    int rows, cols;
};

struct TransformerWeights {
    MatMulWeight token_embedding;
    MatMulWeight rms_att_weight, wq, wk, wv, wo, rms_ffn_weight, w1, w2, w3, rms_final, wcls;
    
    // ViT uses LayerNorm, not RMSNorm
    float* vit_ln1_w, *vit_ln1_b, *vit_ln2_w, *vit_ln2_b, *vit_ln_final_w, *vit_ln_final_b;
    MatMulWeight vit_patch_embed, vit_wq, vit_wk, vit_wv, vit_wo, vit_fc1, vit_fc2;
    float* vit_pos_embed, *vit_class_embed;
    
    // LLaVA 1.5 uses a 2-layer MLP projector
    MatMulWeight proj1, proj2;
    float* proj1_b, *proj2_b;
};

struct RunState {
    float *x, *xb, *xb2, *q, *k, *v, *att, *logits;
    float *vit_x, *vit_q, *vit_k, *vit_v, *vit_att;
    // KV Cache: [n_layers, seq_len, n_kv_heads * head_size]
    float *key_cache, *value_cache; 
};

// ----------------------------------------------------------------------------
// 2. Memory & Math Utilities
// ----------------------------------------------------------------------------
void* malloc_map_file(const char* filename, size_t* filesize) {
    int fd = open(filename, O_RDONLY);
    struct stat sb; fstat(fd, &sb); *filesize = sb.st_size;
    void* data = mmap(NULL, *filesize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd); return data;
}

void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

void rmsnorm(float* o, float* x, float* weight, int size) {
    float ss = 0.0f;
    for (int i = 0; i < size; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / size + 1e-5f);
    for (int i = 0; i < size; i++) o[i] = weight[i] * (ss * x[i]);
}

void layernorm(float* o, float* x, float* w, float* b, int size) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < size; i++) mean += x[i];
    mean /= size;
    for (int i = 0; i < size; i++) var += (x[i] - mean) * (x[i] - mean);
    var = 1.0f / sqrtf(var / size + 1e-5f);
    for (int i = 0; i < size; i++) o[i] = w[i] * (var * (x[i] - mean)) + b[i];
}

void rope(float* x, int dim, int head_size, int pos) {
    for (int i = 0; i < dim; i += 2) {
        int head_dim = i % head_size;
        float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
        float val = pos * freq;
        float fcr = cosf(val), fci = sinf(val);
        float v0 = x[i], v1 = x[i+1];
        x[i]   = v0 * fcr - v1 * fci;
        x[i+1] = v0 * fci + v1 * fcr;
    }
}

// ----------------------------------------------------------------------------
// 3. The Core: Quantized & FP32 Matrix Multiplication
// ----------------------------------------------------------------------------
void matmul(float* xout, const float* x, const MatMulWeight* w) {
    int n = w->rows, d = w->cols;
    if (w->scales == nullptr) { // FP32 Path
        for (int i = 0; i < n; i++) {
            float sum = 0.0f;
            const float* row = &((float*)w->data)[i * d];
            for (int j = 0; j < d; j++) sum += row[j] * x[j];
            xout[i] = sum;
        }
    } else { // INT8 Path
        for (int i = 0; i < n; i++) {
            float sum = 0.0f;
            const int8_t* row = &((int8_t*)w->data)[i * d];
            float scale = w->scales[i];
            // Note: In production, replace this loop with AVX2 _mm256_maddubs_epi16 
            // or AVX-VNNI _mm256_dpbusd_epi32 for massive speedups.
            for (int j = 0; j < d; j++) sum += (float)row[j] * x[j];
            xout[i] = sum * scale;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Vision Transformer (ViT) Forward Pass
// ----------------------------------------------------------------------------
void vit_forward(float* image_input, Config* p, TransformerWeights* w, RunState* s) {
    int patch_dim = p->patch_size * p->patch_size * 3;
    int num_patches = (p->image_size / p->patch_size) * (p->image_size / p->patch_size);
    int seq_len = num_patches + 1; // +1 for CLS token

    // 1. Patch Embedding (Treat Conv2d as a MatMul for simplicity)
    for (int i = 0; i < num_patches; i++) {
        float* patch = &image_input[i * patch_dim];
        float* out = &s->vit_x[(i + 1) * p->vit_dim]; // +1 offset for CLS
        matmul(out, patch, &w->vit_patch_embed);
    }
    // Add CLS token and Position Embeddings
    memcpy(s->vit_x, w->vit_class_embed, p->vit_dim * sizeof(float));
    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < p->vit_dim; j++) {
            s->vit_x[i * p->vit_dim + j] += w->vit_pos_embed[i * p->vit_dim + j];
        }
    }

    // 2. ViT Transformer Layers
    for (int l = 0; l < p->vit_layers; l++) {
        // Attention Block
        float* ln1_out = s->vit_q; // Reuse buffers
        for(int i=0; i<seq_len*p->vit_dim; i++) ln1_out[i] = s->vit_x[i]; // Temp copy
        
        // Apply LayerNorm per token
        for(int t=0; t<seq_len; t++) {
            layernorm(&ln1_out[t*p->vit_dim], &s->vit_x[t*p->vit_dim], 
                      w->vit_ln1_w, w->vit_ln1_b, p->vit_dim);
        }

        // QKV MatMul (ViT doesn't use GQA, n_heads == n_kv_heads)
        for(int t=0; t<seq_len; t++) {
            matmul(&s->vit_q[t*p->vit_dim], &ln1_out[t*p->vit_dim], &w->vit_wq);
            matmul(&s->vit_k[t*p->vit_dim], &ln1_out[t*p->vit_dim], &w->vit_wk);
            matmul(&s->vit_v[t*p->vit_dim], &ln1_out[t*p->vit_dim], &w->vit_wv);
        }

        // Multi-Head Attention (No RoPE in standard CLIP ViT)
        int head_size = p->vit_dim / p->vit_heads;
        for (int h = 0; h < p->vit_heads; h++) {
            for (int t = 0; t < seq_len; t++) {
                float* q_head = &s->vit_q[t * p->vit_dim + h * head_size];
                float score_max = -1e9f;
                
                // Calculate attention scores
                for (int tt = 0; tt < seq_len; tt++) {
                    float* k_head = &s->vit_k[tt * p->vit_dim + h * head_size];
                    float score = 0.0f;
                    for (int i = 0; i < head_size; i++) score += q_head[i] * k_head[i];
                    score /= sqrtf(head_size);
                    s->vit_att[tt] = score;
                    if (score > score_max) score_max = score;
                }
                softmax(s->vit_att, seq_len);

                // Weighted sum of Values
                float* out_head = &s->vit_x[t * p->vit_dim + h * head_size];
                memset(out_head, 0, head_size * sizeof(float));
                for (int tt = 0; tt < seq_len; tt++) {
                    float* v_head = &s->vit_v[tt * p->vit_dim + h * head_size];
                    float a = s->vit_att[tt];
                    for (int i = 0; i < head_size; i++) out_head[i] += a * v_head[i];
                }
            }
        }
        
        // Output projection + Residual
        for(int t=0; t<seq_len; t++) {
            matmul(ln1_out, &s->vit_x[t*p->vit_dim], &w->vit_wo); // reuse ln1_out as temp
            for(int i=0; i<p->vit_dim; i++) s->vit_x[t*p->vit_dim + i] += ln1_out[i];
        }

        // FFN Block (GELU activation)
        for(int t=0; t<seq_len; t++) {
            layernorm(ln1_out, &s->vit_x[t*p->vit_dim], w->vit_ln2_w, w->vit_ln2_b, p->vit_dim);
            matmul(s->vit_att, ln1_out, &w->vit_fc1); // fc1
            
            // GELU Activation
            for(int i=0; i<p->vit_hidden_dim; i++) {
                float x = s->vit_att[i];
                s->vit_att[i] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
            }
            
            matmul(ln1_out, s->vit_att, &w->vit_fc2); // fc2
            for(int i=0; i<p->vit_dim; i++) s->vit_x[t*p->vit_dim + i] += ln1_out[i]; // Residual
        }
    }

    // 3. Final LayerNorm
    for(int t=0; t<seq_len; t++) {
        layernorm(&s->vit_x[t*p->vit_dim], &s->vit_x[t*p->vit_dim], 
                  w->vit_ln_final_w, w->vit_ln_final_b, p->vit_dim);
    }
}

// ----------------------------------------------------------------------------
// 5. LLaMA Forward Pass with KV Cache & GQA
// ----------------------------------------------------------------------------
void llama_forward(int* tokens, int num_tokens, int num_image_patches, Config* p, TransformerWeights* w, RunState* s) {
    int total_seq = num_image_patches + num_tokens;
    int head_size = p->dim / p->n_heads;
    int kv_dim = head_size * p->n_kv_heads;
    int group_size = p->n_heads / p->n_kv_heads; // For GQA

    for (int t = 0; t < total_seq; t++) {
        float* x = s->x;
        
        // 1. Get Token or Image Embedding
        if (t < num_image_patches) {
            // Project ViT features to LLaMA dim (LLaVA 1.5 2-layer MLP)
            matmul(s->xb, &s->vit_x[t * p->vit_dim], &w->proj1);
            for(int i=0; i<p->dim; i++) s->xb[i] += w->proj1_b[i];
            // GELU
            for(int i=0; i<p->dim; i++) s->xb[i] = 0.5f * s->xb[i] * (1.0f + tanhf(0.79788456f * (s->xb[i] + 0.044715f * s->xb[i] * s->xb[i] * s->xb[i])));
            matmul(x, s->xb, &w->proj2);
            for(int i=0; i<p->dim; i++) x[i] += w->proj2_b[i];
        } else {
            int token = tokens[t - num_image_patches];
            float* emb = &((float*)w->token_embedding.data)[token * p->dim];
            for (int i = 0; i < p->dim; i++) x[i] = emb[i];
        }

        // 2. LLaMA Transformer Layers
        for (int l = 0; l < p->n_layers; l++) {
            rmsnorm(s->xb, x, (float*)w->rms_att_weight.data + l * p->dim, p->dim);

            // QKV MatMul
            matmul(s->q, s->xb, &w->wq);
            matmul(s->k, s->xb, &w->wk);
            matmul(s->v, s->xb, &w->wv);

            // RoPE
            rope(s->q, p->dim, head_size, t);
            rope(s->k, kv_dim, head_size, t); // Only apply to kv_dim

            // --- KV CACHE UPDATE ---
            int cache_offset = l * p->seq_len * kv_dim + t * kv_dim;
            memcpy(&s->key_cache[cache_offset], s->k, kv_dim * sizeof(float));
            memcpy(&s->value_cache[cache_offset], s->v, kv_dim * sizeof(float));

            // --- MULTI-HEAD ATTENTION (with GQA) ---
            for (int h = 0; h < p->n_heads; h++) {
                int kv_h = h / group_size; // Map Query head to KV head
                float* q_head = &s->q[h * head_size];
                
                // Calculate scores against the ENTIRE KV cache up to time t
                for (int tt = 0; tt <= t; tt++) {
                    float* k_head = &s->key_cache[l * p->seq_len * kv_dim + tt * kv_dim + kv_h * head_size];
                    float score = 0.0f;
                    for (int i = 0; i < head_size; i++) score += q_head[i] * k_head[i];
                    score /= sqrtf(head_size);
                    s->att[tt] = score;
                }
                softmax(s->att, t + 1);

                // Weighted sum of Values from cache
                float* v_head_out = &s->xb[h * head_size];
                memset(v_head_out, 0, head_size * sizeof(float));
                for (int tt = 0; tt <= t; tt++) {
                    float* v_head = &s->value_cache[l * p->seq_len * kv_dim + tt * kv_dim + kv_h * head_size];
                    float a = s->att[tt];
                    for (int i = 0; i < head_size; i++) v_head_out[i] += a * v_head[i];
                }
            }

            // Output projection + Residual
            matmul(s->xb2, s->xb, &w->wo);
            for (int i = 0; i < p->dim; i++) x[i] += s->xb2[i];

            // FFN (SwiGLU)
            rmsnorm(s->xb, x, (float*)w->rms_ffn_weight.data + l * p->dim, p->dim);
            matmul(s->xb2, s->xb, &w->w1); // gate
            matmul(s->q, s->xb, &w->w3);   // up
            
            // SiLU * Up
            for (int i = 0; i < p->hidden_dim; i++) {
                float val = s->xb2[i];
                s->xb2[i] = (val / (1.0f + expf(-val))) * s->q[i];
            }
            
            matmul(s->xb, s->xb2, &w->w2); // down
            for (int i = 0; i < p->dim; i++) x[i] += s->xb[i];
        }

        // 3. Final Norm and Classifier (Only on the very last token)
        if (t == total_seq - 1) {
            rmsnorm(s->xb, x, (float*)w->rms_final.data, p->dim);
            matmul(s->logits, s->xb, &w->wcls);
            softmax(s->logits, p->vocab_size);
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Main Execution
// ----------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    if (argc < 3) { std::cerr << "Usage: " << argv[0] << " <weights.bin> <image.jpg>\n"; return 1; }

    size_t filesize;
    char* file_data = (char*)malloc_map_file(argv[1], &filesize);
    Config* config = (Config*)file_data;
    
    // Note: Pointer arithmetic to map file_data to TransformerWeights struct 
    // is omitted for brevity, but must exactly match the Python exporter's layout.
    // You must parse FP32 vs INT8 based on config->quant_type.
    
    // Allocate RunState (including KV Cache)
    RunState state;
    int kv_dim = (config->dim / config->n_heads) * config->n_kv_heads;
    state.key_cache = (float*)calloc(config->n_layers * config->seq_len * kv_dim, sizeof(float));
    state.value_cache = (float*)calloc(config->n_layers * config->seq_len * kv_dim, sizeof(float));
    // ... allocate other state buffers (x, xb, q, k, v, vit_x, etc.) ...

    // 1. Preprocess Image
    float* image_input = (float*)malloc(config->image_size * config->image_size * 3 * sizeof(float));
    // preprocess_image(argv[2], image_input, config->image_size); // Assume implemented

    // 2. Vision Forward
    // vit_forward(image_input, config, &weights, &state);

    // 3. LLaMA Forward (Autoregressive loop)
    int prompt_tokens[] = {1}; // Mock prompt
    int max_new_tokens = 50;
    
    // Pre-fill prompt
    // llama_forward(prompt_tokens, 1, config->num_patches + 1, config, &weights, &state);
    
    // Generate tokens
    for (int t = 0; t < max_new_tokens; t++) {
        // Sample next token from state.logits
        int next_token = 0; // ... argmax or top-p sampling ...
        std::cout << next_token << " ";
        
        // Pass only the new token through the network (KV Cache handles the rest)
        // llama_forward(&next_token, 1, 0, config, &weights, &state); 
    }

    munmap(file_data, filesize);
    return 0;
}