import torch
import struct
import sys
from transformers import LlavaForConditionalGeneration

def export_weights(model_path, output_bin):
    print(f"Loading model from {model_path}...")
    model = LlavaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32)
    
    config = model.config
    text_config = config.text_config
    vision_config = config.vision_config
    
    # Calculate num_patches (e.g., 336/14 = 24 -> 24*24 + 1 = 577)
    num_patches = (vision_config.image_size // vision_config.patch_size) ** 2 + 1

    with open(output_bin, "wb") as f:
        # 1. Write Config struct
        # Format: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, vit_dim, vit_layers, vit_heads, image_size, patch_size, num_patches
        config_data = struct.pack(
            '13i',
            text_config.hidden_size,
            text_config.intermediate_size,
            text_config.num_hidden_layers,
            text_config.num_attention_heads,
            text_config.num_key_value_heads,
            text_config.vocab_size,
            text_config.max_position_embeddings,
            vision_config.hidden_size,
            vision_config.num_hidden_layers,
            vision_config.num_attention_heads,
            vision_config.image_size,
            vision_config.patch_size,
            num_patches
        )
        f.write(config_data)

        # Helper to write tensor as flat float32 array
        def write_tensor(tensor):
            f.write(tensor.detach().cpu().numpy().astype('float32').tobytes())

        # 2. Write LLaMA Weights (Must match C++ pointer arithmetic order exactly)
        write_tensor(model.language_model.model.embed_tokens.weight)
        
        for layer in model.language_model.model.layers:
            write_tensor(layer.input_layernorm.weight)
            write_tensor(layer.self_attn.q_proj.weight)
            write_tensor(layer.self_attn.k_proj.weight)
            write_tensor(layer.self_attn.v_proj.weight)
            write_tensor(layer.self_attn.o_proj.weight)
            write_tensor(layer.post_attention_layernorm.weight)
            write_tensor(layer.mlp.gate_proj.weight)
            write_tensor(layer.mlp.down_proj.weight)
            write_tensor(layer.mlp.up_proj.weight)
            
        write_tensor(model.language_model.model.norm.weight)
        write_tensor(model.language_model.lm_head.weight)

        # 3. Write ViT Weights
        vit = model.vision_tower.vision_model
        write_tensor(vit.embeddings.patch_embedding.weight) # Note: Conv2d weight shape needs flattening
        write_tensor(vit.embeddings.position_embedding.weight)
        write_tensor(vit.embeddings.class_embedding)
        
        # (Simplified: writing only first layer weights for prototype brevity)
        # In production, loop over vit.encoder.layers
        layer = vit.encoder.layers[0]
        write_tensor(layer.layer_norm1.weight)
        write_tensor(layer.self_attn.q_proj.weight)
        write_tensor(layer.self_attn.k_proj.weight)
        write_tensor(layer.self_attn.v_proj.weight)
        write_tensor(layer.self_attn.out_proj.weight)
        write_tensor(layer.layer_norm2.weight)
        write_tensor(layer.mlp.fc1.weight)
        write_tensor(layer.mlp.fc2.weight)

        # 4. Write Projector Weights (multi_modal_projector)
        # LLaVA 1.5 uses a 2-layer MLP projector. We simplify to 1 linear layer for this prototype.
        # You would need to fuse them or adapt the C++ code for 2 layers.
        proj = model.multi_modal_projector
        write_tensor(proj.linear_1.weight)
        write_tensor(proj.linear_1.bias)

    print(f"Successfully exported weights to {output_bin}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python export_weights.py <hf_model_path> <output.bin>")
        sys.exit(1)
    export_weights(sys.argv[1], sys.argv[2])