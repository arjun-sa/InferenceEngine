import struct
import sys

def write_string(f, s):
    b = s.encode('utf-8')
    f.write(struct.pack('<Q', len(b)))
    f.write(b)

def create_gguf():
    with open("test.gguf", "wb") as f:
        # 1. Magic "GGUF"
        f.write(b'GGUF')
        
        # 2. Version 3
        f.write(struct.pack('<I', 3))
        
        # 3. Tensor Count
        tensors = [
            ("token_embd.weight", [32000, 32]), # vocab_size=32000, dim=32
            ("blk.0.attn_norm.weight", [32]),
            ("blk.0.attn_q.weight", [32, 32]),
            ("blk.0.attn_k.weight", [16, 32]),
            ("blk.0.attn_v.weight", [16, 32]),
            ("blk.0.attn_output.weight", [32, 32]),
            ("blk.0.ffn_norm.weight", [32]),
            ("blk.0.ffn_gate.weight", [64, 32]),
            ("blk.0.ffn_up.weight", [64, 32]),
            ("blk.0.ffn_down.weight", [32, 64]),
            ("output_norm.weight", [32]),
            ("output.weight", [128, 32]), # vocab_size=128, dim=32 (for logits)
        ]
        f.write(struct.pack('<Q', len(tensors))) # n_tensors
        
        # 4. Metadata KV Count
        f.write(struct.pack('<Q', 11)) # n_kv (general.architecture + 6 config + 4 tokenizer)
        
        # 5. Write KV: general.architecture = "llama"
        write_string(f, "general.architecture")
        f.write(struct.pack('<I', 8)) # GGUF_TYPE_STRING
        write_string(f, "llama")

        # Model Config
        write_string(f, "llama.embedding_length")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 32)) # dim = 32

        write_string(f, "llama.block_count")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 1)) # n_layers = 1

        write_string(f, "llama.attention.head_count")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 4)) # n_heads = 4 (head_dim = 8)

        write_string(f, "llama.attention.head_count_kv")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 4)) # n_kv_heads = 4

        write_string(f, "llama.feed_forward_length")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 64)) # hidden_dim = 64

        write_string(f, "llama.rope.dimension_count")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 8)) # head_dim = 8
        
        # KV Pairs
        # Tokenizer
        vocab = ["<unk>", "<s>", "</s>", "Hello", "world", "!", "My", "name", "is", "Llama"]
        # Pad vocab to vocab_size if needed, or just set vocab_size to len(vocab)
        # But config has vocab_size=32000.
        # Let's just add dummy tokens.
        for i in range(len(vocab), 32000):
            vocab.append(f"token_{i}")
            
        write_string(f, "tokenizer.ggml.tokens")
        f.write(struct.pack('<I', 9)) # GGUF_TYPE_ARRAY
        f.write(struct.pack('<I', 8)) # element_type = GGUF_TYPE_STRING
        f.write(struct.pack('<Q', len(vocab))) # n_elements
        for token in vocab:
            write_string(f, token)
        
        scores = [0.0] * len(vocab)
        write_string(f, "tokenizer.ggml.scores")
        f.write(struct.pack('<I', 9)) # GGUF_TYPE_ARRAY
        f.write(struct.pack('<I', 6)) # element_type = GGUF_TYPE_FLOAT32
        f.write(struct.pack('<Q', len(scores))) # n_elements
        for score in scores:
            f.write(struct.pack('<f', score))
        
        write_string(f, "tokenizer.ggml.bos_token_id")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 1))

        write_string(f, "tokenizer.ggml.eos_token_id")
        f.write(struct.pack('<I', 4)) # GGUF_TYPE_UINT32
        f.write(struct.pack('<I', 2))

        # Calculate offsets
        ALIGNMENT = 32
        current_offset = 0
        
        # We need to write tensor infos.
        # But we don't know the size of the header yet to calculate absolute file position?
        # GGUF offsets are relative to the end of the header (start of data).
        # So we can just calculate relative offsets.
        
        for name, shape in tensors:
            write_string(f, name)
            f.write(struct.pack('<I', len(shape))) # n_dims
            for dim in reversed(shape):
                f.write(struct.pack('<Q', dim))
            f.write(struct.pack('<I', 0)) # GGML_TYPE_F32
            f.write(struct.pack('<Q', current_offset)) # Offset
            
            # Calculate size
            n_elems = 1
            for dim in shape: n_elems *= dim
            size_bytes = n_elems * 4
            
            # Align next offset
            padding = (ALIGNMENT - (size_bytes % ALIGNMENT)) % ALIGNMENT
            current_offset += size_bytes + padding

        # Align header end
        f.flush()
        pos = f.tell()
        padding = (ALIGNMENT - (pos % ALIGNMENT)) % ALIGNMENT
        f.write(b'\x00' * padding)
        
        # Write Data
        # Write Data
        for name, shape in tensors:
            n_elems = 1
            for dim in shape: n_elems *= dim
            
            # Write floats
            f.write(struct.pack('<f', 0.1) * n_elems)
            
            size_bytes = n_elems * 4
            padding = (ALIGNMENT - (size_bytes % ALIGNMENT)) % ALIGNMENT
            f.write(b'\x00' * padding)

if __name__ == "__main__":
    create_gguf()
    print("Created test.gguf")
