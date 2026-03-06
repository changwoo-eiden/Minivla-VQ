#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Test script for VQVAEActionDecoder
"""

import torch
import sys
sys.path.insert(0, '/home/kist/minivla_tg')

from vqvae_action_decoder import VQVAEActionDecoder

def test_decoder():
    print("=" * 60)
    print("Testing VQVAEActionDecoder")
    print("=" * 60)

    # Initialize decoder
    try:
        decoder = VQVAEActionDecoder(
            vqvae_checkpoint_path="/home/kist/minivla_tg/vqvae/vqvae_trained.pt",
            normalizer_path="/home/kist/minivla_tg/vqvae/normalizer.json",
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        print("✓ VQVAEActionDecoder initialized successfully\n")
    except Exception as e:
        print(f"✗ Failed to initialize VQVAEActionDecoder: {e}")
        import traceback
        traceback.print_exc()
        return

    # Test with sample token IDs
    print("Testing decode_tokens_to_actions...")
    print("-" * 60)

    # Sample token IDs (Qwen tokenizer IDs representing VQ-VAE codes)
    token_ids = torch.tensor([
        [150849, 150853, 151246, 151305, 151153, 150800, 151615, 150996],
        [151000, 151100, 151200, 151300, 151400, 151500, 151600, 151700]
    ])
    token_ids = token_ids.to(decoder.device)

    print(f"Input token IDs shape: {token_ids.shape}")
    print(f"Input token IDs:\n{token_ids}\n")

    # Decode
    try:
        actions = decoder.decode_tokens_to_actions(token_ids)
        print(f"✓ Decoding successful!")
        print(f"\nOutput actions shape: {actions.shape}")  # Expected: [2, 8, 7]
        print(f"\nFirst batch, first step action:\n{actions[0, 0, :]}")
        print(f"\nSecond batch, first step action:\n{actions[1, 0, :]}")
        print(f"\nAction value range: [{actions.min().item():.6f}, {actions.max().item():.6f}]")

        # Check if values are reasonable (typically -0.1 to 0.1 for small movements)
        if actions.abs().max().item() < 10.0:
            print("\n✓ Action values appear reasonable")
        else:
            print(f"\n⚠️  Warning: Action values seem unusually large: {actions.abs().max().item()}")

        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)

    except Exception as e:
        print(f"✗ Decoding failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_decoder()
