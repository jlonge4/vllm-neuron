# SPDX-License-Identifier: Apache-2.0
"""attention_block_tkg from nkilib (nki-library), vendored with one addition.

Source: nkilib/experimental/transformer/attention_block_tkg.py of the nki-library
build in the Neuron SDK 2.34 image. The relative imports now name nkilib.

The addition is the ``QKV_in`` argument. With it the kernel skips its QKV
projection and reads precomputed post-RoPE Q/K/V rows. A mixed step uses it to
project the chunk rows and the decode rows in one ``qkv_proj`` call and still run
the decode attention core of this kernel on the decode rows.
"""
