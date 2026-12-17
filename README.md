# nemochonk.nix

<p align="center"><img src="assets/nemochonk.jpg" alt="NemoChonk" width="480"></p>

Nix flake for serving Mistral 5 NemoChonk (Nano 95B-A7B, Flash 422B-A24B) with vLLM.

It builds Mistral's [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)
on top of nixpkgs' vLLM package, plus:

- `mistral-common` 2.0.0rc1, needed for `tekken.json` v15
- `humming-kernels`, the MXFP4 MoE kernels used on Hopper and SM12x
- [mistral/Mistral5-NemoChonk-Preview#7](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7),
  which serves the models on consumer Blackwell (SM120 / SM121: DGX Spark, RTX PRO 6000)

The flake's packages target CUDA capabilities `12.0;12.1`.

## Downloading the weights

### From Hugging Face

Mistral publishes the weights on Hugging Face. The repos are public and not gated:

| Model | Repo | Size |
| --- | --- | --- |
| Nano 95B-A7B | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | ~63 GB (4 shards) |
| Flash 422B-A24B | [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | ~258 GB (13 shards) |

```console
nix shell nixpkgs#huggingface-cli -c \
  hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ./NemoChonk-Nano-95B-A7B-Preview
```

vLLM loads the Mistral-format files (`params.json`, `tekken.json`, `consolidated-*.safetensors`),
so you don't need the `-HF` conversions published by third parties.

### Over BitTorrent

Mistral also shared magnet links in its
[release announcement](https://x.com/MistralAI/status/2133584867233268201). Download them with
any BitTorrent client, for example:

```console
nix shell nixpkgs#aria2 -c aria2c --seed-time=0 -d . 'magnet:?xt=urn:btih:...'
```

## Usage

```console
nix build .#default -o result-vllm
./result-vllm/bin/vllm serve /path/to/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
```

See the fork's README for the full set of serving flags (MTP, context length).

On other GPUs, apply `overlays.default` to a nixpkgs with your own `cudaCapabilities`:

```nix
import nixpkgs {
  system = "x86_64-linux";
  config = { allowUnfree = true; cudaSupport = true; cudaCapabilities = [ "9.0" ]; };
  overlays = [ nemochonk.overlays.default ];
}
```

## Status

Experimental. Nothing in nixpkgs' binary caches matches these CUDA settings, so torch, FlashInfer
and vLLM compile locally (several hours on a DGX Spark).
