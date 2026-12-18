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

## NixOS module

`nixosModules.default` runs `vllm serve` as a hardened systemd service (`nemochonk.service`).

Add the flake to your inputs:

```nix
inputs.nemochonk.url = "github:GaetanLepage/nemochonk.nix";
```

Leave out `inputs.nixpkgs.follows`. Its CUDA torch and vLLM take hours to build, so keep the
nixpkgs they were built against.

Then import the module and enable it:

```nix
{ inputs, ... }:
{
  imports = [ inputs.nemochonk.nixosModules.default ];

  services.nemochonk = {
    enable = true;
    model = "/srv/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL";
    host = "0.0.0.0";
    port = 8000;
    openFirewall = true;
    settings = {
      served-model-name = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
      max-model-len = 131072;
      gpu-memory-utilization = 0.7;
    };
  };
}
```

The server then speaks the OpenAI API at `http://<host>:8000/v1`.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `enable` | `false` | Run the server. |
| `package` | this flake's vLLM | The vLLM package. See below for other GPUs. |
| `model` | — | Checkpoint directory, or a Hugging Face repo id that is downloaded on first start. |
| `host` | `"127.0.0.1"` | Listen address. |
| `port` | `8000` | Listen port. |
| `openFirewall` | `false` | Open `port` in the firewall. |
| `settings` | Mistral flags | `vllm serve` flags as `--name value`. `true` gives a bare `--name`, while `false` and `null` leave the flag out. |
| `extraArgs` | `[ ]` | Extra `vllm serve` arguments. |
| `environmentFile` | `null` | Environment file for secrets (`VLLM_API_KEY`, `HF_TOKEN`). |

`settings` already sets the flags NemoChonk needs: the Mistral tokenizer, config and load
formats, the `mistral` reasoning and tool-call parsers, and `--enable-auto-tool-choice`. Each one
is a `mkDefault` that you can override.

### Things to know

- **Model directory.** The service runs as a dynamic user. The checkpoint must be world-readable
  and must not be under `/home`.
- **Model name.** Clients request the model by `served-model-name`. If you don't set it, they
  must use the `model` path.
- **Context length.** The default context is 1M tokens, and its KV cache doesn't fit on most
  machines. Set `max-model-len`.
- **Unified memory (DGX Spark / GB10).** The fork grows the KV cache up to
  `gpu-memory-utilization`, which defaults to `1.0`, so it can take nearly all of the system's
  RAM. `0.7` leaves about 36 GiB for the rest of a 128 GB machine.
- **Startup time.** Loading the weights and compiling the CUDA graphs take a few minutes. The
  JIT caches (Triton, torch.compile, FlashInfer, DeepGEMM) and Hugging Face downloads are kept
  in `/var/cache/nemochonk`, so later starts are faster.
- **Other GPUs.** Set `package` to the `vllm` of a nixpkgs built with `overlays.default` and
  your `cudaCapabilities` (see [Usage](#usage)).

### Authentication

Without a key, anyone who reaches the port can use the server. For a single key, put it in an
environment file, for example one from agenix or sops-nix:

```nix
services.nemochonk.environmentFile = "/run/secrets/nemochonk.env"; # VLLM_API_KEY=...
```

Clients then send `Authorization: Bearer <key>`.

For several keys, one per person so you can revoke them separately, use a YAML config file.
vLLM merges it into its arguments, which keeps the keys off the command line:

```yaml
api-key:
  - <key> # alice
  - <key> # bob
```

Pass it with `LoadCredential`, so the dynamic user can read a root-owned secret:

```nix
services.nemochonk.extraArgs = [ "--config" "/run/credentials/nemochonk.service/api-keys.yaml" ];
systemd.services.nemochonk.serviceConfig.LoadCredential = [
  "api-keys.yaml:/run/secrets/nemochonk-api-keys.yaml"
];
```

The file name must end in `.yaml` or `.yml`. An empty list turns authentication off. The key
only guards `/v1/*`. `/health`, `/metrics`, `/tokenize` and `/invocations` stay open, so a
reverse proxy in front should only forward `/v1/`.

## Status

Experimental. Nothing in nixpkgs' binary caches matches these CUDA settings, so torch, FlashInfer
and vLLM compile locally (several hours on a DGX Spark).
