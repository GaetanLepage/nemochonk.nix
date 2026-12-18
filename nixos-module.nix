# NixOS module: serve a Mistral 5 NemoChonk checkpoint with this flake's vLLM.
{ self }:
{
  config,
  lib,
  pkgs,
  utils,
  ...
}:
let
  cfg = config.services.nemochonk;

  settingsType =
    with lib.types;
    attrsOf (
      nullOr (oneOf [
        bool
        int
        float
        str
        (listOf str)
      ])
    );
in
{
  options.services.nemochonk = {
    enable = lib.mkEnableOption "an OpenAI-compatible vLLM server for Mistral 5 NemoChonk";

    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      defaultText = lib.literalExpression "nemochonk.packages.\${pkgs.stdenv.hostPlatform.system}.default";
      description = ''
        The vLLM package. The default targets CUDA capabilities 12.0 and 12.1 (DGX Spark, RTX PRO
        6000). For other GPUs, build it from a nixpkgs with `overlays.default` and your own
        `cudaCapabilities`.
      '';
    };

    model = lib.mkOption {
      type = lib.types.str;
      example = "/srv/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL";
      description = ''
        The directory with the Mistral-format checkpoint (`params.json`, `tekken.json`,
        `consolidated-*.safetensors`), or a Hugging Face repo id to download it into the cache
        directory on first start.
        The service runs as a dynamic user: the directory must be world-readable and must not
        be under `/home`.
      '';
    };

    host = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1";
      description = "The address to listen on.";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8000;
      description = "The port to listen on.";
    };

    openFirewall = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Whether to open {option}`services.nemochonk.port` in the firewall.";
    };

    settings = lib.mkOption {
      type = settingsType;
      default = { };
      example = {
        served-model-name = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        max-model-len = 131072;
        gpu-memory-utilization = 0.85;
      };
      description = ''
        Flags for `vllm serve`, as `--name value`. `true` gives a bare `--name`, `false` and
        `null` leave the flag out. The flags that NemoChonk needs (Mistral formats, reasoning and
        tool-call parsers) are set by default.
        Without `served-model-name`, clients must use {option}`services.nemochonk.model` as the
        model name.
      '';
    };

    extraArgs = lib.mkOption {
      type = with lib.types; listOf str;
      default = [ ];
      description = "Extra command-line arguments for `vllm serve`.";
    };

    environmentFile = lib.mkOption {
      type = with lib.types; nullOr path;
      default = null;
      example = "/run/secrets/nemochonk.env";
      description = ''
        An environment file for the service, for secrets such as `VLLM_API_KEY` (which vLLM then
        requires as `Authorization: Bearer <key>`) or `HF_TOKEN`.
      '';
    };
  };

  config = lib.mkIf cfg.enable {
    services.nemochonk.settings = lib.mapAttrs (_: lib.mkDefault) {
      inherit (cfg) host port;
      tokenizer-mode = "mistral";
      config-format = "mistral";
      load-format = "mistral";
      reasoning-parser = "mistral";
      tool-call-parser = "mistral";
      enable-auto-tool-choice = true;
    };

    networking.firewall.allowedTCPPorts = lib.mkIf cfg.openFirewall [ cfg.port ];

    systemd.services.nemochonk = {
      description = "vLLM server for Mistral 5 NemoChonk";
      wantedBy = [ "multi-user.target" ];
      wants = [ "network-online.target" ];
      after = [ "network-online.target" ];

      environment = {
        # Hugging Face downloads and the torch.compile, Triton and FlashInfer JIT caches.
        HOME = "/var/cache/nemochonk";
        XDG_CACHE_HOME = "/var/cache/nemochonk";
        HF_HOME = "/var/cache/nemochonk/huggingface";
        VLLM_NO_USAGE_STATS = "1";
        DO_NOT_TRACK = "1";
      };

      serviceConfig = {
        ExecStart = utils.escapeSystemdExecArgs (
          [
            (lib.getExe' cfg.package "vllm")
            "serve"
            cfg.model
          ]
          ++ lib.cli.toCommandLineGNU { } cfg.settings
          ++ cfg.extraArgs
        );
        EnvironmentFile = lib.mkIf (cfg.environmentFile != null) cfg.environmentFile;

        DynamicUser = true;
        CacheDirectory = "nemochonk";
        # With `DynamicUser`, systemd mounts the cache directory `noexec`, so loading the Triton,
        # torch.compile and humming JIT objects cached there fails with EPERM
        # ("failed to map segment from shared object").
        ExecPaths = [ "/var/cache/nemochonk" ];
        WorkingDirectory = "/var/cache/nemochonk";

        Restart = "on-failure";
        RestartSec = 30;
        # Loading the weights and compiling the CUDA graphs take minutes.
        TimeoutStopSec = 60;

        # No `PrivateDevices`, `MemoryDenyWriteExecute` or `ProcSubset = "pid"`: vLLM needs the
        # GPU device nodes, Triton and torch.compile JIT code, and on unified-memory GPUs
        # (GB10) free memory is read from /proc/meminfo.
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = true;
        ProtectKernelTunables = true;
        ProtectKernelModules = true;
        ProtectKernelLogs = true;
        ProtectControlGroups = true;
        ProtectClock = true;
        ProtectHostname = true;
        RestrictRealtime = true;
        RestrictSUIDSGID = true;
        LockPersonality = true;
        RestrictAddressFamilies = [
          "AF_UNIX"
          "AF_INET"
          "AF_INET6"
          "AF_NETLINK"
        ];
      };
    };
  };
}
