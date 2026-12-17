# Python package set extension: vLLM from Mistral's NemoChonk fork
# (https://github.com/mistral/Mistral5-NemoChonk-Preview) and the packages it needs that
# nixpkgs lacks or ships too old.
{ pkgs }:
self: super:
let
  inherit (pkgs) lib fetchFromGitHub;

  forkRev = "16916ca8d880553d3fa46e40715654c1b6d2f2c3";

  cutlass = fetchFromGitHub {
    owner = "NVIDIA";
    repo = "cutlass";
    tag = "v4.7.1";
    hash = "sha256-z/jASQGRj9fYwgyJKvzWgowG7j2zNKb3xeFUzYwwLQA=";
  };

  # cmake/external_projects/flashmla.cmake: Mistral's FlashMLA with SM100 sparse-MQA kernels
  flashmla = pkgs.stdenv.mkDerivation {
    pname = "flashmla";
    version = "1.0.0";
    src = fetchFromGitHub {
      owner = "mickaelseznec";
      repo = "FlashMLA";
      rev = "36bfb491238f26b89968803fcc32206b6b7cbe92";
      hash = "sha256-ouwHjUT3wQqnDDyMKaTgekl2TKmsVMef+vGufZzW0nE=";
      fetchSubmodules = true;
    };
    dontConfigure = true;
    dontBuild = true;
    installPhase = "cp -r . $out";
  };

  # cmake/external_projects/vllm_flash_attn.cmake
  vllm-flash-attn = pkgs.stdenv.mkDerivation {
    pname = "vllm-flash-attn";
    version = "fork";
    src = fetchFromGitHub {
      owner = "vllm-project";
      repo = "flash-attention";
      rev = "cb32b88131573a3d10784b851e583f3d8d47d406";
      hash = "sha256-nDvQFT7eM5Gzhf9pYrKwVMtFyP2rIAprJCQkWJmT1PE=";
    };
    postPatch = ''
      substituteInPlace CMakeLists.txt \
        --replace-fail 'set(PYTHON_SUPPORTED_VERSIONS' \
        'set(PYTHON_SUPPORTED_VERSIONS "${lib.versions.majorMinor self.python.version}"'
    '';
    dontConfigure = true;
    buildPhase = ''
      rm -rf csrc/cutlass
      ln -sf ${cutlass} csrc/cutlass
    '';
    installPhase = "cp -r . $out";
  };

  # cmake/external_projects/deepgemm.cmake
  deepgemm = fetchFromGitHub {
    owner = "vllm-project";
    repo = "DeepGEMM";
    rev = "462baad06ad20b42a4b59d2f79959e5b11a08aa3";
    hash = "sha256-k5hpvWev/CdP6r1rUd+DG+jGfQ0ssYLJpFTHwwIY5nA=";
    fetchSubmodules = true;
  };

  hummingWheels = {
    aarch64-linux = {
      platform = "manylinux_2_28_aarch64";
      sha256 = "1c7ecbeacb8f449136140a7fea68be06f2e5ce083e52de6b2e37e91158c3eee3";
    };
    x86_64-linux = {
      platform = "manylinux_2_28_x86_64";
      sha256 = "d4747cae223f81bb8d18bee766a5f41e67484a65bd665534fdbc8dc7adabd7c1";
    };
  };
in
{
  # The fork needs >= 2.0.0rc1 (tekken.json v15).
  mistral-common = super.mistral-common.overridePythonAttrs {
    version = "2.0.0rc1";
    src = pkgs.fetchPypi {
      pname = "mistral_common";
      version = "2.0.0rc1";
      hash = "sha256-DfURr3fXWSmkOIsnYitju78xYoDXuszyLPH7yLyQN9s=";
    };
    pythonRelaxDeps = true;
    doCheck = false;
  };

  # MXFP4 W4A16 MoE kernels: Mistral 5's routed experts on Hopper and SM12x.
  humming-kernels =
    let
      wheel = hummingWheels.${pkgs.stdenv.hostPlatform.system};
    in
    self.buildPythonPackage rec {
      pname = "humming-kernels";
      version = "0.1.20";
      format = "wheel";
      src = pkgs.fetchurl {
        url = "https://files.pythonhosted.org/packages/cp310/h/humming_kernels/humming_kernels-${version}-cp310-abi3-${wheel.platform}.whl";
        inherit (wheel) sha256;
      };
      nativeBuildInputs = [ pkgs.autoPatchelfHook ];
      buildInputs = [ pkgs.stdenv.cc.cc.lib ];
      autoPatchelfIgnoreMissingDeps = [ "libcuda.so.1" ];
      pythonRemoveDeps = [ "cuda-toolkit" ];
      dependencies = with self; [
        cuda-bindings
        jinja2
        numpy
        safetensors
        tabulate
        torch
        tqdm
        triton
      ];
      meta = {
        description = "Quantized GEMM kernels used by vLLM";
        homepage = "https://github.com/vllm-project/humming";
        platforms = builtins.attrNames hummingWheels;
      };
    };

  vllm = super.vllm.overridePythonAttrs (old: {
    version = "0.35.0+nemochonk.${builtins.substring 0 7 forkRev}";
    src = fetchFromGitHub {
      owner = "mistral";
      repo = "Mistral5-NemoChonk-Preview";
      rev = forkRev;
      hash = "sha256-/sEAIviFzIo9xP0BYZnC84AGo6F7mEB/ca0PkXIiCdg=";
    };

    patches = old.patches ++ [
      # Route SM12x (GB10) through the Hopper paths: Triton sparse-MQA, Humming MXFP4 experts.
      # https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7
      (pkgs.fetchpatch {
        name = "sm12x-hopper-paths.patch";
        url = "https://github.com/mistral/Mistral5-NemoChonk-Preview/commit/961a33537c7d7a41c9e11303f4cc7f331a185ec7.patch";
        hash = "sha256-jjg9qvXrp8+sQQCjNiRT9tAlt2Qsy/hneKsO49TDGQE=";
      })
    ];

    cargoDeps = pkgs.rustPlatform.importCargoLock {
      lockFile = "${self.vllm.src}/rust/Cargo.lock";
      outputHashes = {
        "llm-multimodal-1.16.0" = "sha256-Te4uhK4B3Vhh/QXblVWridiY5sru88ebHqa7Fd1ASW8=";
        "pcre2-0.2.11" = "sha256-8dKjJCZknlVLh3Qg39JMvNBQvGAc0A27IX8ANB9z+Eo=";
      };
    };

    dependencies = old.dependencies ++ [
      self.cloudpickle
      self.filelock
      self.humming-kernels
      self.jsonschema
      self.lark
      self.meteorjson
      self.torchcodec
      self.watchfiles
    ];

    pythonRemoveDeps = old.pythonRemoveDeps ++ [
      "flashinfer-cubin"
      "nvidia-cudnn-frontend"
      "quack-kernels"
      "six"
    ];

    env = old.env // {
      VLLM_VERSION_OVERRIDE = self.vllm.version;
      TORCH_CUDA_ARCH_LIST = self.torch.gpuTargetString;
    };

    cmakeFlags =
      let
        replace =
          flag: value: flags:
          (lib.filter (f: !(lib.hasPrefix "-D${flag}" f)) flags) ++ [ (lib.cmakeFeature flag value) ];
      in
      lib.pipe old.cmakeFlags [
        (replace "FLASH_MLA_SRC_DIR" "${flashmla}")
        (replace "VLLM_FLASH_ATTN_SRC_DIR" "${vllm-flash-attn}")
      ];

    preConfigure = ''
      # Bounded so that nvcc does not run out of memory (128 GB unified memory on GB10)
      NIX_BUILD_CORES=$(( NIX_BUILD_CORES < 8 ? NIX_BUILD_CORES : 8 ))
      export MAX_JOBS=$NIX_BUILD_CORES NVCC_THREADS=1
      cp -r --no-preserve=mode ${deepgemm} deepgemm-src
      export DEEPGEMM_SRC_DIR="$PWD/deepgemm-src"
    '';

    makeWrapperArgs = (old.makeWrapperArgs or [ ]) ++ [
      "--set-default"
      "VLLM_NCCL_SO_PATH"
      "${pkgs.cudaPackages.nccl}/lib/libnccl.so"
      "--set-default"
      "CUDA_HOME"
      "${pkgs.cudaPackages.cudatoolkit}"
    ];

    meta = old.meta // {
      homepage = "https://github.com/mistral/Mistral5-NemoChonk-Preview";
    };
  });
}
