{
  cloudpickle,
  cudaPackages,
  fetchFromGitHub,
  fetchpatch,
  filelock,
  humming-kernels,
  jsonschema,
  lark,
  lib,
  meteorjson,
  python,
  rustPlatform,
  torch,
  torchcodec,
  vllm,
  watchfiles,
}:
let
  forkRev = "16916ca8d880553d3fa46e40715654c1b6d2f2c3";
  version = "0.35.0+nemochonk.${builtins.substring 0 7 forkRev}";
  src = fetchFromGitHub {
    owner = "mistral";
    repo = "Mistral5-NemoChonk-Preview";
    rev = forkRev;
    hash = "sha256-/sEAIviFzIo9xP0BYZnC84AGo6F7mEB/ca0PkXIiCdg=";
  };

  # The `csrc/cutlass` submodule of vllm-flash-attn (v3.9). Newer releases made
  # `SM100_MMA_F8F6F4_SS` a class template, which breaks `hopper/utils.h`.
  cutlass = fetchFromGitHub {
    owner = "NVIDIA";
    repo = "cutlass";
    rev = "62750a2b75c802660e4894434dc55e839f322277";
    hash = "sha256-eL64JYiFAqrn6OJDzijpMR4DbEB4El/8yT7++iCZBlE=";
  };

  inherit (torch) stdenv;

  # cmake/external_projects/flashmla.cmake: Mistral's FlashMLA with SM100 sparse-MQA kernels
  flashmla = stdenv.mkDerivation {
    pname = "flashmla";
    version = "1.0.0";
    src = fetchFromGitHub {
      owner = "mickaelseznec";
      repo = "FlashMLA";
      rev = "36bfb491238f26b89968803fcc32206b6b7cbe92";
      fetchSubmodules = true;
      hash = "sha256-ouwHjUT3wQqnDDyMKaTgekl2TKmsVMef+vGufZzW0nE=";
    };
    dontConfigure = true;
    dontBuild = true;
    installPhase = "cp -r . $out";
  };

  # cmake/external_projects/vllm_flash_attn.cmake
  vllm-flash-attn = stdenv.mkDerivation {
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
        --replace-fail \
          'set(PYTHON_SUPPORTED_VERSIONS' \
          'set(PYTHON_SUPPORTED_VERSIONS "${lib.versions.majorMinor python.version}"'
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
    fetchSubmodules = true;
    hash = "sha256-k5hpvWev/CdP6r1rUd+DG+jGfQ0ssYLJpFTHwwIY5nA=";
  };
in

vllm.overridePythonAttrs (old: {
  inherit version src;

  patches = old.patches ++ [
    # Route SM12x (GB10) through the Hopper paths: Triton sparse-MQA, Humming MXFP4 experts.
    # https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7
    (fetchpatch {
      name = "sm12x-hopper-paths.patch";
      url = "https://github.com/mistral/Mistral5-NemoChonk-Preview/commit/961a33537c7d7a41c9e11303f4cc7f331a185ec7.patch";
      hash = "sha256-jjg9qvXrp8+sQQCjNiRT9tAlt2Qsy/hneKsO49TDGQE=";
    })

    # List local checkpoints without runai_model_streamer (the optional `[runai]` extra), which
    # the MXFP8 scale check otherwise needs at startup even for a local directory.
    ./fp8-scales-local-listing.patch
  ];

  cargoDeps = rustPlatform.importCargoLock {
    lockFile = "${src}/rust/Cargo.lock";
    outputHashes = {
      "llm-multimodal-1.16.0" = "sha256-Te4uhK4B3Vhh/QXblVWridiY5sru88ebHqa7Fd1ASW8=";
      "pcre2-0.2.11" = "sha256-8dKjJCZknlVLh3Qg39JMvNBQvGAc0A27IX8ANB9z+Eo=";
    };
  };

  dependencies = old.dependencies ++ [
    cloudpickle
    filelock
    humming-kernels
    jsonschema
    lark
    meteorjson
    torchcodec
    watchfiles
  ];

  pythonRemoveDeps = old.pythonRemoveDeps ++ [
    "flashinfer-cubin"
    "nvidia-cudnn-frontend"
    "quack-kernels"
    "six"
  ];

  env = old.env // {
    VLLM_VERSION_OVERRIDE = version;
    TORCH_CUDA_ARCH_LIST = torch.gpuTargetString;
  };

  cmakeFlags =
    let
      replace =
        flag: value: flags:
        (lib.filter (f: !(lib.hasPrefix "-D${flag}" f)) flags)
        ++ [
          (lib.cmakeFeature flag value)
        ];
    in
    lib.pipe old.cmakeFlags [
      (replace "FLASH_MLA_SRC_DIR" flashmla.outPath)
      (replace "VLLM_FLASH_ATTN_SRC_DIR" vllm-flash-attn.outPath)
    ];

  # Bounded so that nvcc does not run out of memory (128 GB unified memory on GB10)
  preConfigure = ''
    NIX_BUILD_CORES=$(( NIX_BUILD_CORES < 8 ? NIX_BUILD_CORES : 8 ))
    export MAX_JOBS=$NIX_BUILD_CORES NVCC_THREADS=1

    cp -r --no-preserve=mode ${deepgemm} deepgemm-src
    export DEEPGEMM_SRC_DIR="$PWD/deepgemm-src"
  '';

  makeWrapperArgs = (old.makeWrapperArgs or [ ]) ++ [
    "--set-default"
    "VLLM_NCCL_SO_PATH"
    "${cudaPackages.nccl}/lib/libnccl.so"
    "--set-default"
    "CUDA_HOME"
    "${cudaPackages.cudatoolkit}"
  ];

  meta = old.meta // {
    homepage = "https://github.com/mistral/Mistral5-NemoChonk-Preview";
  };
})
