# MXFP4 W4A16 MoE kernels: Mistral 5's routed experts on Hopper and SM12x.
{
  autoPatchelfHook,
  buildPythonPackage,
  cuda-bindings,
  fetchurl,
  jinja2,
  numpy,
  safetensors,
  tabulate,
  torch,
  tqdm,
  triton,
}:
let
  wheels = {
    aarch64-linux = {
      platform = "manylinux_2_28_aarch64";
      sha256 = "1c7ecbeacb8f449136140a7fea68be06f2e5ce083e52de6b2e37e91158c3eee3";
    };
    x86_64-linux = {
      platform = "manylinux_2_28_x86_64";
      sha256 = "d4747cae223f81bb8d18bee766a5f41e67484a65bd665534fdbc8dc7adabd7c1";
    };
  };
  wheel = wheels.${stdenv.hostPlatform.system};

  inherit (torch) stdenv;
in
buildPythonPackage (finalAttrs: {
  pname = "humming-kernels";
  version = "0.1.20";
  format = "wheel";

  src = fetchurl {
    url = "https://files.pythonhosted.org/packages/cp310/h/humming_kernels/humming_kernels-${finalAttrs.version}-cp310-abi3-${wheel.platform}.whl";
    inherit (wheel) sha256;
  };

  nativeBuildInputs = [
    autoPatchelfHook
  ];
  buildInputs = [
    stdenv.cc.cc.lib
  ];
  autoPatchelfIgnoreMissingDeps = [ "libcuda.so.1" ];

  pythonRemoveDeps = [
    "cuda-toolkit"
  ];
  dependencies = [
    cuda-bindings
    jinja2
    numpy
    safetensors
    tabulate
    torch
    tqdm
    triton
  ];

  doCheck = false;

  meta = {
    description = "Quantized GEMM kernels used by vLLM";
    homepage = "https://github.com/vllm-project/humming";
    platforms = builtins.attrNames wheels;
  };
})
