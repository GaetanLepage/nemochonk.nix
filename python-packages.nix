# Python package set extension: vLLM from Mistral's NemoChonk fork
# (https://github.com/mistral/Mistral5-NemoChonk-Preview) and the packages it needs that
# nixpkgs lacks or ships too old.
self: super: {
  # The fork needs >= 2.0.0rc1 (tekken.json v15).
  mistral-common = self.callPackage ./packages/mistral-common.nix {
    inherit (super) mistral-common;
  };

  humming-kernels = self.callPackage ./packages/humming-kernels.nix { };

  vllm = self.callPackage ./packages/vllm.nix {
    inherit (super) vllm;
  };
}
