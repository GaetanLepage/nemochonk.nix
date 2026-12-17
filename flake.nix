{
  description = "vLLM for Mistral 5 NemoChonk (Nano / Flash), built with Nix";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);

      # Consumer Blackwell (DGX Spark / GB10, RTX PRO 6000). Override by applying
      # `overlays.default` to a nixpkgs with your own `cudaCapabilities`.
      cudaCapabilities = [
        "12.0"
        "12.1"
      ];
    in
    {
      overlays.default = final: prev: {
        pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
          (import ./python-packages.nix)
        ];
      };

      nixosModules.default = import ./nixos-module.nix { inherit self; };

      legacyPackages = forAllSystems (
        system:
        import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
            cudaSupport = true;
            inherit cudaCapabilities;
          };
          overlays = [ self.overlays.default ];
        }
      );

      packages = forAllSystems (
        system:
        let
          pkgs = self.legacyPackages.${system};
        in
        {
          inherit (pkgs.python3Packages) vllm humming-kernels mistral-common;
          default = pkgs.python3.withPackages (ps: [ ps.vllm ]);
        }
      );

      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt-tree);
    };
}
