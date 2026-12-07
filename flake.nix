{
  description = "Entorno NixOS + Hyprland para EcoSort-CNN (respeta exactamente requirements.txt y uv)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

      cudaLibs = with pkgs.cudaPackages_12; map pkgs.lib.getLib [
        cuda_cudart
        cuda_nvrtc
        libcublas
        libcufft
        libcurand
        libcusolver
        libcusparse
        cudnn
      ];

      cudaToolkit = pkgs.symlinkJoin {
        name = "cuda12-merged-ecosort";
        paths = cudaLibs ++ [
          pkgs.cudaPackages_12.cuda_nvcc
        ];
      };

      runtimeLibs = with pkgs; [
        stdenv.cc.cc.lib
        zlib
        glib.out
        libGL
        libxcb
        libx11
        libxext
        libsm
        libice
        libxkbcommon
        cudaToolkit
      ];

    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          uv
        ];

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath runtimeLibs}:$LD_LIBRARY_PATH"
          export XLA_FLAGS="--xla_gpu_cuda_data_dir=${cudaToolkit}"
          export QT_QPA_PLATFORM="xcb"
          export PATH="$VIRTUAL_ENV/bin:$PATH"
          export VIRTUAL_ENV="$PWD/.venv"
          echo "Entorno EcoSort-CNN listo (CUDA 12 + XLA + OpenCV XCB)."
        '';
      };
    };
}

