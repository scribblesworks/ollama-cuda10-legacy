# Third-party inputs

- llama.cpp 6c01da6278ab6c69ed67d9124806b50d2b299ba7 (MIT).
- Ollama d63b702609c4300a2ca07be2bdb0adb9834725e5 (MIT).
  The executable is extracted from the digest-verified upstream image.
- CUDA Toolkit 10.2.89. The recipe fetches verified NVIDIA packages and
  copies CUDA Runtime, cuBLAS and cuBLASLt shared libraries into the
  runtime image. See the [archived NVIDIA CUDA 10.2 agreement](https://docs.nvidia.com/cuda/archive/10.2/eula/index.html).
  Review the distribution terms and all binary notices before publishing an
  image. This inventory does not approve redistribution.
- Debian packages retain their distribution-provided copyright files.
- OCR model blobs and the private production prompt are mounted only for
  tests. They are not image build inputs.
