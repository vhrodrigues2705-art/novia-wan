# Wan 2.1 I2V public runtime

Linux amd64 container based on the public PyTorch CUDA runtime. This repository contains only the packaging recipe and checksums. Run the manual workflow on a standard CPU runner. The application and all private inputs are external.

The original Wan-AI [model](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) and city96 [GGUF conversion](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf) are distributed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). The GGUF file is split into ordered transport segments. Reassemble them before use. See weights.json for the pinned sources, revisions and SHA-256 values. Original software licenses and notices apply to their respective components. The packaging recipe is released under Apache-2.0.

