# Strata setup

- Strata 0.2.34 (tag `v0.2.34`, commit `eb6613fa60b2cf8ce565bd240950988ff67baf22`), Qwen4 engine 0.1.84, Windows x86-64, CUDA 13.
- Windows 11, Intel Core i7-14700KF, 32 GB of RAM, NVIDIA GeForce RTX 5060 Ti with 16 GB, driver 621.01.
- Weights: the Ollama blob of `qwen4:35b-a3b-q4_K_M` (SHA-256 `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5`). Strata's
  preparation split the trunk tensors and kept the bytes of the experts and of the PLE table; its converter rounded 304 dense tensors to BF16.
- Context 8192, at most 2048 new tokens (reasoning included), temperature 0, high effort, one session, `STRATA_DETERMINISTIC=1`,
  `STRATA_ADAPT_FETCH=0`, FP16 KV cache, `answer_room` off so that both engines share the same output limit.
- Reference: Ollama 0.40.21 with seed 42 on the same 1241 items (`../qwen4_desktop_20261206/predictions.jsonl`). The rebuilt prompt token
  counts match the reference on all items, including the 19 cropped prompts. Strata refused 11 prompts that left fewer than 1024 tokens
  of the context for the answer; they count as failures.

`strata_config.json` holds the engine arguments, `protocol.json` the frozen item order, hashes and versions.
