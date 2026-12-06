# Serving on a homelab

The classifier runs in llama.cpp's `llama-server`, on the CPU, behind an API key. It's small:
a 0.6B-parameter model at Q8_0 is about 0.8 GB on disk and needs well under 2 GB of RAM.

## 1. Put the model on the host

Copy the GGUF file you made with `llmft export` (see the main README) into the models folder:

```sh
scp runs/<run>/model-q8_0.gguf homelab:/srv/models/intent/
```

For the zero-shot comparison (milestone M1), use the untuned model instead. The ggml-org
repo on Hugging Face has ready-made GGUF files:

```sh
curl -L -o /srv/models/intent/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
```

## 2. Make an API key

```sh
openssl rand -hex 32 > /srv/secrets/llm_api_key
chmod 600 /srv/secrets/llm_api_key
```

If your homelab keeps secrets in a vault (Ansible Vault, SOPS), keep this key there too and
render it to the file, like your other secrets.

## 3. Start it

```sh
cp .env.example .env   # fill in LAN_IP, paths and IDs
docker compose --profile llm up -d
curl http://192.0.2.10:8091/health   # {"status":"ok"} once the model has loaded
```

To swap models, change `LLM_MODEL_FILE` and run `docker compose --profile llm up -d` again.

## 4. Measure it

From any machine on the LAN, with this repo checked out and `llmft data` run once:

```sh
uv run llmft bench --url http://192.0.2.10:8091 --api-key-file ~/llm_api_key \
  --model qwen3-0.6b-lora-q8_0 --split test --limit 0
```

Latency depends on what else the host is doing. Benchmark when it's quiet (no video
transcoding, no backups), and say so when you report numbers.

## Notes

- **CPU only, on purpose.** On a Pascal card, llama.cpp's current CUDA images may need a newer
  driver than an older homelab runs, and a GPU shared with a media server is a noisy place to
  measure. With an Ampere card such as an RTX A1000, switch to the `server-cuda` image and add
  `--n-gpu-layers 99`.
- **Threads.** Start with 2 threads and 2 CPUs. Try 4 if the host is idle, and compare p50
  latency, not just throughput.
- **GitOps.** If your homelab deploys its compose files from a repo, add the service there
  behind the `llm` profile, then turn it on by adding `llm` to `COMPOSE_PROFILES`.
