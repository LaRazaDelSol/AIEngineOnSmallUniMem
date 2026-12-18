# Setup guide: from a PS5 running Linux to a served model

This guide gets one of four models running behind the dashboard (`:8080`) and an OpenAI/Anthropic-compatible API
(`:8081`). It assumes a PS5 that already boots Linux; this project does not include or explain the jailbreak.

## 1. Pick a model

| | **Qwen4-35B-A3B** (recommended) | **Qwen3.8-Flash-Next** | **GLM-5.3-Flash** | **DeepSeek-V4.1-Flash-1214** |
|---|---|---|---|---|
| speed | 87-94 tok/s (126 tok/s across 4 agents) | 45-57 tok/s | about 18-20 tok/s | streaming + DSpark 3-stage MTP |
| size | 35B total, 3B active | 125B total, 6B active | 321B total, 18B active | 763B total, 16B active |
| where the weights live | all in GPU memory | experts stream from the SSD | experts stream from the SSD | hVQ 1.6 bpw experts + MXFP4 Engram stream from SSD |
| download | about 32 GiB | about 40 GB of experts + a 102 GB n-gram table | about 93 GiB | ~204 GiB packed (hVQ + MXFP4 Engram + trunk + DSpark) |
| free disk needed | 50 GiB | 330 GiB while converting | 190 GiB | 215 GiB |
| time | download-bound (32 GiB) | longest: download plus conversion of 100+ GB | download-bound (93 GiB), then a long pack step | fastest if pre-packed on a workstation (`DS41_FROM_SPARK`) |
| strengths | fastest, 1M-token context, images and video, runtime abliteration | 262k context, 1-second session resume | strong reasoning and coding, vision, PDFs | frontier intelligence, 1M-token sparse KV, wide prefill, runtime abliteration |
| command name | `qwen4` | `qwen38` | `glm` | `ds41` |

You can install all four (subject to SSD space); only one runs at a time (they share the same memory). Switching between installed models takes from about 20 seconds to a few minutes while the new one loads.

## 2. One-time console preparation (cannot be automated)

These steps change the boot parameters, so they need one soft reboot. Do them once.

1. **Safety rules.** Never connect the console to PSN or update the firmware past 13.x. Reboot with
   `sudo systemctl reboot` only (a soft reboot); a cold boot returns to game mode. Never write to USB drives attached to
   the console (device names such as `sda` swap between boots; use `/dev/disk/by-id`).
2. **Clone** the repository on the console: `git clone <this repository> ~/ps5lm/src && cd ~/ps5lm/src`
3. **Packages:** `sudo pacman -S base-devel cmake ninja shaderc vulkan-headers vulkan-radeon liburing python python-numpy python-tokenizers python-jinja python-huggingface-hub git curl`
4. **Boot parameters and AI mode:**
   ```bash
   sudo bash ps5/appliance/ps5lm-min.sh install
   sudo ps5lm-min cmdline        # adds kho=off, udmabuf, ttm and swiotlb parameters
   sudo ps5lm-min boot ai        # next boot comes up as an inference appliance
   sudo systemctl reboot         # soft reboot (kexec)
   ```
5. **Optional, +750 MiB expert tier:** build and load the `ps5lowmem` kernel module from `scripts/console/s31/`
   (see [`ps5/appliance/README.md`](../ps5/appliance/README.md)). Everything runs without it, slightly slower.

## 3. Install a model

```bash
cd ~/ps5lm/src
bash scripts/setup.sh doctor          # read-only check; fix every FAIL line it prints, then run it again
bash scripts/setup.sh all qwen4       # or qwen38, glm, or ds41
```

`all` runs four steps and stops at the first problem; each can also be run alone and is safe to run again:

| step | what it does | notes |
|---|---|---|
| `doctor` | checks the layout, kernel options, boot parameters, build tools, memory, disk | changes nothing; prints the exact fix for each problem |
| `build MODEL` | compiles the engine and the GPU shaders | refuses while an engine is running |
| `fetch MODEL` | downloads the weights and packs them into the engine's format | resumable; checks disk space first |
| `serve MODEL` | starts the engine and the dashboard, waits until it answers, prints the addresses | first start is slower while the pool warms |

When it finishes it prints `http://<console-ip>:8080` (dashboard and chat) and `http://<console-ip>:8081` (API).

## 4. Using it

- Chat and monitor: open `:8080`. Model cards are driven by `scripts/console/models.json` and switch between installed models.
- From a terminal: `bash scripts/console/model_switch.sh status | stop | ds41 | glm | qwen-flash-next | qwen4-resident | qwen4-hybrid`.
- Any OpenAI or Anthropic client works against `:8081`; the API key can be anything.
- Return the console to normal: `sudo ps5lm-min boot game && sudo systemctl reboot`.

## 5. What differs from the author's setup

- **GLM** is repacked from the public EXL3 release (`glm205`, a K3 mix). The author's faster custom pack (`glm2rl2`,
  `--route-bias 0.4`) took an 8-hour requantization on a separate GPU workstation and is not published.
  `setup.sh` selects `glm205` automatically when `glm2rl2` is absent (`GLM_PACK=glm205`).
- **Qwen4** serves `qwen4-resident` (6-bit trunk). The faster `qwen4-resident-k4` needs a 4-bit trunk that is not
  published. `qwen4-hybrid` (3.17 bpw, more quality, slower) needs the `3.17bpw_h4_ng8` branch downloaded and packed
  the same way (`scripts/console/qwen4_dl.sh 3.17bpw_h4_ng8 <dir>` then `pack_qwen4.py`).
- **DeepSeek-V4.1-Flash (`ds41`)** packs hVQ 1.6 bpw experts, a K4 trunk, DSpark 3-stage MTP weights, MXFP4 Engram tables, and optional rank-2 abliteration (`runtime-ds41/tools/pack_ds41.py` + `build_engram_meta.py`). Because packing the raw FP8 Engram shards needs extra temporary disk, packing on a separate workstation and syncing with `DS41_FROM_SPARK=user@host:/path bash scripts/setup.sh fetch ds41` is recommended.
- The Qwen3.8 numbers in the README were measured with the author's fitted router predictor; without it
  (`~/ps5lm/model/pred_s17/`) the engine runs without early prefetch and is somewhat slower.

## 6. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `doctor` prints `boot parameter ... is missing` | step 2.4 not done, or the console cold-booted | repeat step 2.4 and soft reboot |
| `an engine is running` | a previous model is still up | `bash scripts/console/model_switch.sh stop` (and `sudo systemctl stop <unit>` if a service restarts it) |
| `not enough disk` | free space is below the floor for that model | delete old model files you no longer need; never touch USB drives |
| build fails with odd timestamp or "file from the future" errors | no NTP in AI mode, the clock drifted | `sudo date -s '<now>'`, rebuild |
| build killed or console freezes | building next to a running engine | stop the engine first; run `sudo bash scripts/console/preflight.sh --fix` |
| `fetch` stops partway | network drop | run the same command again; it resumes |
| engine log says out of memory | something else holds memory, or two engines started | `model_switch.sh stop`, wait, `serve` again; do not run two engines |
| server not healthy after 8 minutes | the log (path printed by `serve`) says why | most often the build or fetch step did not finish |
| `/dev/ps5lowmem` missing | the optional kernel module is not loaded | optional; see step 2.5 |
