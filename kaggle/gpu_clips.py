# =============================================================================
#  Runs on Kaggle's FREE GPU (T4 x2 or P100). Started automatically by GitHub
#  Actions with `kaggle kernels push`. Output files land in /kaggle/working and
#  are downloaded back with `kaggle kernels output`.
#
#  MODE = "benchmark": tests which free video model is fastest / best on this GPU.
#  MODE = "job":       makes the clips for one Short from JOB (filled in by GitHub).
# =============================================================================
MODE = "benchmark"
JOB = {}          # <- replaced by GitHub Actions with today's shot list (JSON)

import gc, json, os, subprocess, sys, time, traceback, urllib.request
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./kaggle_out"
os.makedirs(OUT, exist_ok=True)
LOG = []


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)
    with open(f"{OUT}/log.txt", "a") as f:
        f.write(msg + "\n")


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=False)


# ---------------------------------------------------------------- install
if not os.environ.get("CHILD_FN"):   # install once, in the parent only
    sh("pip install -q -U diffusers transformers accelerate ftfy imageio imageio-ffmpeg sentencepiece peft")

import numpy as np
import torch
from PIL import Image
from diffusers.utils import export_to_video

# NOTE: CUDA must NOT be initialised in the parent process: every heavy step runs in a
# forked child process, so all its RAM/VRAM is returned when the child exits.
_smi = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                      capture_output=True, text=True).stdout.strip().splitlines()
N_GPU = len(_smi)
GPU = _smi[0] if _smi else "cpu"
# T4 / P100 have no fast bfloat16 -> use float16 for speed, float32 VAE for safety
DTYPE = torch.bfloat16 if any(k in GPU for k in ("A100", "L4", "H100", "A10", "RTX")) else torch.float16
log(f"GPU: {GPU} x{N_GPU}, dtype={DTYPE}")


def in_child(fn, *args):
    """Run fn(*args) in a brand-new Python process (fresh CUDA + RAM, all freed on exit).
    Returns the exit code (non-zero = crashed / killed, e.g. out of memory)."""
    args_file = f"{OUT}/_child_args_{fn.__name__}.json"
    json.dump(list(args), open(args_file, "w"))
    env = dict(os.environ, CHILD_FN=fn.__name__, CHILD_ARGS=args_file)
    code = subprocess.run([sys.executable, os.path.abspath(__file__)], env=env).returncode
    if code != 0:
        log(f"child {fn.__name__} exited with code {code}")
    return code


W, H = 480, 832          # portrait (9:16-ish), upscaled to 1080x1920 later by FFmpeg
STYLE = ("soft 3D cartoon animation style, cute kids show, pastel colors, smooth gentle motion, "
         "stable camera, clean shapes, high quality")
NEG = ("blurry, glitch, distorted face, extra limbs, extra fingers, flicker, text, watermark, "
       "scary, dark, realistic photo, fast camera shake, morphing")


def free():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- images
def load_image(url_or_path):
    if url_or_path.startswith("http"):
        p = f"{OUT}/_dl_{abs(hash(url_or_path))}.png"
        urllib.request.urlretrieve(url_or_path, p)
        url_or_path = p
    return Image.open(url_or_path).convert("RGBA")


_sdxl = None


def background(prompt, seed=0):
    """Background image with SDXL base 1.0 (open licence, commercial use OK)."""
    global _sdxl
    from diffusers import StableDiffusionXLPipeline
    if _sdxl is None:
        _sdxl = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16",
            use_safetensors=True)
        _sdxl.enable_model_cpu_offload()
    g = torch.Generator("cpu").manual_seed(seed)
    img = _sdxl(f"{prompt}, empty scene, no characters, {STYLE}", negative_prompt=NEG + ", people, animals",
                width=832, height=1216, num_inference_steps=28, guidance_scale=6.0, generator=g).images[0]
    return img.resize((W, H), Image.LANCZOS)


def unload_sdxl():
    global _sdxl
    _sdxl = None
    free()


def composite(bg, character_rgba, height_frac=0.55, x_frac=0.5):
    """Put the (transparent PNG) character on the background -> first frame.
    Using YOUR character image every time keeps the hero consistent."""
    bg = bg.convert("RGB").copy()
    ch = character_rgba
    h = int(H * height_frac)
    ch = ch.resize((int(ch.width * h / ch.height), h), Image.LANCZOS)
    bg.paste(ch, (int(W * x_frac - ch.width / 2), int(H * 0.94) - h), ch)
    return bg


# ---------------------------------------------------------------- video models
# Each candidate: how to load + how to call. The benchmark tries them in order and
# records speed; failures (out of memory, missing model) are logged and skipped.
CANDIDATES = {
    # offload="sequential": streams weights layer by layer -> fits the 15 GB T4 (slower but works)
    "wan22_ti2v_5b": dict(repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers", kind="wan", steps=20, frames=49, fps=24,
                          offload="sequential"),
    "fastwan22_5b": dict(repo="FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", kind="wan", steps=4,
                         frames=49, fps=24, guidance=1.0, offload="sequential"),
    "ltx_video_2b": dict(repo="Lightricks/LTX-Video", kind="ltx", steps=30, frames=97, fps=24),
}


class VideoModel:
    def __init__(self, name):
        self.name, self.cfg = name, CANDIDATES[name]
        c = self.cfg
        if c["kind"] == "wan":
            from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
            vae = AutoencoderKLWan.from_pretrained(c["repo"], subfolder="vae", torch_dtype=torch.float32)
            self.pipe = WanImageToVideoPipeline.from_pretrained(c["repo"], vae=vae, torch_dtype=DTYPE)
        else:
            from diffusers import LTXImageToVideoPipeline
            self.pipe = LTXImageToVideoPipeline.from_pretrained(c["repo"], torch_dtype=DTYPE)
        if c.get("offload") == "sequential":
            self.pipe.enable_sequential_cpu_offload()
        else:
            self.pipe.enable_model_cpu_offload()
        try:
            self.pipe.vae.enable_tiling()
        except Exception:
            pass

    def clip(self, first_frame, prompt, seed=0, last_frame=None):
        c = self.cfg
        kw = dict(image=first_frame, prompt=f"{prompt}. {STYLE}", negative_prompt=NEG,
                  width=W, height=H, num_frames=c["frames"], num_inference_steps=c["steps"],
                  generator=torch.Generator("cpu").manual_seed(seed))
        if c["kind"] == "wan":
            kw["guidance_scale"] = c.get("guidance", 5.0)
            if last_frame is not None:
                kw["last_image"] = last_frame
        else:
            kw["guidance_scale"] = c.get("guidance", 3.0)
        frames = self.pipe(**kw).frames[0]
        return frames

    def close(self):
        del self.pipe
        free()


def save_clip(frames, path, fps):
    export_to_video(frames, path, fps=fps)
    last = frames[-1]
    if not isinstance(last, Image.Image):
        last = Image.fromarray((np.asarray(last) * 255).astype("uint8") if np.asarray(last).max() <= 1
                               else np.asarray(last).astype("uint8"))
    return last


def contact_sheet(frames, path, n=6):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    ims = []
    for i in idx:
        f = frames[i]
        if not isinstance(f, Image.Image):
            a = np.asarray(f)
            f = Image.fromarray((a * 255).astype("uint8") if a.max() <= 1 else a.astype("uint8"))
        ims.append(f.resize((W // 2, H // 2)))
    sheet = Image.new("RGB", (W // 2 * n, H // 2))
    for k, im in enumerate(ims):
        sheet.paste(im, (k * W // 2, 0))
    sheet.save(path)


# ---------------------------------------------------------------- placeholder hero
def placeholder_character():
    """Simple robot drawn in code, used only when no character image is given."""
    from PIL import ImageDraw
    im = Image.new("RGBA", (360, 520), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((95, 440, 165, 510), 20, fill=(70, 75, 95))
    d.rounded_rectangle((195, 440, 265, 510), 20, fill=(70, 75, 95))
    d.rounded_rectangle((65, 250, 295, 455), 40, fill=(79, 163, 255), outline=(40, 40, 60), width=5)
    d.rounded_rectangle((50, 65, 310, 255), 55, fill=(79, 163, 255), outline=(40, 40, 60), width=5)
    d.rounded_rectangle((80, 95, 280, 230), 40, fill=(225, 240, 255))
    for x in (132, 228):
        d.ellipse((x - 26, 124, x + 26, 176), fill="white", outline=(40, 40, 60), width=4)
        d.ellipse((x - 10, 140, x + 14, 164), fill=(30, 30, 50))
    d.arc((158, 180, 202, 215), 20, 160, fill=(40, 40, 60), width=5)
    d.line((180, 65, 180, 30), fill=(40, 40, 60), width=6)
    d.ellipse((164, 10, 196, 42), fill=(255, 200, 60))
    return im


# ---------------------------------------------------------------- modes
def stage_first_frame(prompt, seed, hero_spec, out_png):
    """Child process: SDXL background + hero composite -> first frame PNG."""
    bg = background(prompt, seed=seed)
    if hero_spec.get("character_b64"):
        import base64, io
        hero = Image.open(io.BytesIO(base64.b64decode(hero_spec["character_b64"]))).convert("RGBA")
    elif hero_spec.get("character_url"):
        hero = load_image(hero_spec["character_url"])
    else:
        hero = placeholder_character()
    composite(bg, hero, hero_spec.get("hero_height", 0.55)).save(out_png)


def stage_bench_model(name, first_png, prompt, out_json):
    """Child process: load one video model, make one test clip, record timings."""
    r = {"model": name, **CANDIDATES[name]}
    try:
        t0 = time.time()
        m = VideoModel(name)
        r["load_sec"] = round(time.time() - t0, 1)
        t1 = time.time()
        frames = m.clip(Image.open(first_png).convert("RGB"), prompt, seed=7)
        r["clip_sec"] = round(time.time() - t1, 1)
        r["clip_len_sec"] = round(len(frames) / CANDIDATES[name]["fps"], 2)
        save_clip(frames, f"{OUT}/bench_{name}.mp4", CANDIDATES[name]["fps"])
        contact_sheet(frames, f"{OUT}/bench_{name}_frames.jpg")
        r["gpu_sec_per_video_sec"] = round(r["clip_sec"] / r["clip_len_sec"], 1)
        r["ok"] = True
    except Exception as e:
        r["ok"] = False
        r["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        log(traceback.format_exc())
    json.dump(r, open(out_json, "w"), indent=1)


def run_benchmark():
    report = {"gpu": GPU, "n_gpu": N_GPU, "size": [W, H], "results": []}
    first = f"{OUT}/bench_first_frame.png"
    t = time.time()
    in_child(stage_first_frame, "a bright friendly science lab for kids with colorful bottles", 1, {}, first)
    report["first_frame_sec"] = round(time.time() - t, 1)
    prompt = "a cute blue robot waves hello happily and tilts its head, gentle bounce"
    only = os.environ.get("BENCH_ONLY")
    order = ["fastwan22_5b", "wan22_ti2v_5b"]   # LTX rejected: character melts
    for name in order:
        if only and name not in only.split(","):
            continue
        out_json = f"{OUT}/bench_{name}.json"
        code = in_child(stage_bench_model, name, first, prompt, out_json)
        if os.path.exists(out_json):
            r = json.load(open(out_json))
        else:
            r = {"model": name, "ok": False, "error": f"process died (exit {code}), probably out of RAM/VRAM"}
        log(json.dumps(r))
        report["results"].append(r)
        import shutil   # free disk before the next model
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" +
                                         CANDIDATES[name]["repo"].replace("/", "--")), ignore_errors=True)
        sh("df -h / | tail -1; free -g | head -2")
        json.dump(report, open(f"{OUT}/benchmark.json", "w"), indent=1)
    ok = [r for r in report["results"] if r.get("ok")]
    if ok:
        best = min(ok, key=lambda r: r["gpu_sec_per_video_sec"])
        report["fastest"] = best["model"]
        # ~4.2 free GPU hours/day -> how many ~30 s Shorts per day
        report["shorts_per_day_estimate"] = round(4.2 * 3600 / (best["gpu_sec_per_video_sec"] * 30 + 300), 1)
    json.dump(report, open(f"{OUT}/benchmark.json", "w"), indent=1)
    log("BENCHMARK DONE\n" + json.dumps(report, indent=1))


def stage_job_video(job, first_png):
    m = VideoModel(job.get("model", "fastwan22_5b"))
    fps = m.cfg["fps"]
    frame = Image.open(first_png).convert("RGB")
    manifest = {"fps": fps, "clips": [], "gpu": GPU}
    for i, shot in enumerate(job["shots"]):
        t0 = time.time()
        frames = m.clip(frame, shot["prompt"], seed=shot.get("seed", i))
        path = f"{OUT}/clip_{i:02d}.mp4"
        frame = save_clip(frames, path, fps)          # last frame -> first frame of next shot
        manifest["clips"].append({"file": os.path.basename(path), "frames": len(frames),
                                  "sec": round(time.time() - t0, 1), "prompt": shot["prompt"]})
        json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
        log(f"shot {i + 1}/{len(job['shots'])} done in {time.time() - t0:.0f}s")


def run_job(job):
    """Shots are chained: the last frame of each clip is the first frame of the next,
    so the motion stays smooth and the hero stays the same."""
    t = time.time()
    first = f"{OUT}/shot_00_first.png"
    if in_child(stage_first_frame, job["background_prompt"], job.get("seed", 0), job, first) != 0:
        raise RuntimeError("first frame failed")
    if in_child(stage_job_video, job, first) != 0:
        raise RuntimeError("video stage failed")
    m = json.load(open(f"{OUT}/manifest.json"))
    m["total_sec"] = round(time.time() - t, 1)
    json.dump(m, open(f"{OUT}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("CHILD_FN"):          # we are a child process: run one stage and exit
        globals()[os.environ["CHILD_FN"]](*json.load(open(os.environ["CHILD_ARGS"])))
        sys.exit(0)
    try:
        if MODE == "job" and JOB:
            run_job(JOB)
        else:
            run_benchmark()
    except Exception:
        log(traceback.format_exc())
        raise
