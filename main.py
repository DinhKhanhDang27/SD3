# ===============================
# 0) Runtime setup (Kaggle)
# - Turn ON: Settings > Internet
# - Accelerator: 2 x T4 GPU
# - (Optional) Add a Kaggle Secret: NGROK_AUTHTOKEN
# ===============================

import os, sys, subprocess, importlib, shutil, random

# Helper: install a package only if missing
def ensure(pkg, pip_name=None):
    pip_name = pip_name or pkg
    try:
        importlib.import_module(pkg)
        print(f"✓ {pkg} already available")
    except Exception:
        print(f"Installing {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", pip_name])

# Core libs (install ONLY if missing)
ensure("torch")
ensure("diffusers")
ensure("transformers")
ensure("accelerate")
ensure("safetensors")
ensure("einops")
ensure("gradio")

# Optional: tunneling
try:
    ensure("pyngrok", "pyngrok")
except Exception:
    pass

print("\nEnvironment ready.")

# ===============================
# 1) GPU check & Torch dtype
# ===============================
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU[{i}] -> {props.name}, {props.total_memory/1024**3:.1f} GB")

DTYPE = torch.float16  # SD3-Medium works well with fp16

# ===============================
# 2) Load SD3-Medium with Diffusers (multi-GPU)
# ===============================
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import login as hf_login
from kaggle_secrets import UserSecretsClient

# Đọc token từ Kaggle Secrets
user_secrets = UserSecretsClient()
HF_TOKEN = user_secrets.get_secret("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("⚠️ Bạn chưa set HF_TOKEN trong Kaggle Secrets (tên: HF_TOKEN)")

# Login vào Hugging Face
try:
    hf_login(token=HF_TOKEN)
    os.environ["HF_TOKEN"] = HF_TOKEN  # lưu vào env để from_pretrained dùng
    print("✅ Logged in to Hugging Face")
except Exception as e:
    print("❌ Could not login to Hugging Face:", e)

model_id = "stabilityai/stable-diffusion-3-medium-diffusers"

# ===============================
# 2.5) Load pipeline (multi-GPU)
# ===============================
pipe = StableDiffusion3Pipeline.from_pretrained(
    model_id,
    torch_dtype=DTYPE,
    use_safetensors=True,
    token=HF_TOKEN,
    device_map="balanced"   # tự động phân bố lên 2 GPU
)

# Bật tối ưu bộ nhớ
pipe.enable_attention_slicing()
try:
    pipe.enable_xformers_memory_efficient_attention()
    print("✅ Enabled xformers memory efficient attention")
except Exception as e:
    print("⚠️ xformers not available:", e)

print("✅ SD3-Medium pipeline ready (multi-GPU with device_map=auto)")

# ===============================
# 3) Gradio Web UI
# ===============================
import gradio as gr

DEFAULT_PROMPT = "a cinematic photo of a corgi astronaut walking on the moon, ultra-detailed, dramatic lighting"
DEFAULT_NEG = "lowres, blurry, watermark, text artifacts"

RES_CHOICES = [
    ("1024 x 1024", (1024, 1024)),
    ("832 x 1216", (832, 1216)),
    ("1216 x 832", (1216, 832)),
    ("768 x 1344", (768, 1344)),
    ("1344 x 768", (1344, 768))
]

def infer(prompt, neg_prompt, steps, guidance, seed, res_label):
    width, height = dict(RES_CHOICES)[res_label]
    if seed == -1 or seed is None:
        seed = random.randint(0, 2**32 - 1)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    image = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
        generator=generator,
    ).images[0]
    return image, seed

with gr.Blocks(title="SD3-Medium Web UI") as demo:
    gr.Markdown("# Stable Diffusion 3 Medium — Gradio Web UI (Kaggle)\nUse the left panel to set your prompt and generation parameters.")
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
            neg = gr.Textbox(label="Negative prompt", value=DEFAULT_NEG, lines=2)
            res = gr.Dropdown(choices=[c[0] for c in RES_CHOICES], value="1024 x 1024", label="Resolution")
            steps = gr.Slider(5, 60, value=28, step=1, label="Steps")
            guidance = gr.Slider(0.0, 15.0, value=5.5, step=0.1, label="Guidance scale")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1=random)")
            run = gr.Button("Generate", variant="primary")
        with gr.Column(scale=2):
            out_img = gr.Image(label="Output", type="pil")
            out_seed = gr.Number(label="Used seed", interactive=False)
    run.click(infer, inputs=[prompt, neg, steps, guidance, seed, res], outputs=[out_img, out_seed])

# ===============================
# 4) Launch UI (local in Kaggle)
# ===============================
PORT = int(os.environ.get("PORT", 7861))
print(f"Launching Gradio on 0.0.0.0:{PORT} ...")
demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=True,          # thêm dòng này
    inline=False,
    show_error=True
)

# ===============================
# 5) (Optional) Expose publicly with Ngrok
# ===============================
try:
    from pyngrok import ngrok
    token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if token:
        ngrok.set_auth_token(token)
        public_url = ngrok.connect(PORT, bind_tls=True).public_url
        print("\nPublic URL (Ngrok):", public_url)
        print("Keep this notebook running to keep the tunnel alive.")
    else:
        print("Ngrok not configured. Set NGROK_AUTHTOKEN in Kaggle Secrets to enable tunneling.")
except Exception as e:
    print("Ngrok setup skipped or failed:", e)
