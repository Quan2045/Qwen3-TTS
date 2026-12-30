"""Voice samples for a narrator: the same text read by several open models on CPU.  usage: python make.py custom06|custom17|design|vox|kokoro"""
import os, sys, time
import numpy as np, soundfile as sf, torch
torch.set_num_threads(os.cpu_count()); torch.manual_seed(7); os.makedirs("out", exist_ok=True)
TEXT = "九后面跟着零，也不算，因为零比九小。接下来看 range，它用来产生一串整数。只写一个数，就是终点：从零开始，不包含五。所以这道题要写 range，长度减一。"
CALM = "用低沉、有磁性的声音，像老师一样平稳、清楚地讲课，语句连贯自然，停顿短。"
DESIGNS = {
    "A": "成年男性，三十五岁左右，低沉浑厚、富有磁性的男中低音，胸腔共鸣明显，语速适中，语气沉稳亲切，像纪录片旁白，普通话标准。",
    "B": "成熟男声，四十岁左右，音调低，声音温暖醇厚，略带沙哑的磁性，讲课时耐心从容，语句连贯自然，普通话标准。",
    "C": "年轻成年男性，二十八岁左右，低音，干净有磁性，像深夜电台主持人，说话松弛自然，吐字清晰，普通话标准。"}
def save(name, wav, sr, t0):
    wav = np.asarray(wav, dtype=np.float32).squeeze(); sf.write(f"out/{name}.wav", wav, sr)
    print(f"{name}: {len(wav) / sr:.1f}s of speech in {time.time() - t0:.0f}s", flush=True)
def f0(w, sr):
    import librosa
    p, v, _ = librosa.pyin(np.asarray(w, dtype=np.float32), fmin=55, fmax=350, sr=sr); return float(np.nanmedian(p))
kind = sys.argv[1]
if kind in ("custom06", "custom17", "design"):
    from qwen_tts import Qwen3TTSModel
    repo = {"custom06": "0.6B-CustomVoice", "custom17": "1.7B-CustomVoice", "design": "1.7B-VoiceDesign"}[kind]
    m = Qwen3TTSModel.from_pretrained(f"Qwen/Qwen3-TTS-12Hz-{repo}", device_map="cpu", dtype=torch.float32)
    if kind == "design":
        for k, d in DESIGNS.items():
            t = time.time(); w, sr = m.generate_voice_design(text=TEXT, language="Chinese", instruct=d); save(f"qwen-design-{k}", w[0], sr, t)
    else:
        kw = {"instruct": CALM} if kind == "custom17" else {}
        for s in ("Uncle_Fu", "Aiden"):
            t = time.time(); w, sr = m.generate_custom_voice(text=TEXT, language="Chinese", speaker=s, **kw); save(f"qwen-{kind[-2:]}-{s}", w[0], sr, t)
elif kind == "vox":
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    for k in ("A", "B"):
        t = time.time(); w = m.generate(text=f"({DESIGNS[k]}){TEXT}", cfg_value=2.0, inference_timesteps=10); save(f"voxcpm2-{k}", w, m.tts_model.sample_rate, t)
else:
    from huggingface_hub import HfApi
    from kokoro import KModel, KPipeline
    R = "hexgrad/Kokoro-82M-v1.1-zh"; en = KPipeline(lang_code="a", repo_id=R, model=False)
    m = KModel(repo_id=R).eval(); p = KPipeline(lang_code="z", repo_id=R, model=m, en_callable=lambda x: next(en(x)).phonemes)
    names = [f[7:-3] for f in HfApi().list_repo_files(R) if f.startswith("voices/zm_")]
    say = lambda text, v: np.concatenate([r.audio.numpy() for r in p(text, voice=v, speed=1.0)])
    pitch = sorted((f0(say("只写一个数，就是终点，从零开始。", v), 24000), v) for v in names); print(pitch, flush=True)
    for hz, v in pitch[:4]:
        t = time.time(); save(f"kokoro-{v}-{hz:.0f}Hz", say(TEXT, v), 24000, t)
