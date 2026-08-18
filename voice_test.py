from faster_whisper import WhisperModel
import sounddevice as sd
import scipy.io.wavfile as wav
import tempfile
import os

print("Loading Whisper model...")

model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)

print("✅ Voice system ready!")
print("🎙️ Speak for 5 seconds...")

duration = 5
sample_rate = 48000
device = 9

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="int16",
    device=device,
    extra_settings=sd.WasapiSettings(exclusive=False)
)

sd.wait()

print("✅ Recording finished!")
print("🔄 Converting speech to text...")

with tempfile.NamedTemporaryFile(
    suffix=".wav",
    delete=False
) as temp:
    filename = temp.name

wav.write(filename, sample_rate, audio)

segments, info = model.transcribe(
    filename,
    language=None,
    vad_filter=True
)

text = " ".join(
    segment.text for segment in segments
).strip()

print("\n" + "=" * 40)

if text:
    print("🗣️ You said:")
    print(text)
else:
    print("❌ No speech detected.")

print("=" * 40)

os.remove(filename)