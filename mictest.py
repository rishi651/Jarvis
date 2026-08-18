import sounddevice as sd
import numpy as np

print("🎙️ Speak for 5 seconds...")

duration = 5
device = 9
sample_rate = 48000

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="float32",
    device=device,
    extra_settings=sd.WasapiSettings(exclusive=False)
)

sd.wait()

volume = np.max(np.abs(audio))

print("\nRecording finished.")
print("Maximum microphone level:", volume)

if volume < 0.001:
    print("❌ Almost no sound detected.")
elif volume < 0.05:
    print("⚠️ Sound detected, but the level is low.")
else:
    print("✅ Microphone is receiving your voice!")