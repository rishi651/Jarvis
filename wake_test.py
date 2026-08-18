import sounddevice as sd
import scipy.io.wavfile as wav
from faster_whisper import WhisperModel
import tempfile
import os
import time

MIC_DEVICE = 9
SAMPLE_RATE = 48000
CHUNK_SECONDS = 3

print("Loading wake-word listener...")

model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)

print("===================================")
print("      JARVIS STANDBY MODE")
print("===================================")
print("Say: Hey JARVIS")
print("Press Ctrl+C to stop.\n")


def listen_chunk():

    audio = sd.rec(
        int(CHUNK_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        device=MIC_DEVICE,
        extra_settings=sd.WasapiSettings(exclusive=False)
    )

    sd.wait()

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as temp:
        filename = temp.name

    wav.write(filename, SAMPLE_RATE, audio)

    segments, info = model.transcribe(
        filename,
        language=None,
        vad_filter=True
    )

    text = " ".join(
        segment.text for segment in segments
    ).strip()

    os.remove(filename)

    return text


while True:

    text = listen_chunk()

    if text:
        print(f"Heard: {text}")

        words = text.lower()

        if "jarvis" in words:
            print("\n🔥 JARVIS ACTIVATED!")
            print("I'm listening...\n")
            break

    time.sleep(0.1)