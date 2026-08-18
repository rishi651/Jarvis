import ollama
import pyttsx3
import sounddevice as sd
import scipy.io.wavfile as wav
from faster_whisper import WhisperModel
import tempfile
import os
import time

# =========================
# CONFIG
# =========================

MODEL_NAME = "qwen2.5:3b"

MIC_DEVICE = 9
SAMPLE_RATE = 48000

WAKE_SECONDS = 3
TALK_SECONDS = 6


# =========================
# LOAD MODELS
# =========================

print("Loading JARVIS...")

whisper = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)

engine = pyttsx3.init()

engine.setProperty("rate", 165)
engine.setProperty("volume", 1.0)

print("✅ JARVIS loaded.")


# =========================
# MEMORY
# =========================

messages = [
    {
        "role": "system",
        "content": (
            "You are JARVIS, Maulik's personal AI assistant. "
            "You understand Hindi, English and Hinglish. "
            "Reply naturally in the same language style Maulik uses. "
            "Keep normal conversation concise and friendly."
        )
    }
]


# =========================
# SPEAK
# =========================

def speak(text):

    print(f"\n🤖 JARVIS: {text}\n")

    engine.say(text)
    engine.runAndWait()


# =========================
# RECORD AUDIO
# =========================

def record_audio(seconds):

    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        device=MIC_DEVICE,
        extra_settings=sd.WasapiSettings(exclusive=False)
    )

    sd.wait()

    return audio


# =========================
# SPEECH TO TEXT
# =========================

def transcribe(audio):

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as temp:

        filename = temp.name

    wav.write(
        filename,
        SAMPLE_RATE,
        audio
    )

    segments, info = whisper.transcribe(
        filename,
        language=None,
        vad_filter=True
    )

    text = " ".join(
        segment.text for segment in segments
    ).strip()

    os.remove(filename)

    return text


# =========================
# WAIT FOR JARVIS
# =========================

def wait_for_wake_word():

    while True:

        print("👂 Waiting for 'Hey JARVIS'...")

        audio = record_audio(WAKE_SECONDS)

        text = transcribe(audio)

        if text:

            print(f"Heard: {text}")

            if "jarvis" in text.lower():

                return True

        time.sleep(0.1)


# =========================
# LISTEN TO USER
# =========================

def listen_to_user():

    print("\n🎙️ I'm listening...")

    audio = record_audio(TALK_SECONDS)

    text = transcribe(audio)

    return text


# =========================
# ASK AI
# =========================

def ask_jarvis(user_text):

    messages.append({
        "role": "user",
        "content": user_text
    })

    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages
    )

    reply = response["message"]["content"]

    messages.append({
        "role": "assistant",
        "content": reply
    })

    return reply


# =========================
# START
# =========================

speak(
    "Hello Maulik. JARVIS is online."
)

while True:

    # WAIT FOR WAKE WORD

    wait_for_wake_word()

    speak(
        "Yes Maulik, I'm listening."
    )

    # LISTEN TO QUESTION

    user_text = listen_to_user()

    if not user_text:

        speak(
            "I didn't hear you."
        )

        continue

    print(f"\n🗣️ You: {user_text}")

    # EXIT

    if user_text.lower() in [
        "exit",
        "quit",
        "shutdown",
        "goodbye"
    ]:

        speak(
            "Goodbye Maulik."
        )

        break

    # AI

    reply = ask_jarvis(
        user_text
    )

    # SPEAK

    speak(reply)

    print("\n👂 Returning to standby...\n")