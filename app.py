import streamlit as st
import torch
import soundfile as sf
import os
import tempfile
import re
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts, XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig

# PyTorch safe loading fix
torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    XttsArgs,
    BaseDatasetConfig
])

# Load model config
config_path = "D:/ngaif internship/tts/assets/tts_config/config.json"
checkpoint_path = "D:/ngaif internship/tts/assets/tts_config"

config = XttsConfig()
config.load_json(config_path)
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=checkpoint_path, eval=True)

# Break text
def break_text_by_punctuation(text, max_chunk_size=250):
    sentences = re.split(r'([.,!?])', text)
    chunks = []
    current_chunk = ""
    for i in range(0, len(sentences)-1, 2):
        sentence = sentences[i] + sentences[i+1]
        if len(current_chunk) + len(sentence) > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# TTS Function
def convertTTS(text, input_audio_path):
    outputs = model.synthesize(
        text,
        config,
        speaker_wav=input_audio_path,
        gpt_cond_len=3,
        language="en",
    )
    return outputs['wav']

# Streamlit UI
st.title("🗣️ Text to Speech Converter")

uploaded_audio = st.file_uploader("Upload a speaker reference WAV file", type=["wav"])
input_text = st.text_area("Enter text to synthesize")

if st.button("Generate Speech"):
    if uploaded_audio and input_text:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
            tmp_audio.write(uploaded_audio.read())
            input_audio_path = tmp_audio.name

        chunks = break_text_by_punctuation(input_text)
        for idx, chunk in enumerate(chunks):
            audio_data = convertTTS(chunk, input_audio_path)
            output_path = f"output_{idx+1}.wav"
            sf.write(output_path, audio_data, config.audio.sample_rate)
            st.audio(output_path)
            st.success(f"Generated: {output_path}")
    else:
        st.warning("Please upload a speaker audio file and enter text.")

