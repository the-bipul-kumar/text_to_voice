# python version 3.9.6
# python --version
# python -m venv venv
# venv/Scripts/activate
# python.exe -m pip install --upgrade pip
# pip install TTS --cache-dir "D:/internship/tts_project/.cache"
# pip uninstall torch torchvision torchaudio
# pip install transformers datasets torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --cache-dir "D:/internship/tts_project/.cache"
# https://developer.nvidia.com/cuda-downloads
# pip install soundfile --cache-dir "D:/internship/tts_project/.cache"
# pip install deepspeed==0.10.3 --cache-dir "D:/internship/tts_project/.cache" optional


import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts, XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
import soundfile as sf

# Fix for PyTorch 2.6+ safe loading:
torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    XttsArgs,
    BaseDatasetConfig
])

config = XttsConfig()
config.load_json("D:/ngaif internship/tts/assets/tts_config/config.json")

model = Xtts.init_from_config(config)

model.load_checkpoint(config, checkpoint_dir="D:/ngaif internship/tts/assets/tts_config", eval=True)


# Step 4: Synthesize the output

def convertTTS(text, input_audio, output_audio):
    outputs = model.synthesize(
        text,
        config,
        speaker_wav=input_audio,  # Replace with the correct path
        gpt_cond_len=3,
        language="en",
    )


# Step 5: Save the synthesized speech to a wav file

    output_wav = outputs['wav']
    sf.write(output_audio, output_wav, config.audio.sample_rate)

    print("Speech synthesis complete and saved to output.wav")

def getData():
    f = open('data.txt','r',encoding='utf-8')
    data = f.read()
    f.close()
    return data
    
   
   
import re

def break_text_by_punctuation(text, max_chunk_size=250):
    # Split the text using regular expression on punctuation marks
    sentences = re.split(r'([.,!?])', text)
    
    chunks = []
    current_chunk = ""
    
    for i in range(0, len(sentences)-1, 2):
        sentence = sentences[i] + sentences[i+1]
        # If adding the sentence to the current chunk exceeds the limit, store the chunk and start a new one
        if len(current_chunk) + len(sentence) > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += sentence

    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

data = break_text_by_punctuation(getData())

count = 1

for d in data:
    print(d)
    convertTTS(d, "input.wav", str(count) + ".wav")
    count = count + 1 