from flask import Flask, request, jsonify, render_template, url_for
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration
import os
import uuid
import numpy as np
from scipy.io.wavfile import write as write_wav
import traceback # Keep this for good error logging

# --- 1. Initialization ---
app = Flask(__name__)

# Create a directory for generated audio if it doesn't exist
AUDIO_DIR = os.path.join('static', 'audio')
if not os.path.exists(AUDIO_DIR):
    os.makedirs(AUDIO_DIR)

# --- 2. Model Loading ---
print("Loading MusicGen model...")
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
print("Model loaded.")

# --- 3. Device Configuration (FOR AWS NVIDIA GPU) ---
# Check for NVIDIA's CUDA, which is what AWS GPU instances use
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA device (NVIDIA GPU).")
else:
    device = torch.device("cpu")
    print("CUDA not available. Using CPU. This will be slow.")

# Move model to the GPU and use half-precision for a significant speed boost
model.to(device).to(torch.float16)


# --- 4. API Routes ---
@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')


@app.route('/generate', methods=['POST'])
def generate_music():
    """The main endpoint for generating music."""
    try:
        data = request.get_json()
        prompt = data.get('prompt')
        duration_seconds = int(data.get('duration', 5)) # Ensure duration is an integer

        if not prompt:
            return jsonify({'error': 'Prompt is required.'}), 400

        print(f"Received prompt: '{prompt}' for {duration_seconds} seconds.")
        
        # Use half-precision inputs to match the model
        inputs = processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(device)

        sampling_rate = model.config.audio_encoder.sampling_rate
        # A more accurate way to calculate tokens for generation
        max_new_tokens = int(duration_seconds * model.config.frame_rate) 

        print("Generating audio...")
        # Use do_sample=True for more varied and less deterministic outputs
        audio_values = model.generate(**inputs, do_sample=True, guidance_scale=3, max_new_tokens=max_new_tokens)
        print("Audio generated.")

        print("Converting and saving audio...")
        # Move tensor to CPU, ensure it's float32 for numpy conversion, and remove batch dim
        waveform_np = audio_values.cpu().float().squeeze().numpy()

        waveform_int16 = np.int16(waveform_np * 32767)

        filename = f"music_{uuid.uuid4().hex}.wav"
        filepath = os.path.join(AUDIO_DIR, filename)

        write_wav(filepath, sampling_rate, waveform_int16)
        print(f"File saved successfully to {filepath}")

        # The URL must point to the 'static' directory path
        audio_url = url_for('static', filename=f'audio/{filename}')
        return jsonify({'audio_url': audio_url})

    except Exception as e:
        print("An error occurred:")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

# --- 5. Run the App ---
if __name__ == '__main__':
    # Run on 0.0.0.0 to be accessible from the public IP.
    # Set debug=False for a production-like environment.
    app.run(host='0.0.0.0', port=5001, debug=False)
