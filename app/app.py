from flask import Flask, request, jsonify, render_template, url_for
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration
import torchaudio
import os
import uuid
import numpy as np
from scipy.io.wavfile import write as write_wav


# --- 1. Initialization ---
app = Flask(__name__)

# Create a directory for generated audio if it doesn't exist
AUDIO_DIR = os.path.join(app.static_folder, 'audio')
if not os.path.exists(AUDIO_DIR):
    os.makedirs(AUDIO_DIR)

# --- 2. Model Loading ---
# IMPORTANT: This will download the model (a few GB) the first time it's run.
print("Loading MusicGen model...")
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
print("Model loaded.")

# --- 3. Device Configuration (CRITICAL FOR M3 MAC) ---
# Check if MPS (Apple Silicon GPU) is available
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS device (Apple Silicon GPU).")
else:
    device = torch.device("cpu")
    print("MPS not available. Using CPU. This will be much slower.")

model.to(device)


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
        duration_seconds = data.get('duration', 5)

        if not prompt:
            return jsonify({'error': 'Prompt is required.'}), 400

        print(f"Received prompt: '{prompt}' for {duration_seconds} seconds.")

        inputs = processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(device)

        sampling_rate = model.config.audio_encoder.sampling_rate
        max_new_tokens = int(duration_seconds * 50)

        print("Generating audio...")
        audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)
        print("Audio generated.")

        # --- NEW AND IMPROVED SAVING METHOD ---
        print("Converting audio to writable format...")
        # Move tensor to CPU and convert to a NumPy array
        waveform_np = audio_values.cpu().squeeze().numpy()

        # Normalize to 16-bit range and convert to int16
        waveform_int16 = np.int16(waveform_np * 32767)

        filename = f"music_{uuid.uuid4().hex}.wav"
        filepath = os.path.join(AUDIO_DIR, filename)

        print(f"Saving to {filepath} using scipy...")
        # Use scipy to write the wav file
        write_wav(filepath, sampling_rate, waveform_int16)
        print("File saved successfully.")

        audio_url = url_for('static', filename=f'audio/{filename}')

        return jsonify({'audio_url': audio_url})

    except Exception as e:
        # We add this import to get a more detailed error traceback
        import traceback
        print("An error occurred:")
        print(traceback.format_exc())  # This will print the full error to your terminal
        return jsonify({'error': str(e)}), 500

# --- 5. Run the App ---
if __name__ == '__main__':
    # Using 0.0.0.0 to be accessible from outside the Docker container
    app.run(host='0.0.0.0', port=5001, debug=True)