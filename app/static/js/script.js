document.addEventListener('DOMContentLoaded', () => {
    const generateBtn = document.getElementById('generate-btn');
    const promptInput = document.getElementById('prompt-input');
    const durationSlider = document.getElementById('duration-slider');
    const durationValue = document.getElementById('duration-value');
    const loader = document.getElementById('loader');
    const resultContainer = document.getElementById('result-container');
    const audioPlayer = document.getElementById('audio-player');

    // Update duration display
    durationSlider.addEventListener('input', () => {
        durationValue.textContent = durationSlider.value;
    });

    generateBtn.addEventListener('click', async () => {
        const prompt = promptInput.value.trim();
        const duration = parseInt(durationSlider.value, 10);

        if (!prompt) {
            alert('Please enter a music description.');
            return;
        }

        // --- UI Updates: Show loading state ---
        generateBtn.disabled = true;
        generateBtn.textContent = 'Generating...';
        loader.classList.remove('hidden');
        resultContainer.classList.add('hidden');

        try {
            const response = await fetch('/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ prompt, duration }),
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Something went wrong on the server.');
            }

            const data = await response.json();

            // --- UI Updates: Show result ---
            audioPlayer.src = data.audio_url;
            resultContainer.classList.remove('hidden');

        } catch (error) {
            console.error('Error:', error);
            alert(`An error occurred: ${error.message}`);
        } finally {
            // --- UI Updates: Reset button and hide loader ---
            generateBtn.disabled = false;
            generateBtn.textContent = 'Generate Music';
            loader.classList.add('hidden');
        }
    });
});