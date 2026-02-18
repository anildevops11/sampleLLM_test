# Local LLM Voice Assistant with Emotion Detection

A privacy-focused voice assistant that runs entirely on your local machine. It uses OpenAI Whisper for speech-to-text, transformer models for emotion detection, and Hugging Face models for generating emotionally intelligent responses.

## Features

- **Speech-to-Text**: OpenAI Whisper (runs locally on CPU/GPU)
- **Emotion Detection**: Detects joy, sadness, anger, fear, surprise, and neutral emotions
- **Local LLM**: Uses Phi-3 Mini or other Hugging Face models
- **Privacy-First**: All processing happens locally, no API calls
- **Emotionally Intelligent**: Responds appropriately based on detected emotions

## Installation

1. Install Python dependencies:
```bash
pip install torch sounddevice numpy openai-whisper transformers accelerate
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

## Usage

Run the voice assistant:
```bash
python voice_assistant.py
```

The assistant will:
1. Listen for 5 seconds
2. Transcribe your speech
3. Detect your emotion
4. Generate an emotionally appropriate response
5. Repeat continuously until you press Ctrl+C

## Configuration

You can customize the assistant by modifying the initialization parameters:

```python
assistant = VoiceAssistant(
    whisper_model="base",  # Options: tiny, base, small, medium, large
    emotion_model="j-hartmann/emotion-english-distilroberta-base",
    llm_model="microsoft/Phi-3-mini-4k-instruct"  # Or any HuggingFace model
)
```

## Hardware Requirements

- **Minimum**: 8GB RAM, CPU only
- **Recommended**: 16GB RAM, NVIDIA GPU with CUDA support
- **Disk Space**: ~5-10GB for models

## Troubleshooting

**No microphone detected:**
- Check your microphone permissions
- Ensure your microphone is set as the default input device

**Out of memory:**
- Use a smaller Whisper model (tiny or base)
- Use a smaller LLM model

**Slow performance:**
- Use GPU acceleration (install CUDA)
- Use smaller models

## License

MIT License - Feel free to use and modify!
