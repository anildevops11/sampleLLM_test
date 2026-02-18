import sounddevice as sd
import numpy as np
import whisper
from transformers import pipeline

class VoiceAssistant:
    def __init__(self, 
                 whisper_model="base",
                 emotion_model="j-hartmann/emotion-english-distilroberta-base",
                 llm_model="microsoft/Phi-3-mini-4k-instruct"):
        """
        Initialize the voice assistant with all required models.
        
        Args:
            whisper_model: Whisper model size (tiny, base, small, medium, large)
            emotion_model: HuggingFace emotion classification model
            llm_model: HuggingFace text generation model
        """
        print("Loading Whisper model...")
        self.whisper_model = whisper.load_model(whisper_model)
        
        print("Loading emotion classifier...")
        self.emotion_classifier = pipeline(
            "text-classification",
            model=emotion_model,
            top_k=1
        )
        
        print("Loading local LLM...")
        self.llm = pipeline(
            "text-generation",
            model=llm_model,
            max_new_tokens=150,
            device_map="auto"
        )
        
        print("All models loaded successfully!\n")
    
    def record_audio(self, duration=5, fs=16000):
        """
        Record audio from microphone.
        
        Args:
            duration: Recording duration in seconds
            fs: Sample rate in Hz
            
        Returns:
            Audio data as numpy array
        """
        print(f"Listening for {duration} seconds...")
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()
        return audio.flatten()
    
    def transcribe(self, audio):
        """
        Transcribe audio to text using Whisper.
        
        Args:
            audio: Audio data as numpy array
            
        Returns:
            Transcribed text
        """
        result = self.whisper_model.transcribe(audio)
        return result["text"]
    
    def detect_emotion(self, text):
        """
        Detect emotion from text.
        
        Args:
            text: Input text
            
        Returns:
            Detected emotion label
        """
        if not text.strip():
            return "neutral"
        
        result = self.emotion_classifier(text)
        return result[0][0]["label"]
    
    def generate_response(self, text, emotion):
        """
        Generate emotionally appropriate response.
        
        Args:
            text: User's transcribed text
            emotion: Detected emotion
            
        Returns:
            Generated response
        """
        # Build emotion-aware prompt
        system_prompt = """You are an emotionally supportive assistant.
- Understand the emotional state
- Respond in a positive, supportive, encouraging way
- Never dismiss their feelings
- Never give medical or psychological advice
- Keep responses short, warm, and human-like (1-3 sentences)
- If emotion is negative (sad, angry, fear), acknowledge it gently
- If emotion is positive (joy, surprise), amplify it with encouragement"""
        
        prompt = f"""{system_prompt}

User said: "{text}"
Detected emotion: {emotion}

Respond with empathy and positivity:"""
        
        response = self.llm(prompt, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9)
        return response[0]["generated_text"][len(prompt):].strip()
    
    def run(self):
        """
        Run the voice assistant in continuous loop.
        """
        print("Voice Assistant started! Press Ctrl+C to stop.\n")
        print("=" * 60)
        
        try:
            while True:
                # Record audio
                audio = self.record_audio()
                
                # Transcribe
                print("Transcribing...")
                text = self.transcribe(audio)
                print(f"You said: {text}")
                
                if not text.strip():
                    print("No speech detected. Listening again...\n")
                    continue
                
                # Detect emotion
                print("Detecting emotion...")
                emotion = self.detect_emotion(text)
                print(f"Detected emotion: {emotion}")
                
                # Generate response
                print("Generating response...")
                response = self.generate_response(text, emotion)
                print(f"Assistant: {response}")
                
                print("=" * 60 + "\n")
                
        except KeyboardInterrupt:
            print("\n\nVoice Assistant stopped. Goodbye!")
        except Exception as e:
            print(f"\nError: {e}")
            print("Continuing to next iteration...\n")


if __name__ == "__main__":
    # Initialize and run the assistant
    assistant = VoiceAssistant(
        whisper_model="base",
        emotion_model="j-hartmann/emotion-english-distilroberta-base",
        llm_model="microsoft/Phi-3-mini-4k-instruct"  # Small, fast model
    )
    
    assistant.run()
