"""
Audio Capture Module for FinCrime Guardian

Handles microphone audio streaming with rolling buffers.
"""

import numpy as np
import pyaudio
import threading
import time
from typing import Optional, Callable
from collections import deque


class AudioCapture:
    """Audio capture handler with rolling buffer."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = 1024,
        channels: int = 1,
        buffer_duration: float = 5.0  # seconds
    ):
        """
        Initialize audio capture.
        
        Args:
            sample_rate: Audio sample rate (16kHz for Whisper)
            chunk_size: Samples per chunk
            channels: Number of audio channels (1=mono)
            buffer_duration: Rolling buffer duration in seconds
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.buffer_duration = buffer_duration
        self.buffer_samples = int(sample_rate * buffer_duration)
        
        self.audio: Optional[pyaudio.PyAudio] = None
        self.stream: Optional[pyaudio.Stream] = None
        self.is_running = False
        
        # Rolling buffer
        self.buffer = deque(maxlen=self.buffer_samples)
        self.buffer_lock = threading.Lock()
        
        self.callback: Optional[Callable] = None
    
    def start(self):
        """Start audio capture."""
        self.audio = pyaudio.PyAudio()
        
        try:
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            
            self.is_running = True
            self.stream.start_stream()
            
        except Exception as e:
            print(f"Failed to start audio capture: {e}")
            raise
    
    def stop(self):
        """Stop audio capture."""
        self.is_running = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.stream = None
        
        if self.audio:
            self.audio.terminate()
        self.audio = None
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Internal audio callback for streaming."""
        if status:
            print(f"Audio stream status: {status}")
        
        # Convert bytes to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        
        # Add to rolling buffer
        with self.buffer_lock:
            self.buffer.extend(audio_data)
        
        # Call callback if set
        if self.callback:
            try:
                self.callback(audio_data)
            except Exception as e:
                print(f"Callback error: {e}")
        
        return (None, pyaudio.paContinue)
    
    def get_buffer(self, duration: Optional[float] = None) -> np.ndarray:
        """
        Get audio buffer of specified duration.
        
        Args:
            duration: Duration in seconds (default: buffer_duration)
            
        Returns:
            Audio samples as numpy array
        """
        samples = int(self.sample_rate * (duration or self.buffer_duration))
        
        with self.buffer_lock:
            buffer_array = np.array(list(self.buffer))
        
        if len(buffer_array) >= samples:
            return buffer_array[-samples:]
        return buffer_array
    
    def set_callback(self, callback: Callable[[np.ndarray], None]):
        """Set audio chunk callback function."""
        self.callback = callback
    
    def is_active(self) -> bool:
        """Check if audio capture is active."""
        return self.is_running and self.stream is not None and self.stream.is_active()

