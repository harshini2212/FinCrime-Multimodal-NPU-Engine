"""
Camera Capture Module for FinCrime Guardian

Handles USB/webcam video streaming and frame capture.
"""

import cv2
import numpy as np
from typing import Optional, Callable
import threading
import time


class CameraCapture:
    """Camera capture handler with streaming support."""
    
    def __init__(
        self,
        camera_id: int = 0,
        fps: int = 30,
        resolution: tuple = (1280, 720)
    ):
        """
        Initialize camera capture.
        
        Args:
            camera_id: Camera device ID (0 for default webcam)
            fps: Target frames per second
            resolution: Target resolution (width, height)
        """
        self.camera_id = camera_id
        self.fps = fps
        self.resolution = resolution
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.current_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()
        self.callback: Optional[Callable] = None
        
    def start(self):
        """Start camera capture."""
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        self.is_running = True
        
        # Start capture thread
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
    
    def stop(self):
        """Stop camera capture."""
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.cap = None
    
    def _capture_loop(self):
        """Internal capture loop running in separate thread."""
        frame_time = 1.0 / self.fps
        
        while self.is_running:
            start_time = time.time()
            
            ret, frame = self.cap.read()
            
            if ret:
                with self.frame_lock:
                    self.current_frame = frame.copy()
                
                # Call callback if set
                if self.callback:
                    try:
                        self.callback(frame)
                    except Exception as e:
                        print(f"Callback error: {e}")
            
            # Maintain FPS
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_time - elapsed)
            time.sleep(sleep_time)
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get current frame (thread-safe)."""
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
    
    def set_callback(self, callback: Callable[[np.ndarray], None]):
        """Set frame callback function."""
        self.callback = callback
    
    def is_opened(self) -> bool:
        """Check if camera is opened."""
        return self.cap is not None and self.cap.isOpened()

