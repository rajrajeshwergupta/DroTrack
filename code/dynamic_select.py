import cv2
import numpy as np
import models.DroTrack as DroTrack
import utils.config_helper as config
import utils.bbox_helper as bbox_helper
import time

class DynamicLiveFollowMe:
    def __init__(self, camera_id=0):
        self.cap = None
        self.tracker = None
        self.tracking_active = False
        self.scale = config.scale
        self.camera_id = camera_id
        
        # Mouse callback state
        self.drawing = False
        self.ix, self.iy = -1, -1
        self.selection_bbox = None
        self.temp_bbox = None
        
        # Open camera
        self.open_camera()
        
    def open_camera(self):
        """Robust camera opening"""
        self.cap  = cv2.VideoCapture(self.camera_id)
        if self.cap.isOpened():
            ret, _ = self.cap.read()
            if ret:
                return True
        if self.cap:
            self.cap.release() 
        
        # for cam_id in [2]:
        #     print(f"Trying camera {cam_id}...")
        #     self.cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)
        #     if self.cap.isOpened():
        #         ret, _ = self.cap.read()
        #         if ret:
        #             print(f"✓ Camera {cam_id} opened successfully")
        #             return True
        #     if self.cap:
        #         self.cap.release()
        return False
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing bbox on live feed"""
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Start drawing
            self.drawing = True
            self.ix, self.iy = x, y
            self.temp_bbox = None
            
        elif event == cv2.EVENT_MOUSEMOVE:
            # Update temporary bbox while drawing
            if self.drawing:
                self.temp_bbox = (self.ix, self.iy, x - self.ix, y - self.iy)
                
        elif event == cv2.EVENT_LBUTTONUP:
            # Finish drawing
            self.drawing = False
            
            # Calculate final bbox
            x1, y1 = min(self.ix, x), min(self.iy, y)
            x2, y2 = max(self.ix, x), max(self.iy, y)
            w, h = x2 - x1, y2 - y1
            
            # Validate bbox size
            if w > 10 and h > 10:
                self.selection_bbox = [x1, y1, w, h]
                print(f"New target selected: [{x1}, {y1}, {w}, {h}]")
            else:
                print("Selection too small, ignored")
                self.temp_bbox = None
    
    def initialize_tracker(self, gray_frame, bbox):
        """Initialize or re-initialize tracker with new bbox"""
        try:
            self.tracker = DroTrack.DroTrack(gray_frame, bbox)
            self.tracking_active = True
            center = bbox_helper.get_bbox_center(bbox)
            print(f"✓ Tracker initialized - Center: {center}, Size: {bbox[2]}x{bbox[3]}")
            return True
        except Exception as e:
            print(f"✗ Failed to initialize tracker: {e}")
            return False
    
    def draw_bbox(self, frame, bbox, color, thickness=2, label=None):
        """Draw bounding box with optional label"""
        x, y, w, h = [int(v) for v in bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        
        if label:
            cv2.putText(frame, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def run_dynamic_tracking(self):
        """Main loop with dynamic target selection"""
        if not self.cap or not self.cap.isOpened():
            print("ERROR: Camera not available")
            return
        
        window_name = 'DroTrack - Draw bbox anytime!'
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        print("\n" + "="*60)
        print("DYNAMIC LIVE TRACKING MODE")
        print("="*60)
        print("Controls:")
        print("  • Click and drag to select/reselect target anytime")
        print("  • 'q' - Quit")
        print("  • 'p' - Pause/Resume tracking")
        print("  • 'c' - Clear current tracker")
        print("="*60 + "\n")
        
        paused = False
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Lost camera feed")
                break
            
            frame_count += 1
            
            # Prepare frames
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            s = self.scale
            
            if s != 1:
                gray_frame = cv2.resize(gray_frame, (0,0), fx=1/s, fy=1/s)
                display_frame = cv2.resize(frame, (0,0), fx=1/s, fy=1/s)
            else:
                display_frame = frame.copy()
            
            # Check if user has selected a new target
            if self.selection_bbox is not None:
                print(f"Initializing tracker with new selection...")
                self.initialize_tracker(gray_frame, self.selection_bbox)
                self.selection_bbox = None  # Clear selection
            
            # Track current target
            if self.tracking_active and not paused:
                try:
                    start_time = time.time()
                    bbox, center, track_time = self.tracker.track(gray_frame)
                    fps = 1.0 / (time.time() - start_time)
                    
                    # Draw tracking results
                    self.draw_bbox(display_frame, bbox, (0, 255, 0), 2, "Tracking")
                    
                    # Draw center
                    cx, cy = [int(v) for v in center]
                    cv2.circle(display_frame, (cx, cy), 5, (0, 255, 0), -1)
                    cv2.circle(display_frame, (cx, cy), 10, (0, 255, 0), 1)
                    
                    # Draw tracking info
                    info = [
                        f"FPS: {fps:.1f}",
                        f"Track Time: {track_time*1000:.1f}ms",
                        f"Frame: {frame_count}",
                        f"Target: ({cx}, {cy})",
                        f"Size: {int(bbox[2])}x{int(bbox[3])}"
                    ]
                    
                    # Info panel
                    for i, text in enumerate(info):
                        cv2.putText(display_frame, text, (10, 30 + i*25),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    # Status
                    cv2.putText(display_frame, "TRACKING ACTIVE", 
                               (10, display_frame.shape[0] - 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                except Exception as e:
                    print(f"Tracking lost: {e}")
                    self.tracking_active = False
            
            # Draw temporary selection rectangle while user is drawing
            if self.drawing and self.temp_bbox:
                x, y, w, h = self.temp_bbox
                if w > 0 and h > 0:
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), 
                                (255, 255, 0), 2)
                    cv2.putText(display_frame, "Drawing...", (x, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Status messages
            if not self.tracking_active:
                cv2.putText(display_frame, "NO TARGET - Draw bbox to start", 
                           (10, display_frame.shape[0] - 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if paused:
                cv2.putText(display_frame, "PAUSED", 
                           (display_frame.shape[1]//2 - 80, display_frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            
            # Instructions overlay
            instructions = [
                "Draw bbox: Click & drag",
                "'p': Pause  'c': Clear  'q': Quit"
            ]
            for i, text in enumerate(instructions):
                cv2.putText(display_frame, text, 
                           (10, display_frame.shape[0] - 50 + i*20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display frame
            cv2.imshow(window_name, display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('p'):
                paused = not paused
                print(f"Tracking {'paused' if paused else 'resumed'}")
            elif key == ord('c'):
                self.tracking_active = False
                self.tracker = None
                print("Tracker cleared - draw new bbox to start")
        
        self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Cleanup complete")

# Main execution
if __name__ == "__main__":
    config.save = 0  # Visualization mode
    config.scale = 1  
    
    print("Initializing Dynamic Live Tracker...")
    tracker = DynamicLiveFollowMe(camera_id=2)
    
    if tracker.cap and tracker.cap.isOpened():
        tracker.run_dynamic_tracking()
    else:
        print("Failed to open camera")
