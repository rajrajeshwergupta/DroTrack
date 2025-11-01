import cv2
import numpy as np
import models.DroTrack as DroTrack
import utils.config_helper as config
import utils.bbox_helper as bbox_helper
import time

class EnhancedLiveFollowMe:
    def __init__(self, camera_id=0):
        video_path = "/home/raj/Downloads/1.mp4"
        self.cap = cv2.VideoCapture(video_path)
        self.tracker = None
        self.tracking_active = False
        self.initial_bbox = None
        
    def select_target(self):
        """Enhanced target selection with validation"""
        ret, frame = self.cap.read()
        if not ret:
            return False
        
        # Convert and scale frame
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        s = config.scale
        if s != 1:
            gray_frame = cv2.resize(gray_frame, (0,0), fx=1/s, fy=1/s)
            display_frame = cv2.resize(frame, (0,0), fx=1/s, fy=1/s)
        else:
            display_frame = frame.copy()
        
        print("Draw bounding box around target")
        bbox_raw = cv2.selectROI("Select Target", display_frame, False, False)
        cv2.destroyWindow("Select Target")
        
        if bbox_raw[2] > 10 and bbox_raw[3] > 10:  # Minimum size validation
            bbox = [int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3])]
            self.initial_bbox = bbox.copy()
            
            # Initialize DroTrack
            self.tracker = DroTrack.DroTrack(gray_frame, bbox)
            self.tracking_active = True
            
            # Display initial target info
            center = bbox_helper.get_bbox_center(bbox)
            print(f"Target initialized:")
            print(f"  Bounding box: {bbox}")
            print(f"  Center: {center}")
            print(f"  Size: {bbox[2]}x{bbox[3]}")
            return True
        else:
            print("Target too small. Please select a larger area.")
            return False
    
    def run_tracking(self):
        """Enhanced tracking with comprehensive visualization"""
        if not self.tracking_active:
            print("Please select target first")
            return
            
        print("Tracking started!")
        print("Controls:")
        print("  'q' - Quit")
        print("  'r' - Reselect target")
        print("  's' - Save current frame")
        
        frame_count = 0
        total_time = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Prepare frame
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            s = config.scale
            if s != 1:
                gray_frame = cv2.resize(gray_frame, (0,0), fx=1/s, fy=1/s)
                display_frame = cv2.resize(frame, (0,0), fx=1/s, fy=1/s)
            else:
                display_frame = frame.copy()
            
            try:
                # Track using DroTrack
                start_time = time.time()
                bbox, center, track_time = self.tracker.track(gray_frame)
                end_time = time.time()
                
                total_time += (end_time - start_time)
                
                # Enhanced visualization
                self.draw_enhanced_tracking_info(display_frame, bbox, center, 
                                               frame_count, total_time, track_time)
                
            except Exception as e:
                print(f"Tracking error: {e}")
                self.draw_error_info(display_frame)
            
            cv2.imshow('DroTrack Enhanced Live Follow Me', display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.tracking_active = False
                if self.select_target():
                    frame_count = 0
                    total_time = 0
                    continue
                else:
                    break
            elif key == ord('s'):
                cv2.imwrite(f'tracking_frame_{frame_count}.jpg', display_frame)
                print(f"Frame saved as tracking_frame_{frame_count}.jpg")
        
        # Print final statistics
        if frame_count > 0:
            avg_fps = frame_count / total_time if total_time > 0 else 0
            print(f"\nTracking completed:")
            print(f"  Frames processed: {frame_count}")
            print(f"  Average FPS: {avg_fps:.1f}")
            print(f"  Total time: {total_time:.2f}s")
        
        self.cleanup()
    
    def draw_enhanced_tracking_info(self, frame, bbox, center, frame_count, total_time, track_time):
        """Enhanced visualization with comprehensive tracking info"""
        # Validate bbox bounds
        h, w = frame.shape[:2]
        x, y, bw, bh = [int(v) for v in bbox]
        x = max(0, min(x, w-1))
        y = max(0, min(y, h-1))
        bw = max(1, min(bw, w-x))
        bh = max(1, min(bh, h-y))
        
        # Draw main bounding box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        
        # Draw center point with crosshairs
        cx, cy = [int(v) for v in center]
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
        cv2.line(frame, (cx-10, cy), (cx+10, cy), (0, 255, 0), 1)
        cv2.line(frame, (cx, cy-10), (cx, cy+10), (0, 255, 0), 1)
        
        # Calculate statistics
        current_fps = 1/track_time if track_time > 0 else 0
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        # Draw comprehensive info panel
        info_panel = [
            f"Frame: {frame_count}",
            f"Current FPS: {current_fps:.1f}",
            f"Average FPS: {avg_fps:.1f}",
            f"Track Time: {track_time*1000:.1f}ms",
            f"Center: ({cx}, {cy})",
            f"Size: {bw}x{bh}",
        ]
        
        # Calculate size change from initial
        if self.initial_bbox:
            size_change = (bw * bh) / (self.initial_bbox[2] * self.initial_bbox[3])
            info_panel.append(f"Scale: {size_change:.2f}x")
        
        # Draw info panel with background
        panel_height = len(info_panel) * 25 + 10
        cv2.rectangle(frame, (10, 10), (300, panel_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, panel_height), (0, 255, 0), 1)
        
        for i, text in enumerate(info_panel):
            cv2.putText(frame, text, (15, 30 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        # Draw controls info
        controls = ["'q' - Quit", "'r' - Reselect", "'s' - Save"]
        for i, control in enumerate(controls):
            cv2.putText(frame, control, (10, h - 60 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_error_info(self, frame):
        """Draw error information when tracking fails"""
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 0, 255), 2)
        cv2.putText(frame, "TRACKING LOST", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, "Press 'r' to reselect", (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    
    def cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()

# Main execution
if __name__ == "__main__":
    config.save = 0  
    config.scale = 1 
    
    # Create and run tracker
    follow_me = EnhancedLiveFollowMe(camera_id=2)
    
    if follow_me.select_target():
        follow_me.run_tracking()
    else:
        print("Failed to select target. Exiting.")
        follow_me.cleanup()