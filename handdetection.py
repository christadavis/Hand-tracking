import cv2
import numpy as np
import time

class HandTracker:
    def __init__(self):
        self.virtual_object = None
        self.state = "SAFE"
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
    def setup_virtual_object(self, frame_height, frame_width):
        """Create a virtual object (circle) in the center of the frame"""
        center_x, center_y = frame_width // 2, frame_height // 2
        self.virtual_object = {
            'center': (center_x, center_y),
            'radius': 50,
            'inner_radius': 60,  # WARNING zone
            'outer_radius': 100   # SAFE zone boundary
        }
        
    def extract_hand_region(self, frame):
        """Extract hand region using skin color detection"""
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define skin color range in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create mask for skin color
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations to remove noise
        kernel = np.ones((5, 5), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.dilate(skin_mask, kernel, iterations=1)
        
        # Find contours in the mask
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find the largest contour (likely the hand)
        hand_contour = None
        hand_center = None
        
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 1000:  # Minimum area threshold
                hand_contour = largest_contour
                
                # Calculate center of the hand
                M = cv2.moments(hand_contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    hand_center = (cx, cy)
                    
                    # Find fingertip (highest point in contour)
                    if len(hand_contour) > 0:
                        topmost = tuple(hand_contour[hand_contour[:, :, 1].argmin()][0])
                        return hand_center, topmost, hand_contour, skin_mask
        
        return hand_center, None, hand_contour, skin_mask
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        if point1 is None or point2 is None:
            return float('inf')
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def update_state(self, hand_center, fingertip):
        """Update state based on distance from virtual object"""
        if hand_center is None or self.virtual_object is None:
            self.state = "SAFE"
            return
        
        obj_center = self.virtual_object['center']
        distance_to_center = self.calculate_distance(hand_center, obj_center)
        distance_to_edge = distance_to_center - self.virtual_object['radius']
        
        # Update state based on distances
        if distance_to_edge <= 0:
            self.state = "DANGER"
        elif distance_to_edge <= self.virtual_object['inner_radius']:
            self.state = "WARNING"
        else:
            self.state = "SAFE"
            
        return distance_to_edge
    
    def draw_virtual_object(self, frame):
        """Draw the virtual object and its boundaries"""
        if self.virtual_object is None:
            return
        
        center = self.virtual_object['center']
        radius = self.virtual_object['radius']
        inner_radius = self.virtual_object['inner_radius']
        
        # Draw outer boundary (SAFE/WARNING boundary)
        cv2.circle(frame, center, self.virtual_object['outer_radius'], (0, 255, 0), 2)
        
        # Draw warning zone
        cv2.circle(frame, center, radius + inner_radius, (0, 165, 255), 2)
        
        # Draw danger zone (virtual object)
        color = (0, 0, 255) if self.state == "DANGER" else (255, 0, 0)
        cv2.circle(frame, center, radius, color, -1)  # Filled circle
        cv2.circle(frame, center, radius, (255, 255, 255), 2)  # Outline
        
        # Add label
        cv2.putText(frame, "VIRTUAL OBJECT", 
                   (center[0] - 70, center[1] - radius - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    def draw_state_feedback(self, frame, hand_center, fingertip, distance):
        """Draw state feedback overlay"""
        height, width = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 50), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Draw state with color coding
        if self.state == "SAFE":
            color = (0, 255, 0)  # Green
            text = "SAFE"
        elif self.state == "WARNING":
            color = (0, 165, 255)  # Orange
            text = "WARNING"
        else:  # DANGER
            color = (0, 0, 255)  # Red
            text = "DANGER DANGER"
        
        # Draw state text
        cv2.putText(frame, f"STATE: {text}", 
                   (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", 
                   (width - 150, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw distance information
        if hand_center is not None:
            distance_text = f"Distance: {distance:.1f}" if distance != float('inf') else "No hand detected"
            cv2.putText(frame, distance_text, 
                       (width // 2 - 100, height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw hand center
            cv2.circle(frame, hand_center, 10, (0, 255, 255), -1)
            cv2.putText(frame, "Hand", 
                       (hand_center[0] + 15, hand_center[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Draw fingertip if detected
        if fingertip is not None:
            cv2.circle(frame, fingertip, 8, (255, 0, 0), -1)
            cv2.putText(frame, "Fingertip", 
                       (fingertip[0] + 15, fingertip[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # For DANGER state, add warning overlay
        if self.state == "DANGER":
            danger_overlay = frame.copy()
            cv2.rectangle(danger_overlay, (0, height//2 - 50), (width, height//2 + 50), (0, 0, 255), -1)
            frame = cv2.addWeighted(danger_overlay, 0.3, frame, 0.7, 0)
            
            # Blinking "DANGER DANGER" text
            if int(time.time() * 2) % 2 == 0:  # Blink effect
                text_size = cv2.getTextSize("DANGER DANGER", cv2.FONT_HERSHEY_SIMPLEX, 2, 5)[0]
                text_x = (width - text_size[0]) // 2
                text_y = height // 2 + text_size[1] // 2
                cv2.putText(frame, "DANGER DANGER", 
                           (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)
        
        return frame
    
    def calculate_fps(self):
        """Calculate frames per second"""
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        
        if elapsed_time > 1:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()
    
    def run(self):
        """Main loop for hand tracking"""
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Starting hand tracking system...")
        print("Press 'q' to quit")
        print("Make sure your hand is well-lit for better detection")
        
        # Skip first few frames to allow camera to adjust
        for _ in range(10):
            ret, frame = cap.read()
        
        # Get frame dimensions and setup virtual object
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            return
            
        height, width = frame.shape[:2]
        self.setup_virtual_object(height, width)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Extract hand region
            hand_center, fingertip, hand_contour, skin_mask = self.extract_hand_region(frame)
            
            # Update state based on distance
            distance = self.update_state(hand_center, fingertip)
            
            # Draw virtual object
            self.draw_virtual_object(frame)
            
            # Draw hand contour if detected
            if hand_contour is not None:
                cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
            
            # Draw state feedback
            frame = self.draw_state_feedback(frame, hand_center, fingertip, distance)
            
            # Calculate and display FPS
            self.calculate_fps()
            
            # Display the frame
            cv2.imshow('Hand Tracking - Arvyax Internship Assignment', frame)
            
            # Display skin mask for debugging (optional)
            debug_frame = cv2.resize(skin_mask, (320, 240))
            cv2.imshow('Skin Mask (Debug)', debug_frame)
            
            # Break loop on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        print(f"Average FPS: {self.fps:.1f}")

def main():
    """Main function to run the hand tracking system"""
    tracker = HandTracker()
    tracker.run()

if __name__ == "__main__":
    main()