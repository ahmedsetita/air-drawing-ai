#!/usr/bin/env python3
"""
Advanced Two-Hand Virtual Air Drawing Application
Professional air drawing with dual-hand gesture recognition.

Features:
- Two independent drawing cursors with Kalman filtering
- Robust gesture detection with temporal smoothing
- Artist tools: Freehand, Line, Rectangle, Ellipse, Fill
- Shape detection and correction
- Multiple brush types (Normal, Spray, Glow, Neon, Translucent)

Gesture Controls:
===============
RIGHT HAND (Drawing Hand):
- 1 Finger (Point): Move cursor / Draw position
- 2 Fingers (Peace): Next color
- 3 Fingers: Previous color / Color picker mode
- 4 Fingers: Undo
- 5 Fingers (Palm): Redo
- Fist: Rest position

LEFT HAND (Control Hand):
- 1 Finger (Point): Eraser mode
- 2 Fingers: Increase brush size
- 3 Fingers: Decrease brush size  
- 4 Fingers: Cycle brush type / tool
- 5 Fingers (Palm): Clear canvas
- FIST: DRAW TRIGGER (hold to draw with right hand)

Drawing: Left Hand FIST + Right Hand POINT = Active Drawing

Keyboard Shortcuts:
- U: Undo | R: Redo | B: Cycle brush | T: Cycle tool
- H: Shape detection | M: Mirror mode | G: Gesture guide
- S: Save | Q: Quit
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='google.protobuf')

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
from datetime import datetime
from PIL import Image
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class DrawingConfig:
    """Centralized configuration for all drawing parameters."""
    
    # Hand detection settings
    detection_confidence: float = 0.80  # High but reliable
    tracking_confidence: float = 0.80   # Balanced accuracy
    model_complexity: int = 1           # 1 = Full/Heavy model (most accurate)
    
    # Gesture recognition - IMPROVED
    gesture_stability_frames: int = 6  # More stable gestures
    gesture_cooldown_seconds: float = 0.30  # Prevent accidental triggers
    color_change_cooldown: float = 1.0   # Slower for color cycling
    mode_switch_cooldown: float = 1.5    # Slower switching (Lock/Draw/Click)
    size_change_cooldown: float = 0.15
    action_extra_cooldown: float = 0.25
    gesture_confirmation_frames: int = 3  # Frames to confirm critical actions
    draw_trigger_minimum_frames: int = 4  # Stable fist before drawing
    
    # Finger detection thresholds - TUNED
    finger_extension_ratio: float = 1.20  # Slightly higher for accuracy
    thumb_offset_threshold: float = 0.025
    fist_detection_threshold: float = 0.08  # Max finger extension for fist
    
    # Drawing parameters
    default_brush_thickness: int = 8
    min_brush_thickness: int = 2
    max_brush_thickness: int = 50
    eraser_thickness: int = 30
    brush_size_step: int = 3  # Slightly larger steps
    
    # Smoothing and tracking - IMPROVED
    position_history_size: int = 30  # More history for smoothing
    kalman_process_noise: float = 0.008  # Smoother tracking
    kalman_measurement_noise: float = 0.08
    hand_lost_timeout_seconds: float = 0.4
    velocity_smoothing: float = 0.3  # For adaptive tracking
    
    # Canvas settings
    max_stroke_history: int = 100  # More undo levels
    shape_detection_threshold: int = 30
    
    # UI settings
    status_display_duration: float = 2.5
    fps_history_size: int = 30
    show_gesture_guide: bool = False  # Toggle gesture overlay
    
    # Toolbar settings
    toolbar_width: int = 100  # Slightly wider for tools
    toolbar_button_size: int = 60
    toolbar_button_margin: int = 12
    toolbar_hover_frames: int = 12
    click_cooldown: float = 0.4
    
    # Pad margins for edge reach
    pad_margin_left: int = 60
    pad_margin_right: int = 60
    pad_margin_top: int = 60
    pad_margin_bottom: int = 60


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class InteractionMode(Enum):
    LOCKED = 0    # Safety On
    DRAWING = 1   # Only Drawing allowed
    CLICKING = 2  # Only Clicking allowed


class BrushType(Enum):
    """Available brush types for drawing."""
    NORMAL = "Normal"
    SPRAY = "Spray"
    GLOW = "Glow"
    NEON = "Neon"
    TRANSLUCENT = "Translucent"


class ToolType(Enum):
    """Available drawing tools."""
    FREEHAND = "Freehand"
    LINE = "Line"
    RECTANGLE = "Rectangle"
    ELLIPSE = "Ellipse"
    FILL = "Fill"
    ERASER = "Eraser"


class DrawingState(Enum):
    """Drawing state machine states."""
    IDLE = "Idle"           # Not drawing, pen up
    READY = "Ready"         # Draw trigger held, waiting for position
    DRAWING = "Drawing"     # Actively drawing
    TOOL_ACTIVE = "Tool"    # Using a shape tool


class HandRole(Enum):
    """Role assignment for each hand."""
    DRAWING = "Drawing"
    CONTROL = "Control"
    ERASING = "Erasing"


@dataclass
class DrawingStroke:
    """Represents a single drawing stroke."""
    points: List[Tuple[int, int]]
    color: Tuple[int, int, int]
    thickness: int
    brush_type: BrushType
    tool_type: ToolType = ToolType.FREEHAND
    is_eraser: bool = False
    hand_id: str = "unknown"


@dataclass
class ToolbarButton:
    """Represents a toolbar button."""
    name: str
    x: int
    y: int
    width: int
    height: int
    color: Tuple[int, int, int]
    action: str  # Action identifier
    icon_text: str  # Short text to display


# =============================================================================
# KALMAN FILTER
# =============================================================================

class KalmanFilter:
    """Kalman filter for smooth position tracking with timeout handling."""
    
    def __init__(self, process_noise: float = 0.01, measurement_noise: float = 0.1):
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], np.float32)
        self.kalman.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], np.float32)
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        self.initialized = False
        self.last_update_time = 0.0
    
    def update(self, x: int, y: int, timeout: float = 0.5) -> Tuple[int, int]:
        """Update filter with new measurement. Reinitializes if timed out."""
        current_time = time.time()
        measurement = np.array([[np.float32(x)], [np.float32(y)]])
        
        # Reinitialize if not initialized or if too much time has passed
        if not self.initialized or (current_time - self.last_update_time) > timeout:
            self.kalman.statePre = np.array([
                [np.float32(x)], 
                [np.float32(y)], 
                [0], 
                [0]
            ], np.float32)
            self.kalman.statePost = np.array([
                [np.float32(x)], 
                [np.float32(y)], 
                [0], 
                [0]
            ], np.float32)
            self.initialized = True
            self.last_update_time = current_time
            return x, y
        
        self.kalman.correct(measurement)
        prediction = self.kalman.predict()
        self.last_update_time = current_time
        
        return int(prediction[0][0]), int(prediction[1][0])
    
    def reset(self):
        """Reset the filter state."""
        self.initialized = False
        self.last_update_time = 0.0


# =============================================================================
# HAND STATE TRACKING
# =============================================================================

@dataclass
class HandState:
    """Track state for each hand with enhanced stability and drawing state."""
    hand_id: str
    color: Tuple[int, int, int]
    color_index: int
    position: Optional[Tuple[int, int]] = None
    prev_position: Optional[Tuple[int, int]] = None
    gesture: str = "UNKNOWN"
    prev_gesture: str = "UNKNOWN"
    stable_gesture: str = "UNKNOWN"
    gesture_confidence: int = 0
    gesture_frames: int = 0  # How many frames in current gesture
    is_pinching: bool = False
    is_drawing: bool = False
    is_fist: bool = False  # For draw trigger detection
    fist_frames: int = 0  # Consecutive frames of fist gesture
    drawing_state: DrawingState = DrawingState.IDLE
    role: HandRole = HandRole.DRAWING
    kalman_filter: KalmanFilter = field(default_factory=KalmanFilter)
    last_seen_time: float = 0.0
    fingers_up: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])


# =============================================================================
# GESTURE PROCESSOR
# =============================================================================

class GestureProcessor:
    """Handles gesture detection with temporal smoothing and stability."""
    
    def __init__(self, config: DrawingConfig):
        self.config = config
        self.gesture_history: Dict[str, deque] = {
            "Left": deque(maxlen=10),
            "Right": deque(maxlen=10)
        }
        self.stable_gestures: Dict[str, str] = {
            "Left": "UNKNOWN",
            "Right": "UNKNOWN"
        }
        self.gesture_counts: Dict[str, int] = {
            "Left": 0,
            "Right": 0
        }
        self.fist_frames: Dict[str, int] = {
            "Left": 0,
            "Right": 0
        }
    
    def get_finger_state(self, hand_landmarks, hand_label: str) -> List[int]:
        """Detect which fingers are up using robust distance-based logic."""
        fingers_up = []
        landmarks = hand_landmarks.landmark
        
        # Thumb detection using horizontal displacement
        thumb_tip = landmarks[4]
        thumb_mcp = landmarks[2]
        thumb_ip = landmarks[3]
        threshold = self.config.thumb_offset_threshold
        
        # More robust thumb detection using both x offset and curl
        if hand_label == "Right":
            thumb_extended = thumb_tip.x < thumb_mcp.x - threshold
        else:
            thumb_extended = thumb_tip.x > thumb_mcp.x + threshold
        
        # Also check thumb curl (tip should be further from palm than IP)
        wrist = landmarks[0]
        thumb_curl_check = (
            (thumb_tip.x - wrist.x)**2 + (thumb_tip.y - wrist.y)**2 >
            (thumb_ip.x - wrist.x)**2 + (thumb_ip.y - wrist.y)**2
        )
        
        fingers_up.append(1 if thumb_extended and thumb_curl_check else 0)
        
        # Other fingers using distance from wrist
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        finger_mcps = [5, 9, 13, 17]
        
        def distance_squared(p1, p2):
            return (p1.x - p2.x)**2 + (p1.y - p2.y)**2
        
        ratio = self.config.finger_extension_ratio
        
        for tip_id, pip_id, mcp_id in zip(finger_tips, finger_pips, finger_mcps):
            tip = landmarks[tip_id]
            pip = landmarks[pip_id]
            mcp = landmarks[mcp_id]
            
            # Finger is extended if tip is further from wrist than PIP
            # Also check tip is further from MCP than PIP (not curled)
            tip_to_wrist = distance_squared(tip, wrist)
            pip_to_wrist = distance_squared(pip, wrist)
            tip_to_mcp = distance_squared(tip, mcp)
            pip_to_mcp = distance_squared(pip, mcp)
            
            is_extended = (tip_to_wrist > pip_to_wrist * ratio and 
                          tip_to_mcp > pip_to_mcp * 0.9)
            
            fingers_up.append(1 if is_extended else 0)
        
        return fingers_up
    
    def detect_fist(self, hand_landmarks, fingers_up: List[int]) -> bool:
        """Detect fist gesture with more robust checking."""
        # All fingers must be down for a fist
        if sum(fingers_up) > 0:
            return False
        
        # Additional check: all finger tips should be close to palm center
        landmarks = hand_landmarks.landmark
        palm_center = landmarks[9]  # Middle finger MCP as palm center
        
        finger_tips = [4, 8, 12, 16, 20]
        max_distance = 0
        
        for tip_id in finger_tips:
            tip = landmarks[tip_id]
            dist = np.sqrt((tip.x - palm_center.x)**2 + (tip.y - palm_center.y)**2)
            max_distance = max(max_distance, dist)
        
        # Fist if all tips are close to palm
        return max_distance < self.config.fist_detection_threshold * 2
    
    def classify_gesture(self, fingers_up: List[int]) -> str:
        """Classify hand gesture based on finger pattern."""
        total_fingers = sum(fingers_up)
        
        # [Thumb, Index, Middle, Ring, Pinky]
        if total_fingers == 0:
            return "FIST"
        
        if total_fingers == 1:
            if fingers_up[1] == 1:  # Index only
                return "POINT"
            if fingers_up[0] == 1:  # Thumb only
                return "THUMB"
            if fingers_up[4] == 1:  # Pinky only
                return "PINKY"
            if fingers_up[2] == 1:  # Middle only (rare/accidentally)
                return "ONE_FINGER"
            return "ONE_FINGER"
        
        if total_fingers == 2:
            if fingers_up[1] == 1 and fingers_up[2] == 1:  # Index + Middle = Peace
                return "PEACE"
            if fingers_up[0] == 1 and fingers_up[1] == 1:  # Thumb + Index
                return "PINCH_OPEN"
            if fingers_up[0] == 1 and fingers_up[4] == 1:  # Thumb + Pinky = Shaka
                return "SHAKA"
            return "TWO_FINGERS"
        
        if total_fingers == 3:
            if fingers_up[1] == 1 and fingers_up[2] == 1 and fingers_up[3] == 1:
                return "THREE"  # Index + Middle + Ring
            return "THREE_FINGERS"
        
        if total_fingers == 4:
            if fingers_up[0] == 0:  # All but thumb
                return "FOUR"
            return "FOUR_FINGERS"
        
        if total_fingers == 5:
            return "PALM"  # Open hand
        
        return "UNKNOWN"
    
    def stabilize_gesture(self, gesture: str, hand_id: str) -> Tuple[str, int]:
        """Stabilize gesture recognition with hysteresis. Returns (gesture, consecutive_frames)."""
        self.gesture_history[hand_id].append(gesture)
        
        # Count occurrences of each gesture in history
        if len(self.gesture_history[hand_id]) < 3:
            return self.stable_gestures[hand_id], 0
        
        # Track fist frames separately for draw trigger
        if gesture == "FIST":
            self.fist_frames[hand_id] = min(self.fist_frames[hand_id] + 1, 30)
        else:
            self.fist_frames[hand_id] = max(0, self.fist_frames[hand_id] - 2)
        
        # Check if current gesture matches previous stable
        if gesture == self.stable_gestures[hand_id]:
            self.gesture_counts[hand_id] = min(
                self.gesture_counts[hand_id] + 1,
                self.config.gesture_stability_frames + 5
            )
            return gesture, self.gesture_counts[hand_id]
        
        # Count consecutive frames of new gesture
        consecutive = 0
        for g in reversed(list(self.gesture_history[hand_id])):
            if g == gesture:
                consecutive += 1
            else:
                break
        
        # Only switch if stable for enough frames
        if consecutive >= self.config.gesture_stability_frames:
            self.stable_gestures[hand_id] = gesture
            self.gesture_counts[hand_id] = consecutive
            return gesture, consecutive
        
        # Return previous stable gesture
        return self.stable_gestures[hand_id], self.gesture_counts[hand_id]
    
    def detect_pinch(self, hand_landmarks) -> bool:
        """Detect pinch gesture (Thumb and Index tips close)."""
        thumb_tip = hand_landmarks.landmark[4]
        index_tip = hand_landmarks.landmark[8]
        
        distance = np.sqrt(
            (thumb_tip.x - index_tip.x)**2 + 
            (thumb_tip.y - index_tip.y)**2
        )
        
        return distance < 0.045  # Slightly tighter pinch threshold

    def process(self, hand_landmarks, hand_label: str) -> Tuple[str, int, bool, List[int], bool]:
        """Process hand landmarks and return (gesture, confidence, is_pinching, fingers_up, is_fist)."""
        fingers_up = self.get_finger_state(hand_landmarks, hand_label)
        raw_gesture = self.classify_gesture(fingers_up)
        stable_gesture, confidence = self.stabilize_gesture(raw_gesture, hand_label)
        is_pinching = self.detect_pinch(hand_landmarks)
        is_fist = self.detect_fist(hand_landmarks, fingers_up)
        
        # Fist detection uses accumulated frames for stability
        fist_stable = self.fist_frames[hand_label] >= self.config.draw_trigger_minimum_frames
        
        return stable_gesture, confidence, is_pinching, fingers_up, fist_stable


# =============================================================================
# SHAPE DETECTOR
# =============================================================================

class ShapeDetector:
    """Detect and correct basic shapes from freehand drawing."""
    
    @staticmethod
    def detect_shape(points: List[Tuple[int, int]]) -> Optional[str]:
        """Detect if points form a recognizable shape."""
        if len(points) < 10:
            return None
        
        points_array = np.array(points, dtype=np.int32)
        
        perimeter = cv2.arcLength(points_array, True)
        area = cv2.contourArea(points_array)
        
        if area < 1000:
            return None
        
        epsilon = 0.04 * perimeter
        approx = cv2.approxPolyDP(points_array, epsilon, True)
        num_vertices = len(approx)
        
        if num_vertices > 8:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity > 0.7:
                return "circle"
        
        if num_vertices == 4:
            return "rectangle"
        
        if num_vertices == 3:
            return "triangle"
        
        return None
    
    @staticmethod
    def correct_circle(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Correct points to form a perfect circle."""
        points_array = np.array(points, dtype=np.int32)
        (x, y), radius = cv2.minEnclosingCircle(points_array)
        center = (int(x), int(y))
        radius = int(radius)
        
        circle_points = []
        for angle in range(0, 360, 5):
            rad = np.radians(angle)
            px = int(center[0] + radius * np.cos(rad))
            py = int(center[1] + radius * np.sin(rad))
            circle_points.append((px, py))
        
        return circle_points
    
    @staticmethod
    def correct_rectangle(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Correct points to form a perfect rectangle."""
        points_array = np.array(points, dtype=np.int32)
        rect = cv2.minAreaRect(points_array)
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        
        return [tuple(point) for point in box]


# =============================================================================
# UI RENDERER
# =============================================================================

class UIRenderer:
    """Handles all UI drawing operations."""
    
    def __init__(self, config: DrawingConfig):
        self.config = config
    
    def draw_display_ui(self, frame: np.ndarray, 
                        brush_type: BrushType,
                        brush_thickness: int,
                        status_message: str,
                        status_time: float,
                        colors: List[Tuple[Tuple[int, int, int], str]],
                        current_color_index: int,
                        drawing_state: DrawingState,
                        current_tool: ToolType,
                        hover_pos: Optional[Tuple[int, int]] = None,
                        interaction_mode: InteractionMode = InteractionMode.LOCKED) -> Optional[str]:
        """Draw UI on the main display frame. Returns action if toolbar button hovered."""
        h, w = frame.shape[:2]
        hovered_action = None
        
        # Top instruction bar
        top_height = 60
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, top_height), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Mode State Indicator (Top Right - Prominent)
        state_color = (0, 0, 150) # Default Red (LOCKED)
        state_text = "LOCKED MODE"
        
        if interaction_mode == InteractionMode.DRAWING:
            state_color = (0, 255, 0) # Green for Drawing
            state_text = "DRAW MODE"
        elif interaction_mode == InteractionMode.CLICKING:
            state_color = (255, 200, 0) # Cyan/Blue for Clicking
            state_text = "CLICK MODE"
            
        cv2.rectangle(frame, (w - 200, 10), (w - 10, 50), state_color, -1)
        cv2.putText(
            frame,
            state_text,
            (w - 190, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0) if interaction_mode != InteractionMode.LOCKED else (255, 255, 255),
            2
        )
            
        # Instructions - Updated for 3-Mode System
        cv2.putText(
            frame,
            "Cycle Modes: Left Hand FIST (Lock -> Draw -> Click)",
            (20, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        sub_text = "LOCKED: Safety | DRAW: 1-Finger (Right) | CLICK: 2-Fingers (Right)"
        if interaction_mode == InteractionMode.DRAWING:
            sub_text = "DRAW MODE: Use Right Index Finger to Draw"
        elif interaction_mode == InteractionMode.CLICKING:
            sub_text = "CLICK MODE: Use Right Peace Sign to Click Buttons or 3-Fingers for Color"
            
        cv2.putText(
            frame,
            sub_text,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )
        
        # Draw left sidebar toolbar
        toolbar_width = self.config.toolbar_width
        btn_size = self.config.toolbar_button_size
        btn_margin = self.config.toolbar_button_margin
        
        # Toolbar background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, top_height), (toolbar_width, h - 40), (50, 50, 50), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Toolbar title
        cv2.putText(
            frame,
            "TOOLS",
            (15, top_height + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

        # --- PRIMARY TOOLS (Pencil, Eraser, Bucket) ---
        start_y = top_height + 40
        primary_tools = [
            ("PENCIL", "tool_pencil", ToolType.FREEHAND),
            ("ERASE", "tool_eraser", ToolType.ERASER),
            ("FILL", "tool_fill", ToolType.FILL),
        ]
        
        for i, (label, action, t_type) in enumerate(primary_tools):
            y = start_y + i * (btn_size + 10)
            x = (toolbar_width - btn_size) // 2
            
            # Check active state
            is_active = False
            if t_type == ToolType.ERASER and current_tool == ToolType.ERASER:
                is_active = True # Eraser is a tool state essentially, but handled specially
            elif t_type == ToolType.FILL and current_tool == ToolType.FILL:
                is_active = True
            elif t_type == ToolType.FREEHAND and current_tool == ToolType.FREEHAND:
                is_active = True
            
            # Button BG
            bg_color = (80, 80, 80)
            if is_active:
                bg_color = (0, 150, 0) # Green for active
            
            cv2.rectangle(frame, (x, y), (x + btn_size, y + btn_size), bg_color, -1)
            
            if is_active:
                cv2.rectangle(frame, (x, y), (x + btn_size, y + btn_size), (0, 255, 0), 2)
            
            # Icon/Text
            # Using simple text icons for now as requested buttons with icons "on it"
            # In a real CV app, we'd load images, but text is safer for this environment
            text_y = y + btn_size // 2 + 5
            font_scale = 0.4
            cv2.putText(frame, label, (x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

            # Check Hover
            if hover_pos:
                hx, hy = hover_pos
                if x <= hx <= x + btn_size and y <= hy <= y + btn_size:
                    cv2.rectangle(frame, (x-2, y-2), (x + btn_size + 2, y + btn_size + 2), (0, 255, 255), 2)
                    hovered_action = action

        # Update start_y for next section
        start_y = start_y + len(primary_tools) * (btn_size + 10) + 10

        # --- COLOR PALETTE ---
        cv2.putText(frame, "COLOR", (15, start_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        color_btn_size = 30
        colors_per_row = 2
        
        for i, (color, name) in enumerate(colors):
            # Limit colors displayed or use scrolling if too many
            if i > 5: break # simple limit for layout
            
            row = i // colors_per_row
            col = i % colors_per_row
            x = btn_margin + col * (color_btn_size + 5)
            y = start_y + row * (color_btn_size + 5)
            
            # Draw color button
            cv2.rectangle(frame, (x, y), (x + color_btn_size, y + color_btn_size), color, -1)
            
            # Highlight if selected
            if i == current_color_index:
                cv2.rectangle(frame, (x-2, y-2), (x + color_btn_size + 2, y + color_btn_size + 2), (255, 255, 255), 2)
            
            # Check hover
            if hover_pos:
                hx, hy = hover_pos
                if x <= hx <= x + color_btn_size and y <= hy <= y + color_btn_size:
                    cv2.rectangle(frame, (x-3, y-3), (x + color_btn_size + 3, y + color_btn_size + 3), (0, 255, 255), 2)
                    hovered_action = f"color_{i}"
        
        # --- BRUSH TYPE ---
        brush_start_y = start_y + 3 * (color_btn_size + 5) + 15
        
        # Condensed Brush Toggle (since we have limited space)
        x = btn_margin
        y = brush_start_y
        cv2.rectangle(frame, (x, y), (x + toolbar_width - 20, y + 25), (60, 60, 60), -1)
        cv2.putText(frame, f"Brush: {brush_type.value[:5]}", (x + 5, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
         
        if hover_pos:
            hx, hy = hover_pos
            if x <= hx <= x + toolbar_width - 20 and y <= hy <= y + 25:
                cv2.rectangle(frame, (x-2, y-2), (x + toolbar_width - 18, y + 27), (0, 255, 255), 2)
                hovered_action = "cycle_brush"

        # --- SIZE ---
        size_y = brush_start_y + 35
        cv2.putText(frame, f"SIZE: {brush_thickness}", (btn_margin, size_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        
        plus_x = btn_margin
        plus_y = size_y + 10
        cv2.rectangle(frame, (plus_x, plus_y), (plus_x + 30, plus_y + 25), (70, 70, 70), -1)
        cv2.putText(frame, "+", (plus_x + 10, plus_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        minus_x = plus_x + 35
        cv2.rectangle(frame, (minus_x, plus_y), (minus_x + 30, plus_y + 25), (70, 70, 70), -1)
        cv2.putText(frame, "-", (minus_x + 12, plus_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        if hover_pos:
            hx, hy = hover_pos
            if plus_x <= hx <= plus_x + 30 and plus_y <= hy <= plus_y + 25:
                cv2.rectangle(frame, (plus_x-2, plus_y-2), (plus_x + 32, plus_y + 27), (0, 255, 255), 2)
                hovered_action = "size_up"
            if minus_x <= hx <= minus_x + 30 and plus_y <= hy <= plus_y + 25:
                cv2.rectangle(frame, (minus_x-2, plus_y-2), (minus_x + 32, plus_y + 27), (0, 255, 255), 2)
                hovered_action = "size_down"
        
        # --- ACTIONS (Clear) ---
        action_y = size_y + 50
        actions = [("CLEAR", "clear")]
        
        for i, (label, action) in enumerate(actions):
            y = action_y + i * 30
            x = btn_margin
            cv2.rectangle(frame, (x, y), (x + toolbar_width - 20, y + 25), (60, 60, 60), -1)
            cv2.putText(frame, label, (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            if hover_pos:
                hx, hy = hover_pos
                if x <= hx <= x + toolbar_width - 20 and y <= hy <= y + 25:
                    cv2.rectangle(frame, (x-2, y-2), (x + toolbar_width - 18, y + 27), (0, 255, 255), 2)
                    hovered_action = action
        
        # Bottom status bar
        status_height = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - status_height), (w, h), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Status text
        tool_name = current_tool.value
        
        status_text = f"Tool: {tool_name} | Brush: {brush_type.value} | Size: {brush_thickness}"
        if status_message and (time.time() - status_time) < self.config.status_display_duration:
            status_text += f" | {status_message}"
        
        cv2.putText(
            frame,
            status_text,
            (toolbar_width + 10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )
        
        return hovered_action
    
    def draw_visualization_ui(self, frame: np.ndarray,
                              hand_states: Dict[str, HandState],
                              colors: List[Tuple[Tuple[int, int, int], str]],
                              fps: float,
                              hands_detected: int):
        """Draw UI on the visualization frame."""
        h, w = frame.shape[:2]
        
        palette_y = 10
        palette_x = 10
        palette_size = 20
        
        # Top bar overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        
        # Left hand color indicator
        left_color = hand_states["Left"].color
        cv2.rectangle(
            frame,
            (palette_x, palette_y),
            (palette_x + 30, palette_y + palette_size),
            left_color,
            -1
        )
        cv2.putText(
            frame,
            "L",
            (palette_x + 8, palette_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1
        )
        
        # Right hand color indicator
        right_x = palette_x + 35
        right_color = hand_states["Right"].color
        cv2.rectangle(
            frame,
            (right_x, palette_y),
            (right_x + 30, palette_y + palette_size),
            right_color,
            -1
        )
        cv2.putText(
            frame,
            "R",
            (right_x + 8, palette_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1
        )
        
        # Color palette
        for i, (color, name) in enumerate(colors):
            x_pos = palette_x + 75 + i * (palette_size + 2)
            cv2.rectangle(
                frame,
                (x_pos, palette_y),
                (x_pos + palette_size, palette_y + palette_size),
                color,
                -1
            )
            # Highlight selected color
            if i == hand_states["Right"].color_index:
                cv2.rectangle(
                    frame,
                    (x_pos, palette_y),
                    (x_pos + palette_size, palette_y + palette_size),
                    (255, 255, 255),
                    2
                )
        
        # FPS and hand count
        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | Hands: {hands_detected}/2",
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )


# =============================================================================
# CANVAS MANAGER
# =============================================================================

class CanvasManager:
    """Manages canvas operations and stroke rendering."""
    
    def __init__(self, config: DrawingConfig):
        self.config = config
        self.canvas: Optional[np.ndarray] = None
        self.stroke_history: List[DrawingStroke] = []
        self.redo_stack: List[DrawingStroke] = []
        self.current_strokes: Dict[str, Optional[DrawingStroke]] = {
            "Left": None,
            "Right": None
        }
    
    def initialize(self, shape: Tuple[int, int, int]):
        """Initialize canvas with given shape."""
        self.canvas = np.ones(shape, dtype=np.uint8) * 255
    
    def _draw_primitive_shape(self, canvas: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], 
                              shape_type: str, brush_type: BrushType, 
                              color: Tuple[int, int, int], thickness: int):
        """Draw a primitive shape (rect/ellipse) with brush effects."""
        overlay = canvas.copy()
        draw_func = None
        
        # Define the geometric primitive wrapper
        def draw_geom(target, col, thick):
            if shape_type == "RECTANGLE":
                cv2.rectangle(target, p1, p2, col, thick, cv2.LINE_AA)
            elif shape_type == "ELLIPSE":
                center = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                axes = (abs(p2[0] - p1[0]) // 2, abs(p2[1] - p1[1]) // 2)
                cv2.ellipse(target, center, axes, 0, 0, 360, col, thick, cv2.LINE_AA)
            elif shape_type == "LINE":
                cv2.line(target, p1, p2, col, thick, cv2.LINE_AA)

        # Apply Brush Effect

        # Apply Brush Effect
        if brush_type == BrushType.NEON:
            # Glow
            draw_geom(canvas, tuple(c // 2 for c in color), thickness * 2)
            # Core
            draw_geom(canvas, color, thickness)
            # Highlight
            draw_geom(canvas, (255, 255, 255), max(1, thickness // 3))
            
        elif brush_type == BrushType.GLOW:
            for layer in range(3, 0, -1):
                draw_geom(overlay, color, int(thickness * layer * 1.5))
            cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, canvas)
            
        elif brush_type == BrushType.TRANSLUCENT:
            draw_geom(overlay, color, thickness)
            cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, canvas)
            
        else: # Normal / Spray (Spray handled as normal for shapes for now)
            draw_geom(canvas, color, thickness)

    def draw_stroke(self, stroke: DrawingStroke):
        """Draw a complete stroke on the canvas."""
        if self.canvas is None or len(stroke.points) < 2:
            return
        
        h, w = self.canvas.shape[:2]
        
        # Handle Shape Tools
        # Handle Shape Tools
        if stroke.tool_type == ToolType.RECTANGLE:
            self._draw_primitive_shape(self.canvas, stroke.points[0], stroke.points[-1], 
                                     "RECTANGLE", stroke.brush_type, stroke.color, stroke.thickness)
            return
            
        elif stroke.tool_type == ToolType.ELLIPSE:
            self._draw_primitive_shape(self.canvas, stroke.points[0], stroke.points[-1], 
                                     "ELLIPSE", stroke.brush_type, stroke.color, stroke.thickness)
            return

        elif stroke.tool_type == ToolType.LINE:
            self._draw_primitive_shape(self.canvas, stroke.points[0], stroke.points[-1], 
                                     "LINE", stroke.brush_type, stroke.color, stroke.thickness)
            return
            
        elif stroke.tool_type == ToolType.FILL:
            # Create mask (height+2, width+2) as required by floodFill
            mask = np.zeros((h + 2, w + 2), np.uint8)
            # Flood fill starting from the last point
            seed_point = stroke.points[-1]
            if 0 <= seed_point[0] < w and 0 <= seed_point[1] < h:
                try:
                    cv2.floodFill(self.canvas, mask, seed_point, stroke.color)
                except cv2.error:
                     # Fallback if specific pixel fails
                     pass
            return

        # Handle Freehand Tools
        if stroke.is_eraser:
            for i in range(len(stroke.points) - 1):
                cv2.line(
                    self.canvas,
                    stroke.points[i],
                    stroke.points[i + 1],
                    (255, 255, 255),
                    stroke.thickness,
                    cv2.LINE_AA
                )
        elif stroke.brush_type == BrushType.NORMAL:
            for i in range(len(stroke.points) - 1):
                cv2.line(
                    self.canvas,
                    stroke.points[i],
                    stroke.points[i + 1],
                    stroke.color,
                    stroke.thickness,
                    cv2.LINE_AA
                )
        elif stroke.brush_type == BrushType.SPRAY:
            for point in stroke.points:
                for _ in range(12):
                    offset_x = np.random.randint(-stroke.thickness, stroke.thickness)
                    offset_y = np.random.randint(-stroke.thickness, stroke.thickness)
                    spray_point = (point[0] + offset_x, point[1] + offset_y)
                    if 0 <= spray_point[0] < w and 0 <= spray_point[1] < h:
                        cv2.circle(self.canvas, spray_point, 1, stroke.color, -1)
        elif stroke.brush_type == BrushType.GLOW:
            overlay = self.canvas.copy()
            for i in range(len(stroke.points) - 1):
                for layer in range(3, 0, -1):
                    thickness = int(stroke.thickness * layer * 1.5)
                    cv2.line(
                        overlay,
                        stroke.points[i],
                        stroke.points[i + 1],
                        stroke.color,
                        thickness,
                        cv2.LINE_AA
                    )
            cv2.addWeighted(overlay, 0.4, self.canvas, 0.6, 0, self.canvas)
        elif stroke.brush_type == BrushType.NEON:
            for i in range(len(stroke.points) - 1):
                # Outer glow
                cv2.line(
                    self.canvas,
                    stroke.points[i],
                    stroke.points[i + 1],
                    tuple(c // 2 for c in stroke.color),
                    stroke.thickness * 2,
                    cv2.LINE_AA
                )
                # Main core
                cv2.line(
                    self.canvas,
                    stroke.points[i],
                    stroke.points[i + 1],
                    stroke.color,
                    stroke.thickness,
                    cv2.LINE_AA
                )
                # White highlight
                cv2.line(
                    self.canvas,
                    stroke.points[i],
                    stroke.points[i + 1],
                    (255, 255, 255),
                    max(1, stroke.thickness // 3),
                    cv2.LINE_AA
                )
        elif stroke.brush_type == BrushType.TRANSLUCENT:
            overlay = self.canvas.copy()
            for i in range(len(stroke.points) - 1):
                cv2.line(
                    overlay,
                    stroke.points[i],
                    stroke.points[i + 1],
                    stroke.color,
                    stroke.thickness,
                    cv2.LINE_AA
                )
            cv2.addWeighted(overlay, 0.4, self.canvas, 0.6, 0, self.canvas)
    
    def redraw_all(self):
        """Redraw entire canvas from stroke history."""
        if self.canvas is None:
            return
        
        self.canvas.fill(255)
        for stroke in self.stroke_history:
            self.draw_stroke(stroke)
    
    def finalize_stroke(self, hand_id: str, shape_detection_enabled: bool,
                        set_status_callback) -> bool:
        """Finalize current stroke for a hand. Returns True if stroke was saved."""
        stroke = self.current_strokes[hand_id]
        
        if stroke is None or len(stroke.points) < 2:
            self.current_strokes[hand_id] = None
            return False
        
        # Shape detection
        if (shape_detection_enabled and 
            not stroke.is_eraser and
            len(stroke.points) >= self.config.shape_detection_threshold):
            
            shape = ShapeDetector.detect_shape(stroke.points)
            
            if shape == "circle":
                stroke.points = ShapeDetector.correct_circle(stroke.points)
                set_status_callback(f"{hand_id}: Circle detected")
            elif shape == "rectangle":
                stroke.points = ShapeDetector.correct_rectangle(stroke.points)
                set_status_callback(f"{hand_id}: Rectangle detected")
        
        self.stroke_history.append(stroke)
        
        if len(self.stroke_history) > self.config.max_stroke_history:
            self.stroke_history.pop(0)
        
        self.redo_stack.clear()
        self.redraw_all()
        self.current_strokes[hand_id] = None
        
        return True
    
    def undo(self) -> bool:
        """Undo last stroke. Returns True if successful."""
        if self.stroke_history:
            stroke = self.stroke_history.pop()
            self.redo_stack.append(stroke)
            self.redraw_all()
            return True
        return False
    
    def redo(self) -> bool:
        """Redo last undone stroke. Returns True if successful."""
        if self.redo_stack:
            stroke = self.redo_stack.pop()
            self.stroke_history.append(stroke)
            self.redraw_all()
            return True
        return False
    
    def clear(self):
        """Clear the canvas and history."""
        if self.canvas is not None:
            self.canvas.fill(255)
            self.stroke_history.clear()
            self.redo_stack.clear()
            for hand_id in self.current_strokes:
                self.current_strokes[hand_id] = None


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class TwoHandVirtualAirDrawing:
    """Main application for two-hand virtual air drawing."""
    
    def __init__(self, config: Optional[DrawingConfig] = None):
        self.config = config or DrawingConfig()
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=self.config.detection_confidence,
            min_tracking_confidence=self.config.tracking_confidence,
            model_complexity=self.config.model_complexity
        )
        
        # Initialize components
        self.gesture_processor = GestureProcessor(self.config)
        self.canvas_manager = CanvasManager(self.config)
        self.ui_renderer = UIRenderer(self.config)
        
        # Brush settings
        self.current_brush = BrushType.NORMAL
        self.current_tool = ToolType.FREEHAND
        self.brush_thickness = self.config.default_brush_thickness
        self.eraser_color = (255, 255, 255)
        
        # Color palette
        self.colors = [
            ((0, 255, 0), "Green"),
            ((255, 0, 0), "Blue"),
            ((0, 0, 255), "Red"),
            ((255, 255, 0), "Cyan"),
            ((255, 0, 255), "Magenta"),
            ((0, 255, 255), "Yellow"),
            ((255, 255, 255), "White"),
            ((0, 0, 0), "Black"),
            ((128, 128, 128), "Gray"),
            ((0, 128, 255), "Orange"),
            ((203, 192, 255), "Pink"),
        ]
        
        # Hand states
        self.hand_states: Dict[str, HandState] = {}
        self._initialize_hand_states()
        
        # Hand position tracking for swipe detection
        self.hand_positions: Dict[str, deque] = {
            "Left": deque(maxlen=self.config.position_history_size),
            "Right": deque(maxlen=self.config.position_history_size)
        }
        
        # Feature toggles
        self.mirror_mode = False
        self.line_connection_mode = True
        self.shape_detection_enabled = False
        
        # Interaction State (New 3-Mode Logic)
        self.interaction_mode = InteractionMode.LOCKED
        self.last_mode_switch_time = 0.0
        
        # Timing
        self.last_gesture_time = time.time()
        self.fps_history = deque(maxlen=self.config.fps_history_size)
        self.last_frame_time = time.time()
        
        # Status
        self.status_message = "LOCKED MODE - Fist to Unlock"
        self.status_time = time.time()
        
        # Toolbar interaction
        self.hover_action: Optional[str] = None
        self.hover_frames: int = 0
        self.last_toolbar_action_time: float = 0.0
    
    def _initialize_hand_states(self):
        """Initialize state tracking for both hands."""
        self.hand_states["Left"] = HandState(
            hand_id="Left",
            color=self.colors[0][0],
            color_index=0,
            kalman_filter=KalmanFilter(
                self.config.kalman_process_noise,
                self.config.kalman_measurement_noise
            )
        )
        self.hand_states["Right"] = HandState(
            hand_id="Right",
            color=self.colors[1][0],
            color_index=1,
            kalman_filter=KalmanFilter(
                self.config.kalman_process_noise,
                self.config.kalman_measurement_noise
            )
        )
    
    def set_status(self, message: str):
        """Set status message to display."""
        self.status_message = message
        self.status_time = time.time()
    
    def change_color(self, hand_id: str, direction: int):
        """Change drawing color for a hand. direction: 1 for next, -1 for previous."""
        state = self.hand_states[hand_id]
        state.color_index = (state.color_index + direction) % len(self.colors)
        state.color = self.colors[state.color_index][0]
        color_name = self.colors[state.color_index][1]
        self.set_status(f"{hand_id} hand: {color_name}")
    
    def cycle_brush_type(self):
        """Cycle through available brush types."""
        brushes = list(BrushType)
        current_idx = brushes.index(self.current_brush)
        self.current_brush = brushes[(current_idx + 1) % len(brushes)]
        self.set_status(f"Brush: {self.current_brush.value}")

    def cycle_tool(self):
        """Cycle through available drawing tools."""
        tools = list(ToolType)
        # Skip ERASER as it's a separate mode
        tools = [t for t in tools if t != ToolType.ERASER]
        try:
            current_idx = tools.index(self.current_tool)
        except ValueError:
            current_idx = 0
            
        self.current_tool = tools[(current_idx + 1) % len(tools)]
        self.set_status(f"Tool: {self.current_tool.value}")
    
    def calculate_fps(self) -> float:
        """Calculate current FPS."""
        current_time = time.time()
        delta = current_time - self.last_frame_time
        
        if delta > 0:
            self.fps_history.append(1.0 / delta)
        
        self.last_frame_time = current_time
        
        if self.fps_history:
            return sum(self.fps_history) / len(self.fps_history)
        return 0.0
    
    def draw_connection_line(self, frame: np.ndarray):
        """Draw visual connection between hands when both are drawing."""
        if not self.line_connection_mode:
            return
        
        left_state = self.hand_states["Left"]
        right_state = self.hand_states["Right"]
        
        if (left_state.position and right_state.position and
            left_state.gesture == "POINT" and right_state.gesture == "POINT"):
            
            pt1 = left_state.position
            pt2 = right_state.position
            
            # Calculate distance
            distance = np.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
            
            # Draw dashed line
            num_dashes = max(1, int(distance / 20))
            for i in range(num_dashes):
                t1 = i / num_dashes
                t2 = (i + 0.5) / num_dashes
                x1 = int(pt1[0] + (pt2[0] - pt1[0]) * t1)
                y1 = int(pt1[1] + (pt2[1] - pt1[1]) * t1)
                x2 = int(pt1[0] + (pt2[0] - pt1[0]) * t2)
                y2 = int(pt1[1] + (pt2[1] - pt1[1]) * t2)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            
            # Show distance label
            mid_x = (pt1[0] + pt2[0]) // 2
            mid_y = (pt1[1] + pt2[1]) // 2
            cv2.putText(
                frame,
                f"{int(distance)}px",
                (mid_x, mid_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2
            )
    
    def get_bezier_point(self, p0, p1, p2, t) -> Tuple[int, int]:
        """Calculate quadratic bezier curve point."""
        return (
            int((1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]),
            int((1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1])
        )
    
    def draw_live_stroke(self, hand_id: str, point: Tuple[int, int]):
        """Draw current stroke live on canvas with brush effects."""
        stroke = self.canvas_manager.current_strokes[hand_id]
        if stroke is None or len(stroke.points) < 2:
            return
        
        canvas = self.canvas_manager.canvas
        if canvas is None:
            return
        
        h, w = canvas.shape[:2]
        thickness = stroke.thickness
        color = stroke.color
        
        if stroke.is_eraser:
            # Simple eraser drawing
            if len(stroke.points) >= 2:
                cv2.line(
                    canvas,
                    stroke.points[-2],
                    stroke.points[-1],
                    (255, 255, 255),
                    self.config.eraser_thickness,
                    cv2.LINE_AA
                )
        elif len(stroke.points) > 2:
            # Bezier smoothing for drawing
            p2 = stroke.points[-1]
            p1 = stroke.points[-2]
            p0 = stroke.points[-3]
            
            if self.current_brush in [BrushType.TRANSLUCENT, BrushType.GLOW]:
                # ROI-based blending for performance
                pad = thickness * 3
                x_min = max(0, min(p0[0], p1[0], p2[0]) - pad)
                y_min = max(0, min(p0[1], p1[1], p2[1]) - pad)
                x_max = min(w, max(p0[0], p1[0], p2[0]) + pad)
                y_max = min(h, max(p0[1], p1[1], p2[1]) + pad)
                
                if x_max > x_min and y_max > y_min:
                    roi = canvas[y_min:y_max, x_min:x_max]
                    overlay = roi.copy()
                    
                    for t in np.linspace(0, 1, 5):
                        bz = self.get_bezier_point(p0, p1, p2, t)
                        bz_prev = self.get_bezier_point(p0, p1, p2, max(0, t - 0.2))
                        
                        # Localize points
                        loc1 = (bz_prev[0] - x_min, bz_prev[1] - y_min)
                        loc2 = (bz[0] - x_min, bz[1] - y_min)
                        
                        if self.current_brush == BrushType.GLOW:
                            for layer in range(3, 0, -1):
                                cv2.line(
                                    overlay,
                                    loc1,
                                    loc2,
                                    color,
                                    int(thickness * layer * 1.5),
                                    cv2.LINE_AA
                                )
                        else:
                            cv2.line(overlay, loc1, loc2, color, thickness, cv2.LINE_AA)
                    
                    cv2.addWeighted(overlay, 0.4, roi, 0.6, 0, roi)
            else:
                # Standard drawing
                for t in np.linspace(0, 1, 5):
                    bz = self.get_bezier_point(p0, p1, p2, t)
                    bz_prev = self.get_bezier_point(p0, p1, p2, max(0, t - 0.2))
                    cv2.line(canvas, bz_prev, bz, color, thickness, cv2.LINE_AA)
        
        elif len(stroke.points) == 2:
            # Simple line for first segment
            if self.current_brush == BrushType.TRANSLUCENT:
                overlay = canvas.copy()
                cv2.line(overlay, stroke.points[0], stroke.points[1], color, thickness, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, canvas)
            else:
                cv2.line(canvas, stroke.points[0], stroke.points[1], color, thickness, cv2.LINE_AA)
    
    def process_right_hand(self, hand_state: HandState, gesture: str, 
                           smooth_pos: Tuple[int, int], current_time: float):
        """
        Process right hand gestures (Drawing hand).
        
        Logic based on InteractionMode:
        - LOCKED: No actions.
        - DRAWING: Only DRAW (1-Finger). No Click.
        - CLICKING: Only CLICK (2-Fingers) & Color Change (3-Fingers). No Draw.
        """
        canvas_manager = self.canvas_manager
        current_mode = self.interaction_mode
        
        # --- LOCKED MODE ---
        if current_mode == InteractionMode.LOCKED:
            hand_state.is_drawing = False
            hand_state.drawing_state = DrawingState.IDLE
            if canvas_manager.current_strokes["Right"] is not None:
                canvas_manager.finalize_stroke("Right", self.shape_detection_enabled, self.set_status)
            return

        # Check if inside toolbar area
        in_toolbar = smooth_pos[0] < self.config.toolbar_width
        
        if in_toolbar:
             # Toolbar Area Logic
             hand_state.is_drawing = False
             hand_state.drawing_state = DrawingState.IDLE
             if canvas_manager.current_strokes["Right"] is not None:
                canvas_manager.finalize_stroke("Right", self.shape_detection_enabled, self.set_status)
                
             # Click allowed ONLY in CLICKING mode
             if current_mode == InteractionMode.CLICKING and gesture in ["PEACE", "TWO_FINGERS"]:
                  hand_state.is_pinching = True
             else:
                  hand_state.is_pinching = False
             return

        # --- DRAWING MODE LOGIC ---
        if current_mode == InteractionMode.DRAWING:
            
            # Color Change (3 Fingers) - Now allowed in Drawing Mode
            if gesture in ["THREE", "THREE_FINGERS"]:
                hand_state.is_drawing = False
                if canvas_manager.current_strokes["Right"] is not None:
                     canvas_manager.finalize_stroke("Right", self.shape_detection_enabled, self.set_status)
                     
                if (current_time - self.last_gesture_time) > self.config.color_change_cooldown:
                    self.change_color("Right", 1)
                    self.last_gesture_time = current_time
                return

            valid_drawing_gesture = gesture in ["POINT", "ONE_FINGER"]
            if valid_drawing_gesture:
                # Start or continue drawing
                if hand_state.drawing_state == DrawingState.IDLE:
                    hand_state.drawing_state = DrawingState.READY
                    self.set_status("Drawing (1 Finger)")
                
                hand_state.drawing_state = DrawingState.DRAWING
                hand_state.is_drawing = True
                
                if canvas_manager.current_strokes["Right"] is None:
                    canvas_manager.current_strokes["Right"] = DrawingStroke(
                        points=[],
                        color=hand_state.color,
                        thickness=self.brush_thickness,
                        brush_type=self.current_brush,
                        tool_type=self.current_tool,
                        is_eraser=False,
                        hand_id="Right"
                    )
                
                canvas_manager.current_strokes["Right"].points.append(smooth_pos)
                self.draw_live_stroke("Right", smooth_pos)
            else:
                 # Not drawing
                 if canvas_manager.current_strokes["Right"] is not None:
                    canvas_manager.finalize_stroke("Right", self.shape_detection_enabled, self.set_status)
                    hand_state.is_drawing = False
                    hand_state.drawing_state = DrawingState.IDLE
        
        # --- CLICKING MODE LOGIC ---
        elif current_mode == InteractionMode.CLICKING:
            # Right Hand is PASSIVE (Cursor Only)
            # Clicking is handled by Left Hand Pinch
            hand_state.is_drawing = False 
            if canvas_manager.current_strokes["Right"] is not None:
                canvas_manager.finalize_stroke("Right", self.shape_detection_enabled, self.set_status)
            
            # Reset signals
            # Allow Right Hand PINCH to also trigger click
            if gesture == "PINCH":
                hand_state.is_pinching = True
            else:
                hand_state.is_pinching = False
        
        else:
             # Fallback
             pass
    
    def process_left_hand(self, hand_state: HandState, gesture: str,
                          smooth_pos: Tuple[int, int], current_time: float):
        """
        Process left hand gestures (Modes & Triggers).
        
        Left Hand = Mode Switcher
        - FIST: WAKE UP / ACTIVATE Interaction Mode.
          (Mode remains active until a button is clicked or safety timeout)
        """
        canvas_manager = self.canvas_manager
        
        # Check if inside toolbar area - ignore gestures if interacting
        if smooth_pos and smooth_pos[0] < self.config.toolbar_width:
            # Inside toolbar - treat as cursor/click
            if canvas_manager.current_strokes["Left"] is not None:
                canvas_manager.finalize_stroke("Left", False, self.set_status)
            return
        
        # --- MODE SWITCHING LOGIC (Cycle) ---
        # FIST triggers mode cycle: LOCKED -> DRAWING -> CLICKING -> LOCKED
        if gesture == "FIST":
            # Check cooldown to prevent rapid cycling
            if (current_time - self.last_mode_switch_time) > self.config.mode_switch_cooldown:
                # Require stability
                if hand_state.fist_frames >= 2:
                    current_mode = self.interaction_mode
                    
                    if current_mode == InteractionMode.LOCKED:
                        self.interaction_mode = InteractionMode.DRAWING
                        self.set_status("MODE: DRAWING (1 Finger)")
                    elif current_mode == InteractionMode.DRAWING:
                        self.interaction_mode = InteractionMode.CLICKING
                        self.set_status("MODE: CLICKING (2 Fingers)")
                    else:
                        self.interaction_mode = InteractionMode.LOCKED
                        self.set_status("MODE: LOCKED (Safety On)")
                        
                    self.last_mode_switch_time = current_time
            return # Mode changed, no other action

        elif gesture == "POINT":
             pass # Standard logic below
             
        # --- CLICK TRIGGER (Left Hand Pinch) ---
        # Only valid in CLICKING mode
        if self.interaction_mode == InteractionMode.CLICKING:
            if gesture == "PINCH":
                hand_state.is_pinching = True # Signal click
            else:
                hand_state.is_pinching = False
        
        # Standard Eraser Logic (Only if NOT in Clicking/Locked mode, or specific override?)
        # For simplicity, Eraser currently tied to 'POINT'.
        # If in CLICKING mode, POINT shouldn't erase to avoid conflicts/confusion?
        # Let's disable Eraser in Clicking Mode for safety.
        if self.interaction_mode == InteractionMode.CLICKING:
            return

        if gesture == "POINT":
            if (canvas_manager.current_strokes["Left"] is None or 
                not canvas_manager.current_strokes["Left"].is_eraser):
                canvas_manager.current_strokes["Left"] = DrawingStroke(
                    points=[],
                    color=self.eraser_color,
                    thickness=self.config.eraser_thickness,
                    brush_type=BrushType.NORMAL,
                    is_eraser=True,
                    hand_id="Left"
                )
            
            canvas_manager.current_strokes["Left"].points.append(smooth_pos)
            self.draw_live_stroke("Left", smooth_pos)
        
        else:
            # Finalize eraser stroke
            if canvas_manager.current_strokes["Left"] is not None:
                canvas_manager.finalize_stroke("Left", False, self.set_status)
            
            # Handle control gestures
            cooldown = self.config.size_change_cooldown
            
            if (current_time - self.last_gesture_time) > cooldown:
                if gesture == "PEACE" or gesture == "TWO_FINGERS":  # 2 fingers = size up
                    self.brush_thickness = min(
                        self.config.max_brush_thickness,
                        self.brush_thickness + self.config.brush_size_step
                    )
                    self.set_status(f"Size: {self.brush_thickness}")
                    self.last_gesture_time = current_time
                    
                elif gesture == "THREE" or gesture == "THREE_FINGERS":  # 3 fingers = size down
                    self.brush_thickness = max(
                        self.config.min_brush_thickness,
                        self.brush_thickness - self.config.brush_size_step
                    )
                    self.set_status(f"Size: {self.brush_thickness}")
                    self.last_gesture_time = current_time
                    
                elif gesture == "FOUR" or gesture == "FOUR_FINGERS":  # 4 fingers = brush type
                    self.cycle_brush_type()
                    self.last_gesture_time = current_time + self.config.action_extra_cooldown
                    
                elif gesture == "PALM":  # 5 fingers = clear canvas
                    canvas_manager.clear()
                    self.set_status("Canvas cleared")
                    self.last_gesture_time = current_time + self.config.action_extra_cooldown
    
    def save_drawing(self) -> Optional[str]:
        """Save the current canvas to a file."""
        canvas = self.canvas_manager.canvas
        if canvas is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"air_drawing_{timestamp}.png"
            
            canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(canvas_rgb)
            img.save(filename)
            
            self.set_status(f"Saved: {filename}")
            return filename
        return None
    
    def run(self) -> List[str]:
        """Main application loop."""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        
        
        
        saved_files = []
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Initialize canvas if needed
            if self.canvas_manager.canvas is None:
                self.canvas_manager.initialize((h, w, 3))
            
            # Process with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            current_time = time.time()
            
            # Reset hand positions and check timeouts
            for hand_id in ["Left", "Right"]:
                self.hand_states[hand_id].position = None
                # If hand hasn't been seen recently, reset its state to prevent stuck triggers
                if (current_time - self.hand_states[hand_id].last_seen_time) > self.config.hand_lost_timeout_seconds:
                    self.hand_states[hand_id].is_fist = False
                    self.hand_states[hand_id].gesture = "UNKNOWN"
                    self.hand_states[hand_id].fist_frames = 0
                    self.hand_states[hand_id].is_drawing = False
            
            # Process detected hands
            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):
                    hand_label = handedness.classification[0].label
                    hand_state = self.hand_states[hand_label]
                    
                    # Draw hand skeleton
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=hand_state.color, thickness=2),
                        self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
                    )
                    
                    # Process gesture - returns (gesture, confidence, is_pinching, fingers_up, is_fist)
                    gesture, confidence, is_pinching, fingers_up, is_fist = self.gesture_processor.process(
                        hand_landmarks,
                        hand_label
                    )
                    
                    # Get cursor position (Index Tip for precise drawing control)
                    index_tip = hand_landmarks.landmark[8]
                    
                    # Use index tip for tracking 
                    raw_x_norm = index_tip.x
                    raw_y_norm = index_tip.y
                    
                    # Apply Pad Margins (Map active area to full screen)
                    # This makes it easier to reach edges without stretching
                    x_mapped = np.interp(
                        raw_x_norm * w,
                        [self.config.pad_margin_left, w - self.config.pad_margin_right],
                        [0, w]
                    )
                    y_mapped = np.interp(
                        raw_y_norm * h,
                        [self.config.pad_margin_top, h - self.config.pad_margin_bottom],
                        [0, h]
                    )
                    
                    # Clip to screen boundaries
                    x = int(np.clip(x_mapped, 0, w))
                    y = int(np.clip(y_mapped, 0, h))
                    
                    # Apply Kalman smoothing
                    smooth_x, smooth_y = hand_state.kalman_filter.update(
                        x, y,
                        self.config.hand_lost_timeout_seconds
                    )
                    smooth_pos = (smooth_x, smooth_y)
                    
                    # Update hand state with all gesture info
                    hand_state.prev_position = hand_state.position
                    hand_state.position = smooth_pos
                    hand_state.prev_gesture = hand_state.gesture
                    hand_state.gesture = gesture
                    hand_state.gesture_confidence = confidence
                    hand_state.is_pinching = is_pinching
                    hand_state.is_fist = is_fist
                    hand_state.fingers_up = fingers_up
                    hand_state.last_seen_time = current_time
                    
                    # Track fist frames for draw trigger
                    if is_fist:
                        hand_state.fist_frames = min(hand_state.fist_frames + 1, 30)
                    else:
                        hand_state.fist_frames = max(0, hand_state.fist_frames - 2)
                    
                    # Track gesture frames for stability
                    if gesture == hand_state.prev_gesture:
                        hand_state.gesture_frames += 1
                    else:
                        hand_state.gesture_frames = 1
                    
                    # Track wrist for position history
                    wrist = hand_landmarks.landmark[0]
                    self.hand_positions[hand_label].append((wrist.x, wrist.y))
                    
                    # Process gestures based on hand
                    if hand_label == "Right":
                        self.process_right_hand(hand_state, gesture, smooth_pos, current_time)
                        # Draw cursor
                        cv2.circle(frame, smooth_pos, self.brush_thickness // 2 + 5, hand_state.color, 2)
                        cv2.circle(frame, smooth_pos, 3, (255, 255, 255), -1)
                    else:
                        self.process_left_hand(hand_state, gesture, smooth_pos, current_time)
                        # Draw eraser cursor
                        cv2.circle(frame, smooth_pos, self.config.eraser_thickness // 2, (150, 150, 150), 2)
                    
                    # Display gesture label
                    label_y = 30 if hand_label == "Left" else 60
                    cv2.putText(
                        frame,
                        f"{hand_label}: {gesture}",
                        (10, h - label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        hand_state.color,
                        2
                    )
            else:
                # No hands detected - finalize strokes
                for hand_id in ["Left", "Right"]:
                    if self.canvas_manager.current_strokes[hand_id] is not None:
                        self.canvas_manager.finalize_stroke(
                            hand_id,
                            self.shape_detection_enabled,
                            self.set_status
                        )
                    self.hand_positions[hand_id].clear()
            
            # Draw collaborative features
            self.draw_connection_line(frame)
            
            # Prepare visualization frame (AR View)
            viz_frame = frame.copy()
            if self.mirror_mode:
                viz_frame = cv2.flip(viz_frame, 1)
            
            # Overlay drawing canvas using masking (AR Effect)
            # Create mask of drawn pixels (non-white)
            gray_canvas = cv2.cvtColor(self.canvas_manager.canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray_canvas, 250, 255, cv2.THRESH_BINARY_INV)
            
            # Copy non-white pixels from canvas to viz_frame
            if np.any(mask):
                viz_frame[mask > 0] = self.canvas_manager.canvas[mask > 0]
            
            # Prepare display frame
            display_frame = viz_frame
            
            # Draw Shape Previews (Rubber banding)
            # We do this here on display_frame so it doesn't affect the permanent canvas
            right_stroke = self.canvas_manager.current_strokes["Right"]
            if (right_stroke and 
                self.hand_states["Right"].drawing_state == DrawingState.DRAWING and
                right_stroke.tool_type in [ToolType.LINE, ToolType.RECTANGLE, ToolType.ELLIPSE]):
                
                # Use current brush/color settings from stroke
                # Map ToolType to shape string (LINE/RECTANGLE/ELLIPSE match ToolType names mainly)
                shape_map = {
                    ToolType.LINE: "LINE",
                    ToolType.RECTANGLE: "RECTANGLE",
                    ToolType.ELLIPSE: "ELLIPSE"
                }
                self.canvas_manager._draw_primitive_shape(
                    display_frame, 
                    right_stroke.points[0], 
                    right_stroke.points[-1], 
                    shape_map[right_stroke.tool_type],
                    right_stroke.brush_type,
                    right_stroke.color,
                    right_stroke.thickness
                )
            
            # Determine active interaction hand (Right hand has priority for cursor)
            hover_pos = None
            is_clicking = False
            active_hand_id = "Right"  # Default to Right for color display
            
            # Click Trigger: ANY Hand Pinch
            # MUST be in CLICKING Mode
            if self.interaction_mode == InteractionMode.CLICKING and (self.hand_states["Left"].is_pinching or self.hand_states["Right"].is_pinching):
                is_clicking = True
            
            if (self.hand_states["Right"].position and 
                self.hand_states["Right"].position[0] < self.config.toolbar_width):
                # Right Hand Interaction
                hover_pos = self.hand_states["Right"].position
                active_hand_id = "Right"
                
            elif (self.hand_states["Left"].position and 
                  self.hand_states["Left"].position[0] < self.config.toolbar_width):
                # Left Hand Interaction (Secondary cursor if needed)
                hover_pos = self.hand_states["Left"].position
                active_hand_id = "Left"
            
            # Draw UI on the AR frame
            action_hovered = self.ui_renderer.draw_display_ui(
                display_frame,
                self.current_brush,
                self.brush_thickness,
                self.status_message,
                self.status_time,
                self.colors,
                self.hand_states["Right"].color_index, 
                self.hand_states["Right"].drawing_state,
                self.current_tool,
                hover_pos,
                self.interaction_mode # Pass mode Enum
            )
            
            # Handle toolbar interaction
            if action_hovered:
                if is_clicking:
                    # Execute action immediately if cooldown passed
                    current_time = time.time()
                    if current_time - self.last_toolbar_action_time > self.config.click_cooldown:
                        
                        # No Auto-Reset needed (User requested modes)
                        
                        if action_hovered == "tool_pencil":
                            self.current_tool = ToolType.FREEHAND
                            self.current_brush = BrushType.NORMAL # Reset to normal brush
                            self.set_status("Tool: Pencil (Freehand)")
                            
                        elif action_hovered == "tool_eraser":
                            self.current_tool = ToolType.ERASER
                            self.set_status("Tool: Eraser")

                        elif action_hovered == "tool_fill":
                            self.current_tool = ToolType.FILL
                            self.set_status("Tool: Bucket Fill")

                        elif action_hovered.startswith("color_"):
                            idx = int(action_hovered.split("_")[1])
                            # Update RIGHT hand color (Artist) regardless of which hand selected it
                            self.hand_states["Right"].color_index = idx
                            self.hand_states["Right"].color = self.colors[idx][0]
                            self.set_status(f"Color: {self.colors[idx][1]}")
                            
                        elif action_hovered.startswith("brush_"):
                            idx = int(action_hovered.split("_")[1])
                            self.current_brush = list(BrushType)[idx]
                            self.set_status(f"Brush: {self.current_brush.value}")
                        
                        elif action_hovered == "cycle_brush":
                             self.cycle_brush_type()

                        elif action_hovered == "size_up":
                            self.brush_thickness = min(self.config.max_brush_thickness, 
                                                     self.brush_thickness + self.config.brush_size_step)
                            self.set_status(f"Size: {self.brush_thickness}")
                            
                        elif action_hovered == "size_down":
                            self.brush_thickness = max(self.config.min_brush_thickness, 
                                                     self.brush_thickness - self.config.brush_size_step)
                            self.set_status(f"Size: {self.brush_thickness}")
                            
                        elif action_hovered == "undo":
                            if self.canvas_manager.undo():
                                self.set_status("Undo")
                            else:
                                self.set_status("Nothing to undo")
                        
                        elif action_hovered == "redo":
                            if self.canvas_manager.redo():
                                self.set_status("Redo")
                            else:
                                self.set_status("Nothing to redo")
                                
                        elif action_hovered == "clear":
                            self.canvas_manager.clear()
                            self.set_status("Canvas cleared")
                            
                        self.last_toolbar_action_time = current_time
                    
                    # Draw "Pressed" feedback
                    if hover_pos:
                        cv2.circle(display_frame, hover_pos, 25, (0, 255, 0), -1)  # Solid green
                        cv2.circle(display_frame, hover_pos, 25, (255, 255, 255), 2)
                else:
                    # Draw "Hover" feedback
                    if hover_pos:
                        if is_clicking: # Should catch above, but strictly visual here
                             pass
                        else:
                            cv2.circle(display_frame, hover_pos, 25, (0, 255, 255), 2)  # Yellow outline
            
            fps = self.calculate_fps()
            hands_detected = sum(
                1 for state in self.hand_states.values()
                if state.position is not None
            )
            
            self.ui_renderer.draw_visualization_ui(
                viz_frame, # Note: viz_frame is same object as display_frame now, but better to use display_frame for consistency
                self.hand_states,
                self.colors,
                fps,
                hands_detected
            )
            
            # Draw cursors on display canvas (Sketchpad)
            if self.hand_states["Right"].position:
                pos = self.hand_states["Right"].position
                color = self.hand_states["Right"].color
                # Draw cursor: Outer ring + Center dot
                cv2.circle(display_frame, pos, self.brush_thickness // 2 + 2, color, 2)
                cv2.circle(display_frame, pos, 3, (0, 0, 0), -1) # Black dot for better visibility on white
            
            if self.hand_states["Left"].position:
                pos = self.hand_states["Left"].position
                # Draw eraser cursor
                cv2.circle(display_frame, pos, self.config.eraser_thickness // 2, (128, 128, 128), 2)

            # Display single AR window
            cv2.imshow('Air Drawing', display_frame)
            
            # Close old windows if they exist (cleanup)
            try:
                cv2.destroyWindow('Sketchpad')
                cv2.destroyWindow('Hand Visualization')
            except:
                pass
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                filename = self.save_drawing()
                if filename:
                    saved_files.append(filename)
                    print(f"Drawing saved: {filename}")
            elif key == ord('u'):
                if self.canvas_manager.undo():
                    self.set_status("Undo")
                else:
                    self.set_status("Nothing to undo")
            elif key == ord('r'):
                if self.canvas_manager.redo():
                    self.set_status("Redo")
                else:
                    self.set_status("Nothing to redo")
            elif key == ord('b'):
                self.cycle_brush_type()
            elif key == ord('t'):
                self.cycle_tool()
            elif key == ord('h'):
                self.shape_detection_enabled = not self.shape_detection_enabled
                status = "ON" if self.shape_detection_enabled else "OFF"
                self.set_status(f"Shape detection: {status}")
            elif key == ord('m'):
                self.mirror_mode = not self.mirror_mode
                status = "ON" if self.mirror_mode else "OFF"
                self.set_status(f"Mirror mode: {status}")
            elif key == ord('l'):
                self.line_connection_mode = not self.line_connection_mode
                status = "ON" if self.line_connection_mode else "OFF"
                self.set_status(f"Line connection: {status}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        
        return saved_files
    


def main():

    try:
        config = DrawingConfig()
        app = TwoHandVirtualAirDrawing(config)
        saved_files = app.run()
        return saved_files
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return []


if __name__ == "__main__":
    main()